"""Qwen3-VL access (notebook sections 5, 6 and the shared ``qwen_generate_batch``).

Two backends behind one ``generate_batch`` interface:

* ``local``  — load the HF model in-process (bf16 on CUDA), exactly as the notebook.
* ``openai`` — call an OpenAI-compatible server (vLLM) that already serves the
  model, e.g. the ``lizzy-qwen3-vl`` container on wintour. Images are sent as
  base64 PNG; decoding is greedy (temperature 0) like the notebook.

Select with ``SPORT_EQUIPMENT_QWEN_BACKEND`` (see :class:`SportEquipmentConfig`).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, device

from PIL import Image

from .config import SportEquipmentConfig

logger = logging.getLogger(__name__)

GenerationResult = dict[str, Any]
QwenImage = Image.Image | list[Image.Image] | tuple[Image.Image, ...]

class GreedyTokenLogprobs:
    """Keep one log-probability per sequence and greedy decoding step."""

    def __init__(self) -> None:
        self.logprobs = []
        
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        self.logprobs.append(scores.float().log_softmax(dim=-1).amax(dim=-1).detach())
        return scores

def confidence_from_text_span(
    token_details: Sequence[dict[str, Any]],
    start: Optional[int],
    end: Optional[int],
) -> float:
    if start is None or end is None:
        return 0.0

    matching_logprobs = [
        float(token["logprob"])
        for token in token_details
        if (
            token["end"] > start
            and token["start"] < end
            and token["end"] > token["start"]
            and math.isfinite(
                float(token["logprob"])
            )
        )
    ]

    if not matching_logprobs:
        return 0.0

    mean_logprob = (
        math.fsum(matching_logprobs)
        / len(matching_logprobs)
    )

    confidence = math.exp(
        max(
            -745.0,
            min(0.0, mean_logprob),
        )
    )

    return round(
        max(
            0.0,
            min(1.0, confidence),
        ),
        6,
    )


def generate_batch_with_fallback(qwen: QwenVL, images: Sequence[QwenImage], prompts: Sequence[str], max_new_tokens: int, *, schema=None, pixel_limits=None) -> list[GenerationResult]:
    """Retry a failed batch per image and preserve individual failures."""
    
    if len(images) != len(prompts):
        raise ValueError("Images and prompts must have the same length")
    if not images:
        return []
    options = {key: value for key, value in (("schema", schema), ("pixel_limits", pixel_limits)) if value is not None}
    
    def generate(batch_images: Sequence[QwenImage], batch_prompts: Sequence[str]) -> list[GenerationResult]:
        results = qwen.generate_batch(batch_images, batch_prompts, max_new_tokens=max_new_tokens, return_token_details=True, **options)
        if len(results) != len(batch_images):
            raise ValueError("Qwen returned an unexpected number of results")
        return results

    try:
        return generate(images, prompts)
    except Exception as error:
        logger.warning("Qwen batch failed; retrying individually: %s: %s", type(error).__name__, error)

    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = []
    for image, prompt in zip(images, prompts):
        try:
            results.append(generate([image], [prompt])[0])
        except Exception as error:
            results.append({"text": "", "token_details": [], "error": f"Individual generation failed: {type(error).__name__}: {error}"})
    return results


class QwenVL:
    """Lazily loaded Qwen3-VL with batched greedy generation."""

    def __init__(self, cfg: SportEquipmentConfig) -> None:
        self.cfg = cfg
        self.backend = cfg.qwen_backend
        self.model_id = cfg.qwen_served_model if self.backend == "openai" else cfg.qwen_model_id
        self.model = None
        self.processor = None
        self._ready = False
        self._grammar_compiler = None

    # ── Loading ──────────────────────────────────────────────────────────────
    def load(self) -> "QwenVL":
        if self._ready:
            logger.info("Qwen already loaded. Reusing existing model.")
            return self
        if self.backend == "openai":
            self._check_endpoint()
        elif self.backend == "local":
            self._load_local()
        else:
            raise ValueError(f"Unknown SPORT_EQUIPMENT_QWEN_BACKEND={self.backend!r} (use local or openai)")
        self._ready = True
        return self

    def _load_local(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Loading Qwen %s ...", self.model_id)
        token: Optional[str] = self.cfg.hf_token or None

        processor = AutoProcessor.from_pretrained(self.model_id, token=token)
        processor.tokenizer.padding_side = "left"

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            token=token,
        )
        model.eval()

        self.processor = processor
        self.model = model
        logger.info("Qwen ready on %s.", model.device)

    def _check_endpoint(self) -> None:
        if not self.cfg.qwen_api_base:
            raise RuntimeError("SPORT_EQUIPMENT_QWEN_API_BASE is required for the openai backend")
        try:
            payload = self._http("GET", "/models")
        except Exception as error:
            raise RuntimeError(f"Qwen endpoint {self.cfg.qwen_api_base} not reachable: {error}") from error
        served = [m.get("id") for m in payload.get("data", [])]
        if self.model_id not in served:
            raise RuntimeError(f"Model {self.model_id!r} not served at {self.cfg.qwen_api_base}; available: {served}")
        # Mark as loaded for the duck-typed checks in the stage modules.
        self.model = self.model_id
        logger.info("Qwen endpoint ready: %s serving %s", self.cfg.qwen_api_base, self.model_id)

    @property
    def device(self) -> device | str:
        self._require_loaded()
        return self.model.device if self.backend == "local" else "remote"

    def _require_loaded(self) -> None:
        if not self._ready:
            raise RuntimeError("Qwen is not loaded. Call QwenVL.load() first.")

    # ── Generation ───────────────────────────────────────────────────────────
    def generate_batch(
        self,
        images: Sequence[QwenImage],
        prompts: Sequence[str],
        max_new_tokens: int,
        use_cache: bool = True,
        return_token_details: bool = False,
        *,
        schema=None,
        pixel_limits=None,
    ) -> list[str | GenerationResult]:
        """Greedy-decode prompts, optionally returning text with token log-probabilities."""
        
        if len(images) != len(prompts):
            raise ValueError("Images and prompts must have the same length")
        if not images:
            return []
        
        self._require_loaded()
        if self.backend == "openai":
            return self._generate_openai(images, prompts, max_new_tokens, return_token_details, schema=schema, pixel_limits=pixel_limits)
        return self._generate_local(images, prompts, max_new_tokens, use_cache, return_token_details, schema=schema, pixel_limits=pixel_limits)

    def _build_local_generation_result(self, token_ids: Sequence[int], token_logprobs: Sequence[float]) -> GenerationResult:
        token_details, text_parts, cursor = [], [], 0
        for token_id, token_logprob in zip(token_ids, token_logprobs):
            token_text = self.processor.tokenizer.decode(
                [int(token_id)], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            start, end = cursor, cursor + len(token_text)
            token_details.append({"text": token_text, "logprob": float(token_logprob), "start": start, "end": end})
            text_parts.append(token_text)
            cursor = end
        return {"text": "".join(text_parts), "token_details": token_details}
    
    def _generate_local(self, images: Sequence[QwenImage], prompts: Sequence[str], max_new_tokens: int, use_cache: bool, return_token_details: bool, *, schema=None, pixel_limits=None) -> list[str | GenerationResult]:
        import torch
        from qwen_vl_utils import process_vision_info

        image_options = dict(zip(("min_pixels", "max_pixels"), pixel_limits)) if pixel_limits is not None else {}

        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": view, **image_options}
                          for view in (image if isinstance(image, (list, tuple)) else [image])],
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            for image, prompt in zip(images, prompts)
        ]

        texts = [
            self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            for conversation in conversations
        ]
        image_inputs, video_inputs = process_vision_info(conversations, image_patch_size=self.processor.image_processor.patch_size)
        inputs = self.processor(
            text=texts, images=image_inputs, videos=video_inputs, padding=True, do_resize=False, return_tensors="pt"
        ).to(self.model.device)
        inputs.pop("token_type_ids", None)
        if schema is not None:
            return self._generate_structured(inputs, schema, max_new_tokens, use_cache)
        
        if not return_token_details:
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=use_cache
                )
            trimmed_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)]
            output_texts = self.processor.batch_decode(
                trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            del inputs, generated_ids, trimmed_ids
            return [text.strip() for text in output_texts]   
         
        collector = GreedyTokenLogprobs()
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=use_cache,
                return_dict_in_generate=False, output_scores=False, output_logits=False, logits_processor=[collector],
            )

        trimmed_ids = generated_ids[:, inputs.input_ids.shape[1]:]
        generated_steps = min(trimmed_ids.shape[1], len(collector.logprobs))
        token_batches = trimmed_ids[:, :generated_steps].detach().cpu().tolist()
        score_batches = torch.stack(collector.logprobs[:generated_steps], dim=1).cpu().tolist() if generated_steps else [[] for _ in images]
        return [self._build_local_generation_result(ids, scores) for ids, scores in zip(token_batches, score_batches)]


    def _generate_structured(self, inputs, schema, max_new_tokens, use_cache):
        import torch
        import xgrammar as xgr
        from xgrammar.contrib.hf import LogitsProcessor as GrammarLogitsProcessor

        if self._grammar_compiler is None:
            vocab_size = self.model.get_output_embeddings().weight.shape[0]
            tokenizer_info = xgr.TokenizerInfo.from_huggingface(self.processor.tokenizer, vocab_size=vocab_size)
            self._grammar_compiler = xgr.GrammarCompiler(tokenizer_info)

        class ConfidenceGrammarProcessor(GrammarLogitsProcessor):
            def __init__(self, grammar):
                super().__init__(grammar)
                self.token_logprobs = []

            def __call__(self, input_ids, scores):
                logprobs = scores.float().log_softmax(dim=-1)
                filtered_scores = super().__call__(input_ids, scores)
                selected = filtered_scores.argmax(dim=-1, keepdim=True)
                self.token_logprobs.append(logprobs.gather(1, selected).squeeze(1).detach())
                return filtered_scores

        grammar = self._grammar_compiler.compile_json_schema(schema, any_whitespace=False, separators=(",", ":"))
        collector = ConfidenceGrammarProcessor(grammar)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                repetition_penalty=1.0, use_cache=use_cache, logits_processor=[collector],
                return_dict_in_generate=False, output_scores=False, output_logits=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )
        eos = self.model.generation_config.eos_token_id or self.processor.tokenizer.eos_token_id
        end_ids = {eos} if isinstance(eos, int) else set(eos)
        sequences = generated[:, inputs.input_ids.shape[1]:].detach().cpu().tolist()
        scores = torch.stack(collector.token_logprobs, dim=1).cpu().tolist()
        results = []
        for ids, logprobs in zip(sequences, scores, strict=True):
            stop = next((i for i, token_id in enumerate(ids) if token_id in end_ids), None)
            result = self._build_local_generation_result(ids[:stop], logprobs[:stop])
            result["error"] = "" if stop is not None else "Generation reached the token limit without EOS"
            results.append(result)
        return results


    # ── OpenAI-compatible backend ────────────────────────────────────────────
    def _http(self, method: str, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        url = self.cfg.qwen_api_base.rstrip("/") + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        if self.cfg.qwen_api_key:
            request.add_header("Authorization", f"Bearer {self.cfg.qwen_api_key}")
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.cfg.qwen_api_timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"Qwen endpoint HTTP {error.code}: {detail}") from error

    @staticmethod
    def _image_to_data_url(image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG", optimize=False)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def _complete_one(self, image: Image.Image, prompt: str, max_new_tokens: int, return_token_details: bool, *, schema=None, pixel_limits=None) -> str | GenerationResult:
        views = image if isinstance(image, (list, tuple)) else [image]
        if pixel_limits is not None:
            from qwen_vl_utils.vision_process import fetch_image

            min_pixels, max_pixels = pixel_limits
            views = [fetch_image({"image": view, "min_pixels": min_pixels, "max_pixels": max_pixels}, image_patch_size=16) for view in views]
        
        body = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image_url", "image_url": {"url": self._image_to_data_url(view)}} for view in views],
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 0,
        }
        
        if schema is not None:
            body["structured_outputs"] = {"json": schema}
        if pixel_limits is not None:
            body["mm_processor_kwargs"] = {"do_resize": False}
        
        if return_token_details:
            body.update({"logprobs": True, "top_logprobs": 0})
        
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                payload = self._http("POST", "/chat/completions", body)
                choice = payload["choices"][0]
                content = choice["message"].get("content") or ""
                if schema is not None and choice.get("finish_reason") == "length":
                    return {"text": content, "token_details": [], "error": "Generation reached the token limit without EOS"}
                if not return_token_details:
                    return {"text": content, "token_details": []} if schema is not None else content.strip()

                token_details, text_parts, cursor = [], [], 0
                for token in (choice.get("logprobs") or {}).get("content") or []:
                    token_text = str(token.get("token") or "")
                    start, end = cursor, cursor + len(token_text)
                    logprob = token.get("logprob")
                    token_details.append({
                        "text": token_text,
                        "logprob": float(logprob) if logprob is not None else float("-inf"),
                        "start": start,
                        "end": end,
                    })
                    text_parts.append(token_text)
                    cursor = end
                return {"text": "".join(text_parts) if text_parts else content, "token_details": token_details}
            except Exception as error:
                last_error = error
                logger.warning("Qwen endpoint call failed (attempt %d/3): %s", attempt + 1, error)
        raise RuntimeError(f"Qwen endpoint failed after 3 attempts: {last_error}")

    def _generate_openai(self, images: Sequence[QwenImage], prompts: Sequence[str], max_new_tokens: int, return_token_details: bool, *, schema=None, pixel_limits=None) -> list[str | GenerationResult]:
        workers = max(1, min(self.cfg.qwen_api_concurrency, len(images)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(
                lambda pair: self._complete_one(
                    image=pair[0], prompt=pair[1], max_new_tokens=max_new_tokens,
                    return_token_details=return_token_details, schema=schema, pixel_limits=pixel_limits,
                ),
                zip(images, prompts),
            ))