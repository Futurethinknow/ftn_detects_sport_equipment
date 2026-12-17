"""Backend dispatch of QwenVL.generate_batch (no model, no network)."""

import inspect
from types import SimpleNamespace

from ftn_detects_sport_equipment.qwen import QwenVL


def _qwen(backend: str) -> QwenVL:
    qwen = QwenVL.__new__(QwenVL)
    qwen.backend = backend
    qwen.cfg = SimpleNamespace(qwen_api_concurrency=2)
    qwen._require_loaded = lambda: None
    return qwen


def test_openai_backend_calls_the_endpoint_not_the_local_model() -> None:
    qwen = _qwen("openai")
    calls = []
    qwen._complete_one = lambda **kwargs: calls.append((kwargs["image"], kwargs["prompt"])) or f"out:{kwargs['prompt']}"
    assert qwen.generate_batch(["img1", "img2"], ["p1", "p2"], 8) == ["out:p1", "out:p2"]
    assert sorted(calls) == [("img1", "p1"), ("img2", "p2")]


def test_each_backend_method_holds_its_own_implementation() -> None:
    assert "apply_chat_template" in inspect.getsource(QwenVL._generate_local)
    assert "_complete_one" not in inspect.getsource(QwenVL._generate_local)
    assert "_complete_one" in inspect.getsource(QwenVL._generate_openai)
    assert "apply_chat_template" not in inspect.getsource(QwenVL._generate_openai)
