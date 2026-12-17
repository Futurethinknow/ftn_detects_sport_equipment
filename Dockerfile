# GPU worker image for ftn_detects_sport_equipment.
#
#   docker build --build-arg HF_TOKEN=hf_... -t ftn-detections-sport-equipment .
#
# Qwen3-VL-8B weights are downloaded at build time into /opt/hf_cache so the
# container starts offline. The SAM3 checkpoint (sam3.pt, ~3 GB) is NOT baked:
# mount it at /opt/models/sam3/sam3.pt or point SPORT_EQUIPMENT_SAM3_CHECKPOINT elsewhere.

FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime


WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl libgl1 libsm6 libxext6 libglib2.0-0 build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install -e . --no-build-isolation

# SAM3 source (Sam3Runner imports it from SPORT_EQUIPMENT_SAM3_REPO)
RUN git clone -q --depth 1 https://github.com/facebookresearch/sam3.git /opt/sam3 \
    && pip install -q -e /opt/sam3

ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}
ENV HF_HOME=/opt/hf_cache
RUN mkdir -p ${HF_HOME} /opt/models/sam3 /work/output \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-8B-Instruct')"

ENV PYTHONUNBUFFERED=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV SPORT_EQUIPMENT_SAM3_REPO=/opt/sam3
ENV SPORT_EQUIPMENT_SAM3_CHECKPOINT=/opt/models/sam3/sam3.pt
ENV SPORT_EQUIPMENT_OUTPUT_DIR=/work/output

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
