#!/bin/bash
# Container entrypoint for the ftn_detects_sport_equipment worker.
#
#   default                             → continuous worker against detections.sport_equipment_work_queue
#   SPORT_EQUIPMENT_POPULATE_QUEUE_ON_START=true → enqueue first # missing data
#   any arguments                       → passed straight to the ftn_detects_sport_equipment CLI
set -euo pipefail

export WORKER_NAME="${WORKER_NAME:-od2-$(hostname)}"
export SPORT_EQUIPMENT_WORKER_BATCH_SIZE="${SPORT_EQUIPMENT_WORKER_BATCH_SIZE:-8}"
export SPORT_EQUIPMENT_PIPELINE_VERSION="${SPORT_EQUIPMENT_PIPELINE_VERSION:-qwen-sport-equipment-v1}"
export SPORT_EQUIPMENT_OUTPUT_DIR="${SPORT_EQUIPMENT_OUTPUT_DIR:-/work/output}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
export HF_HOME="${HF_HOME:-/opt/hf_cache}"
# Reduce CUDA allocator fragmentation; memory is shared with the host on unified-memory GPUs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SPORT_EQUIPMENT_SAM3_REPO="${SPORT_EQUIPMENT_SAM3_REPO:-/opt/sam3}"
export SPORT_EQUIPMENT_SAM3_CHECKPOINT="${SPORT_EQUIPMENT_SAM3_CHECKPOINT:-/opt/models/sam3/sam3.pt}"
mkdir -p "$SPORT_EQUIPMENT_OUTPUT_DIR" "$HF_HOME"

if [ "$#" -gt 0 ]; then
    exec ftn_detects_sport_equipment "$@"
fi

echo "[entrypoint] ftn_detects_sport_equipment worker"
echo "[entrypoint] WORKER_NAME=$WORKER_NAME"
echo "[entrypoint] SPORT_EQUIPMENT_WORKER_BATCH_SIZE=$SPORT_EQUIPMENT_WORKER_BATCH_SIZE"
echo "[entrypoint] SPORT_EQUIPMENT_PIPELINE_VERSION=$SPORT_EQUIPMENT_PIPELINE_VERSION"
echo "[entrypoint] SPORT_EQUIPMENT_SAM3_CHECKPOINT=$SPORT_EQUIPMENT_SAM3_CHECKPOINT"

if [ "${SPORT_EQUIPMENT_POPULATE_QUEUE_ON_START:-false}" = "true" ]; then
    args=(--mode queue)
    [ -n "${QUEUE_LIMIT:-}" ]    && args+=(--limit "$QUEUE_LIMIT")
    echo "[entrypoint] Populating queue: ${args[*]}"
    ftn_detects_sport_equipment "${args[@]}"
fi

exec ftn_detects_sport_equipment --mode worker \
    --worker-name "$WORKER_NAME" \
    --batch-size "$SPORT_EQUIPMENT_WORKER_BATCH_SIZE" \
    --continuous
