#!/usr/bin/env bash
# Clone facebookresearch/sam3 and install it editable into the active Python
# environment (notebook section 10). Override the target with SPORT_EQUIPMENT_SAM3_REPO.
set -euo pipefail

REPO_DIR="${SPORT_EQUIPMENT_SAM3_REPO:-./third_party/sam3}"

if [ ! -d "$REPO_DIR/.git" ]; then
    echo "[install_sam3] cloning sam3 into $REPO_DIR"
    git clone --depth 1 https://github.com/facebookresearch/sam3.git "$REPO_DIR"
else
    echo "[install_sam3] $REPO_DIR already present"
fi

python -m pip install -q -e "$REPO_DIR"
echo "[install_sam3] SAM3 code installed."
echo "[install_sam3] Place the checkpoint at \${SPORT_EQUIPMENT_SAM3_CHECKPOINT:-./models/sam3/sam3.pt}"
