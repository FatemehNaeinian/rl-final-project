#!/usr/bin/env bash
# Create a Project 9 PPO environment without modifying Conda base.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="/home/stavan/miniconda3"
ENV_NAME="${1:-project9-ppo}"
TORCH_BACKEND="${2:-cpu}" # cpu, cu121, or cu124; choose CUDA variant only after checking nvidia-smi.

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda create -y -n "${ENV_NAME}" python=3.11
conda activate "${ENV_NAME}"
python -m pip install --upgrade pip
if [[ "${TORCH_BACKEND}" == "cpu" ]]; then
  python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
elif [[ "${TORCH_BACKEND}" == "cu121" || "${TORCH_BACKEND}" == "cu124" ]]; then
  python -m pip install torch==2.5.1 --index-url "https://download.pytorch.org/whl/${TORCH_BACKEND}"
else
  echo "Unknown PyTorch backend ${TORCH_BACKEND}; use cpu, cu121, or cu124" >&2
  exit 2
fi
python -m pip install -r "${ROOT}/requirements/common.txt"
python -m pip install -e /home/stavan/s5/MD/metadrive
python -m pip install -e "${ROOT}"
python -m pip freeze | sort > "${ROOT}/requirements/${ENV_NAME}-${TORCH_BACKEND}.freeze.txt"
python - <<'PY'
import metadrive, stable_baselines3, torch
print("MetaDrive:", metadrive.__file__)
print("SB3:", stable_baselines3.__version__)
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
PY
