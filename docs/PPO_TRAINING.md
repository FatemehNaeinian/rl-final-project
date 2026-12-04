# PPO training and execution

This branch trains a new Stable-Baselines3 PPO policy from random initialization. It does not transfer or modify MetaDrive's released expert weights.

## CPU-verified setup

```bash
cd /home/stavan/s5/MD/rl-final-project
bash scripts/create_ppo_env.sh project9-ppo cpu
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo
python -m pip check
pytest -q tests
```

The CPU environment uses the pinned local editable checkout `/home/stavan/s5/MD/metadrive` at MetaDrive commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`. Its package freeze is saved in `requirements/project9-ppo-cpu.freeze.txt` after installation.

## CUDA environment procedure

The CPU PyTorch wheel is intentionally not described as CUDA-capable. From a shell with working NVIDIA-driver access, first inspect `nvidia-smi`, choose a compatible PyTorch wheel index (for example `cu121` or `cu124`), and build a separate environment:

```bash
cd /home/stavan/s5/MD/rl-final-project
bash scripts/create_ppo_env.sh project9-ppo-cu121 cu121
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo-cu121
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Do not run CUDA jobs until this probe passes. The PPO code rejects a requested CUDA device if PyTorch cannot access it.

## CPU smoke, training, resume, and evaluation

```bash
cd /home/stavan/s5/MD/rl-final-project
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo

# Real rollout/update/checkpoint smoke run.
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_smoke.yaml --run-id smoke_cpu_01

# Deterministic fresh-environment evaluation on validation seed 800.
SDL_VIDEODRIVER=dummy python -m ppo.evaluate \
  --config configs/ppo_smoke.yaml \
  --checkpoint outputs/smoke_cpu_01/checkpoints/final.zip \
  --seeds 800:801 --output-dir outputs/smoke_cpu_01/evaluation

# Resume without resetting PPO's timestep schedule.
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_smoke.yaml \
  --resume outputs/smoke_cpu_01/checkpoints/final.zip

# Full matched-budget primary runs (only after bounded pilot review).
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_baseline.yaml
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_safety_beta1.yaml
```

The implemented bounded matched-budget CPU pilot uses 4,096 transitions per policy:

```bash
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_pilot_baseline.yaml
SDL_VIDEODRIVER=dummy python -m ppo.train --config configs/ppo_pilot_safety_beta1.yaml
```

`beta_c=1` and `beta_c=2` are validation candidates, not established optimal values. Select the final safety coefficient only on seeds 800–899, then run native-reward and selected-safety full training with the same architecture, seed protocol, workers, and transition budget.

## Four independent GPU jobs

After the CUDA probe succeeds in the GPU-accessible environment:

```bash
cd /home/stavan/s5/MD/rl-final-project
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo-cu121
python -m ppo.launch --manifest configs/ppo_four_gpu.yaml --dry-run
python -m ppo.launch --manifest configs/ppo_four_gpu.yaml
```

The launcher maps native reward/safety reward and seeds 101/202 to physical GPUs 0/1/2/3 using `CUDA_VISIBLE_DEVICES`. These are four separate PPO runs, not a distributed shared-network training job. Logs are in `outputs/launcher_logs/`; model outputs are isolated under their run IDs.
