# Four-run PPO recovery

Run these commands from a shell with CUDA-enabled PyTorch. They do not invoke
the four-job launcher and never access final-test seeds 3000–3099.

```bash
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo-cu121
cd /home/stavan/s5/MD/rl-final-project
```

Only the incomplete native seed-101 job resumes collection. PPO uses complete
2,048-transition rollouts, so this run is expected to finish at **1,001,200**
environment transitions, not 1,000,000.

```bash
CUDA_VISIBLE_DEVICES=0 python -m ppo.train \
  --config configs/ppo_baseline_gpu_seed101.yaml \
  --resume /home/stavan/s5/MD/rl-final-project/outputs/ppo_native_seed101_gpu0/checkpoints/step_950000.zip \
  --target-total-timesteps 1000000
```

The other three jobs only materialize verified final aliases, resume/complete
their validation journals, and select historical best checkpoints. They create
no training vector workers and do not call `learn()`.

```bash
CUDA_VISIBLE_DEVICES=1 python -m ppo.train \
  --config configs/ppo_safety_beta1_gpu_seed101.yaml \
  --resume /home/stavan/s5/MD/rl-final-project/outputs/ppo_safety_beta1_seed101_gpu1/checkpoints/step_1000000.zip \
  --target-total-timesteps 1000000 --finalize-only

CUDA_VISIBLE_DEVICES=2 python -m ppo.train \
  --config configs/ppo_baseline_gpu_seed202.yaml \
  --resume /home/stavan/s5/MD/rl-final-project/outputs/ppo_native_seed202_gpu2/checkpoints/step_1000000.zip \
  --target-total-timesteps 1000000 --finalize-only

CUDA_VISIBLE_DEVICES=3 python -m ppo.train \
  --config configs/ppo_safety_beta1_gpu_seed202.yaml \
  --resume /home/stavan/s5/MD/rl-final-project/outputs/ppo_safety_beta1_seed202_gpu3/checkpoints/step_1000000.zip \
  --target-total-timesteps 1000000 --finalize-only
```

After all four commands complete, inspect the combined, read-only report:

```bash
python -m ppo.recovery_report \
  --output-root /home/stavan/s5/MD/rl-final-project/outputs \
  --json-out /home/stavan/s5/MD/rl-final-project/outputs/ppo_recovery_summary.json
```

Each run produces `checkpoints/final.zip`, `checkpoints/final.manifest.json`,
`validation/full_final/{manifest.json,progress.json,per_episode.jsonl,per_episode.csv,summary.json}`,
and corrected `best_full.{zip,json}`. The resumed native run additionally
produces `checkpoints/postlearn_step_1001200.{zip,state.json}`.
