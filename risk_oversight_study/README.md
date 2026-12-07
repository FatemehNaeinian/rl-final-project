# Risk-aware human oversight (research extension)

An independent, observational warning monitor for the team's MetaDrive benchmark. It watches any controller (pretrained
PPO expert, IDM, frozen MPC), predicts collisions and road departures from the current state, and reports when a human
should take over. It never changes the driving action and trains or retunes nothing.

* Design: `docs/RISK_MONITOR_DESIGN.md` · Literature: `docs/LITERATURE_FOUNDATION.md` · Protocol: `docs/EVALUATION_PROTOCOL.md`
* Results: `results/RISK_OVERSIGHT_REPORT.md`, `results/risk_warning_summary.csv`, `results/risk_warning_events.csv`,
  `results/risk_warning_tradeoff.csv`; raw per-step logs in `raw/*.jsonl.gz`
* Demo: `media/ppo_warning_seed802_d020.mp4` (existing PPO validation video with the monitor's warnings overlaid;
  visualisation only, thresholds fixed beforehand)

## Reproduce
```bash
# MetaDrive 0.4.3 at fe54b03 (Python 3.11), plus casadi/scipy/pandas/shapely and `pip install -e` of the fatemeh branch for MPC
python run_eval.py --controller ppo --density 0.2 --start 200 --n 100 --out out/dev_ppo_0.2.jsonl   # also idm, density 0.1
python run_mpc.py --density 0.2 --start 250 --n 50 --out out/dev_mpc_0.2.jsonl
python analyze.py results
python -m pytest -q tests_risk.py
```
