# IDM and official pretrained PPO expert — validation results

> **Accurate framing:** Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.

## What these results are

These are existing deterministic evaluations, not new measurements from video generation: validation seeds 800–899 (100 episodes per density), densities 0.00/0.05/0.10/0.20, three procedural road blocks, the same ego vehicle, native simulator termination rules, fresh environment creation per episode, 0.1-second decisions, and a 1,000-step horizon. The expert received deterministic (mean) actions. The PPO expert and IDM use MetaDrive's sensor/policy interfaces; MPC/MPPI implementations in this project use structured, privileged current traffic/route state. This is therefore a system-level comparison, not an information-identical algorithm ablation.

Rates use two-sided 95% Wilson intervals. Collision-free destination success means arrival with no collision; road departure and collision are separate terminal failure fields when recorded by the simulator.

## Primary comparison

| Controller | Density | Collision-free destination success | Collision | Road departure | Timeout | Mean route completion | Mean successful-trip duration (s) |
|---|---:|---|---|---|---|---:|---:|
| IDM | 0.00 | 87/100 (87.0%; 95% Wilson 79.0%–92.2%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 13/100 (13.0%; 95% Wilson 7.8%–21.0%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 91.7% | 42.3 |
| IDM | 0.05 | 72/100 (72.0%; 95% Wilson 62.5%–79.9%) | 13/100 (13.0%; 95% Wilson 7.8%–21.0%) | 15/100 (15.0%; 95% Wilson 9.3%–23.3%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 84.1% | 42.6 |
| IDM | 0.10 | 52/100 (52.0%; 95% Wilson 42.3%–61.5%) | 33/100 (33.0%; 95% Wilson 24.6%–42.7%) | 15/100 (15.0%; 95% Wilson 9.3%–23.3%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 71.9% | 43.2 |
| IDM | 0.20 | 28/100 (28.0%; 95% Wilson 20.1%–37.5%) | 60/100 (60.0%; 95% Wilson 50.2%–69.1%) | 8/100 (8.0%; 95% Wilson 4.1%–15.0%) | 4/100 (4.0%; 95% Wilson 1.6%–9.8%) | 60.6% | 46.6 |
| Pretrained PPO expert | 0.00 | 98/100 (98.0%; 95% Wilson 93.0%–99.4%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 2/100 (2.0%; 95% Wilson 0.6%–7.0%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 97.4% | 37.7 |
| Pretrained PPO expert | 0.05 | 90/100 (90.0%; 95% Wilson 82.6%–94.5%) | 6/100 (6.0%; 95% Wilson 2.8%–12.5%) | 4/100 (4.0%; 95% Wilson 1.6%–9.8%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 94.9% | 40.6 |
| Pretrained PPO expert | 0.10 | 79/100 (79.0%; 95% Wilson 70.0%–85.8%) | 18/100 (18.0%; 95% Wilson 11.7%–26.7%) | 3/100 (3.0%; 95% Wilson 1.0%–8.5%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 88.8% | 44.4 |
| Pretrained PPO expert | 0.20 | 48/100 (48.0%; 95% Wilson 38.5%–57.7%) | 39/100 (39.0%; 95% Wilson 30.0%–48.8%) | 6/100 (6.0%; 95% Wilson 2.8%–12.5%) | 7/100 (7.0%; 95% Wilson 3.4%–13.7%) | 74.4% | 51.4 |

The established totals are **315/400 (78.8%)** collision-free destination successes for the official expert and **239/400 (59.8%)** for IDM. Both totals sum the four equal-sized density groups; they are validation results, not an untouched final test.

## Official expert: all available recorded metrics

Controller timing is the evaluator's policy-call time in milliseconds (mean / p95 / p99); it is not end-to-end simulation time. Mean safety cost is the recorded MetaDrive cost accumulated per episode. IDM's historical source sheet does not contain comparable timing or safety-cost fields, so this report leaves those values absent rather than imputing them.

| Density | Success | Collision | Road departure | Timeout | Stall | Mean route completion | Successful duration (s) | Decision ms (mean / p95 / p99) | Mean safety cost |
|---:|---|---|---|---|---|---:|---:|---:|---:|
| 0.00 | 98/100 (98.0%; 95% Wilson 93.0%–99.4%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 2/100 (2.0%; 95% Wilson 0.6%–7.0%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 97.37% | 37.7 | 3.572 / 3.675 / 3.797 | 0.020 |
| 0.05 | 90/100 (90.0%; 95% Wilson 82.6%–94.5%) | 6/100 (6.0%; 95% Wilson 2.8%–12.5%) | 4/100 (4.0%; 95% Wilson 1.6%–9.8%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 94.85% | 40.6 | 3.740 / 3.956 / 4.152 | 0.100 |
| 0.10 | 79/100 (79.0%; 95% Wilson 70.0%–85.8%) | 18/100 (18.0%; 95% Wilson 11.7%–26.7%) | 3/100 (3.0%; 95% Wilson 1.0%–8.5%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 0/100 (0.0%; 95% Wilson 0.0%–3.7%) | 88.77% | 44.4 | 3.824 / 4.056 / 4.219 | 0.210 |
| 0.20 | 48/100 (48.0%; 95% Wilson 38.5%–57.7%) | 39/100 (39.0%; 95% Wilson 30.0%–48.8%) | 6/100 (6.0%; 95% Wilson 2.8%–12.5%) | 7/100 (7.0%; 95% Wilson 3.4%–13.7%) | 6/100 (6.0%; 95% Wilson 2.8%–12.5%) | 74.39% | 51.4 | 3.934 / 4.234 / 4.395 | 0.450 |

Overall expert results: success 315/400 (78.8%; 95% Wilson 74.5%–82.5%); collision 63/400 (15.8%; 95% Wilson 12.5%–19.6%); road departure 15/400 (3.8%; 95% Wilson 2.3%–6.1%); timeout 7/400 (1.8%; 95% Wilson 0.9%–3.6%); mean route completion 88.85%; mean successful-trip duration 42.3 s; decision latency mean/p95/p99 3.776/4.106/4.298 ms; mean safety cost 0.195.

## Interpretation and limits

Success decreases as traffic density rises for both controllers. The expert's recorded collision rate rises from 0/100 at density 0.00 to 39/100 at 0.20; this documents benchmark performance, not a guarantee of safety. The held-out evaluation is limited to the pinned simulator version and this three-block protocol. It does not establish real-world driving performance or fair equality of all controllers' information sets.

The frozen expert is **not** a policy trained by this team, and these figures must not be attributed to the project's independently trained SB3 experiments. See the [PPO expert model card](PPO_EXPERT_MODEL_CARD.md) for provenance and known unknowns.

## Audit trail

- [Per-episode normalized records](evaluation_episodes.csv)
- [Per-density CSV, including Wilson bounds and available expert latency/cost fields](evaluation_summary.csv)
- [Original copied IDM source](sources/idm_validation.csv)
- [Original copied expert source](sources/pretrained_expert_validation.csv)
- [Original copied expert aggregate](sources/pretrained_expert_summary.json)
- [Frozen expert identity/manifest](sources/pretrained_expert_manifest.json)
