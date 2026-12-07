# Risk-aware oversight: retrospective results

**Question:** can an independent monitor warn a human early enough to take over before a crash?

**Setup:** 250 evaluation episodes on development seeds 250-299 (194.6 simulated driving minutes): pretrained PPO
expert and IDM at densities 0.10 and 0.20 (100 episodes each), frozen MPC at 0.20 (50 episodes). Thresholds were
fixed beforehand on seeds 200-249. The monitor only observes; it never changes the driving.

## Main result (pre-specified operating point: at most 1 false alarm per driving minute on calibration seeds)

| Warning | Threshold | Incidents warned | Median lead time | Warned >= 2 s ahead | False alarms / min |
|---|---|---|---|---|---|
| Collision, predictive (time to collision) | 1.0 s | 68 / 68 | 1.1 s | 8 / 68 | 0.92 |
| Collision, baseline (current distance) | 1.0 m | 63 / 68 | 0.5 s | 16 / 68 | 0.91 |
| Road departure, predictive | 0.5 s | 18 / 18 | 0.3 s | 0 / 18 | 0.81 |
| Road departure, baseline (current clearance) | 0.5 m | 18 / 18 | 0.2 s | 2 / 18 | 0.82 |

By controller (predictive collision warning): PPO 22/22 collisions warned, 1.17 false alarms/min; IDM 42/42, 1.19/min;
MPC 4/4, 0.24/min (MPC drives more cautiously, so it triggers fewer warnings).

## Earlier warnings cost more false alarms (evaluation seeds)

| Time-to-collision threshold | Median lead | Warned >= 2 s ahead | False alarms / min |
|---|---|---|---|
| 1.0 s | 1.1 s | 8 / 68 | 0.92 |
| 2.0 s | 1.75 s | 28 / 68 | 1.73 |
| 3.0 s | 2.5 s | 46 / 68 | 2.70 |

The simple distance baseline at 8 m gives a median lead of 3.3 s and 45/68 warnings >= 2 s ahead at 1.92 false
alarms/min, so at long lead times the constant-velocity prediction is not better than a distance rule. At the tight
false-alarm budget, the predictive warning catches more collisions (68 vs 63) and earlier (1.1 vs 0.5 s).

## Latency
Monitor computation: mean 2.0 ms, 95th percentile 12.8 ms, maximum 53.6 ms per decision; no decision over the
100 ms control period.

## Interpretation
* The monitor detects nearly every incident, but with a low false-alarm rate it warns only about 1 s ahead, and road
  departures only a fraction of a second ahead. That is likely too late for a human who is not already attentive.
* Warning earlier is possible but roughly triples the false-alarm rate, which risks alarm fatigue.
* Implication for AI and Society: a human "take-over" request alone is not a sufficient safety layer; it would need
  an automatic fallback (for example an emergency stop) and clear responsibility rules.

## Limitations
Privileged exact simulator state; constant-velocity forecasts of other cars; no measured human responses; false
alarms include near misses that a human might find reasonable; MetaDrive traffic does not yield like human drivers;
small incident counts for road departures (18) and MPC (7); thresholds are research assumptions.
