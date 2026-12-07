# Evaluation protocol (fixed before evaluation seeds were analysed)

* **Controllers (frozen, unchanged):** MetaDrive's released pretrained PPO expert (deterministic), MetaDrive's IDM
  policy, and the team's frozen MPC (fatemeh branch, target speed 8 m/s, 2 s horizon).
* **Environment:** the team's primary benchmark (MetaDrive 0.4.3 at fe54b03, map=3, 3 lanes of 3.5 m, trigger traffic,
  0.1 s control, 1,000-step limit, native termination, fresh environment per episode).
* **Seeds:** development seeds 200-299 only. Thresholds are chosen on 200-249 (calibration) and reported on 250-299
  (evaluation). Validation seeds 800-899 and test seeds 2000-2099 / 3000-3099 are not used for any number reported
  here. (Seed 802 is used only to visualise the existing presentation video, after thresholds were fixed.)
* **Densities:** 0.10 and 0.20 (where incidents occur).
* **Incident:** an episode ending in a collision or a road departure, at time T.
* **Warning events:** consecutive warning steps of one type, merged when separated by <= 1 s.
* **Match:** a warning event catches an incident of its type if it is still active within the last 0.5 s before T.
  Lead time = T - event onset.
* **False alarm:** every other warning event (including near misses that did not end in an incident), reported per
  driving minute.
* **Threshold choice (on PPO and IDM calibration episodes; MPC is evaluated on seeds 250-299 at density 0.20 only, with the fixed thresholds):** at most 1 false alarm per driving minute; among those, the threshold that warns at least
  2 s ahead before the most incidents (ties: fewer false alarms). Both numbers are research assumptions, not
  human-factors standards. The full threshold trade-off is also reported.
* **Latency:** monitor computation time per decision versus the 100 ms control period.
