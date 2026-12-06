# Grishma’s MPPI checklist

The evidence links below cover the original 97 requests. Shared definitive testing and its reporting are deferred.

## 1. Freeze the MPPI benchmark

- [x] I recommend keeping the existing three-block procedural benchmark, rather than changing the road network. Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] MetaDrive 0.4.3, commit fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1 Pinned MetaDrive revision in the environment lock. [Evidence](requirements.txt)
- [x] MetaDriveEnv Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] map=3 (three procedurally generated road blocks) Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] Three lanes, each 3.5 m wide Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] Traffic densities: 0, 0.05, 0.10, 0.20 One episode per validation seed and density. [Evidence](results/validation/episodes.csv)
- [x] Trigger traffic, random_traffic=False Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] accident_prob=0 Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] Physics timestep 0.02 s Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] decision_repeat=5, giving 0.1 s per control step Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] 1000-step maximum episode length Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] Identical vehicle models, action limits, and native MetaDrive termination rules Default ego vehicle, two normalized continuous actions and primary native termination settings match the documented team protocol. [Evidence](drive_compare/project9_policy.py)
- [x] No privileged access to future traffic trajectories The observer reads current traffic state and estimates future motion from measurements. [Evidence](drive_compare/run.py)
- [x] Make the vehicle, lane, traffic, and termination settings explicit in the MPPI environment configuration so they can be checked against the common settings. Explicit settings in team_env(). [Evidence](drive_compare/project9_policy.py)
- [x] The same (seed, density) should generate the same initial road network, route, ego state, and traffic configuration for every policy. Fresh PPO resets at seed 200 matched the MPPI and MPC records at all four densities for sampled road geometry, route checkpoints, initial ego state and initial traffic. [Evidence](results/provenance/ppo_environment_parity.json)
- [x] Optional. I don't propose changing the primary maps. If time allows, we can include longer procedural road networks as a separate generalization experiment. Forty new episodes on five- and seven-block roads used the frozen policy and the original 100 s limit. The three-block reference uses 20 matched validation cases. [Evidence](results/provenance/long_roads.json)

## 2. Reset MPPI for every episode

- [x] Creates a fresh MetaDrive environment. Each episode creates its environment and closes it in a finally block. [Evidence](scripts/validate_frozen.py)
- [x] Resets to the specified scenario seed. Each run explicitly resets to its seed, checks the map, constructs TeamMPPI and executes the episode. [Evidence](drive_compare/project9_episode.py)
- [x] Constructs a new MPPI controller. Each run explicitly resets to its seed, checks the map, constructs TeamMPPI and executes the episode. [Evidence](drive_compare/project9_episode.py)
- [x] Reinitializes its random sampler, observation history, and nominal control sequence. New adapter, empty observation history, new optimizer and fixed sampler seed per episode. [Evidence](drive_compare/project9_policy.py)
- [x] Evaluates the episode. Each run explicitly resets to its seed, checks the map, constructs TeamMPPI and executes the episode. [Evidence](drive_compare/project9_episode.py)
- [x] Closes the environment. Each episode creates its environment and closes it in a finally block. [Evidence](scripts/validate_frozen.py)
- [x] Please verify repeatability by running the same scenario independently and after other scenarios. Compare reset fingerprints and outcomes. Seed 811 in isolation and after seed 800 produced matching fingerprints and driving traces. [Evidence](results/provenance/reset_check.json)
- [x] If the correction changes results, the previous validation and evaluation results should be identified as coming from the earlier evaluator, and the affected experiments rerun. 480 paired historical reset comparisons are preserved separately, labelled with original and corrected outcomes. [Evidence](results/provenance/reset_comparison.csv)

## 3. Document development and validation

- [x] Which seeds were used during initial MPPI development? Historical native and custom city runs are documented in the model notes and scenario manifest. [Evidence](MPPI_CONFIGURATION.md)
- [x] Which map configurations and traffic densities were used? Earlier map, route and traffic seeds and densities are documented in the historical manifest. [Evidence](results/provenance/historical_scenarios.csv)
- [x] Were the samples, prediction horizon, sampling temperature, noise levels, and cost weights tuned on those scenarios, or selected heuristically? The model notes distinguish tuning from engineering defaults and list historical alternatives. [Evidence](MPPI_CONFIGURATION.md)
- [x] Which alternative parameter values were tested? Historical development records separate tested alternatives, heuristic weights and fixed noise/temperature defaults. [Evidence](results/provenance/dev_selection_episodes.csv)
- [x] Were any of the final-test seeds used during controller development? Selection used the development and selection-validation seed lists. The historical source records the order of selection and freeze. [Evidence](results/provenance/selection_design.json)
- [x] Use the shared 200–299 development seed range for additional MPPI tuning, followed by validation on 800–899. Five development seeds, ten selection-validation seeds and all 100 validation seeds for integration. [Evidence](README.md)
- [x] Please retain earlier experiments and document them rather than replacing their history. Earlier scenario manifests, candidate results, and the reset-only comparison are preserved in provenance. [Evidence](results/provenance)

## 4. Select the cruising speed

- [x] Evaluate MPPI at reference speeds of 6.5, 8.0, and 9.5 m/s. Candidate manifest includes the three speeds, both models, all three horizons and both sample counts. [Evidence](results/validation/frozen.json)
- [x] Please assess each speed on the same development scenarios and traffic densities. Five seeds from 200-299 were paired across four densities. Ten seeds from 800-899 were used for validation. [Evidence](results/provenance/selection_design.json)
- [x] Collision-free destination success Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Vehicle collision rate Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Road departure rate Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Timeout and stall rate Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Route completion Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Actual average driving speed Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Travel time among successful episodes Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Decision computation time Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [x] Select a speed that balances safety and completion efficiency. Validation selected 8 m/s, simple model, 20 steps and 128 samples. [Evidence](results/validation/frozen.json)
- [x] Please retain appropriate curvature-based slowing, collision avoidance, and stopping behavior. We're selecting reference speeds, not forcing vehicles to maintain a constant speed. Curvature caps the speed reference. Footprint checks, stopping and braking are present in the controller. [Evidence](drive_compare/project9_policy.py)
- [x] Use the best validated MPPI speed target for the final main comparison. Validation selected 8 m/s, simple model, 20 steps and 128 samples. [Evidence](results/validation/frozen.json)
- [x] Optional. If feasible, provide MPPI results at the common target speed (e.g., 8 m/s) so the team can distinguish speed-reference effects from controller-design effects. Every primary validation episode uses the frozen 8 m/s target. [Evidence](results/validation/episodes.csv)

## 5. Test the bicycle prediction models

- [x] Compare the MPPI bicycle prediction dynamics with MetaDrive’s simulator physics. Report page 2 gives states, actions, equations, parameter sources and the Bullet physics comparison. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Evaluate the open-loop accuracy of both candidate MPPI predictors on development scenarios, for example over 1-, 2-, and 4-second horizons. Both predictors were evaluated at 1, 2 and 4 seconds on the same 338 development windows. [Evidence](results/provenance/open_loop_rmse.json)
- [x] For MPPI, I recommend testing whether incorporating the calibrated steering and acceleration dynamics from the MPC model improves prediction accuracy and closed-loop performance. At 8 m/s, H40 and K128, the identified model reduced prediction error but achieved 17/20 goals versus 19/20 with the simple model. The development table lists crashes and road exits. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] A one-step steering delay IdentifiedMPPI.predict implements the delayed steering state, speed-dependent yaw response, fitted drive/brake coefficients and drag. [Evidence](drive_compare/project9_policy.py)
- [x] Speed-dependent steering response IdentifiedMPPI.predict implements the delayed steering state, speed-dependent yaw response, fitted drive/brake coefficients and drag. [Evidence](drive_compare/project9_policy.py)
- [x] Calibrated throttle/braking acceleration IdentifiedMPPI.predict implements the delayed steering state, speed-dependent yaw response, fitted drive/brake coefficients and drag. [Evidence](drive_compare/project9_policy.py)
- [x] Longitudinal drag IdentifiedMPPI.predict implements the delayed steering state, speed-dependent yaw response, fitted drive/brake coefficients and drag. [Evidence](drive_compare/project9_policy.py)
- [x] Use the MPPI comparison to distinguish the effect of prediction-model fidelity from the effect of the optimizer. A shared predictor is optional for the main comparison. At 8 m/s, H40 and K128, the identified model reduced prediction error but achieved 17/20 goals versus 19/20 with the simple model. The development table lists crashes and road exits. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Optional. If feasible, supply the MPPI side of a secondary comparison using the same identified bicycle model as MPC. Identified vehicle coefficients were tested inside MPPI on 20 development cases. [Evidence](results/provenance/dev_selection_episodes.csv)
- [x] Please preserve the original models as baselines so we can report whether the additional modeling actually helps. Both candidate models and their development outcomes are preserved. [Evidence](results/provenance/dev_selection_episodes.csv)

## 6. Run the MPPI sensitivity study

- [x] Run a small, controlled MPPI hyperparameter sensitivity study. Candidate manifest includes the three speeds, both models, all three horizons and both sample counts. [Evidence](results/validation/frozen.json)
- [x] Compare prediction horizons of 20, 40, and 60 steps. Candidate manifest includes the three speeds, both models, all three horizons and both sample counts. [Evidence](results/validation/frozen.json)
- [x] Compare 128 versus 256 sampled trajectories. Candidate manifest includes the three speeds, both models, all three horizons and both sample counts. [Evidence](results/validation/frozen.json)
- [x] Evaluate whether the longer horizon or additional samples improve success enough to justify extra computation. The report compares goals, road exits, crashes and mean latency by horizon and sampling budget. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Revisit steering/throttle sampling noise and temperature only if there's a clear reason based on rollout diversity or optimization behavior. Conditional request resolved. Noise and temperature remained fixed engineering defaults. No dedicated noise or temperature sweep was claimed. [Evidence](README.md)
- [x] Check the effect of prediction-model improvements on road-following and collision avoidance. At 8 m/s, H40 and K128, the identified model reduced prediction error but achieved 17/20 goals versus 19/20 with the simple model. The development table lists crashes and road exits. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Preserve the currently frozen settings as the reference configuration. The frozen manifest includes the reference and the alternatives that entered selection. [Evidence](results/validation/frozen.json)
- [x] Please avoid doing an enormous hyperparameter search. A small number of purposeful experiments, varying one major factor at a time, will be more useful for the final report. Candidate manifest includes the three speeds, both models, all three horizons and both sample counts. [Evidence](results/validation/frozen.json)
- [x] Report mean, p95, and maximum MPPI decision times and the percentage exceeding the 100 ms control interval. A mean below 100 ms alone does not establish a hard real-time guarantee. Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)

## 7. Standardize MPPI observations

- [x] Same 50 m sensing radius. MPPI uses active vehicles within 50 m, current pose, velocity and dimensions, with route lane geometry and width. The published MPC configuration specifies the same access. [Evidence](drive_compare/run.py)
- [x] Same definition of which vehicles are currently observable. MPPI uses active vehicles within 50 m, current pose, velocity and dimensions, with route lane geometry and width. The published MPC configuration specifies the same access. [Evidence](drive_compare/run.py)
- [x] Prefer currently active vehicles only. MPPI uses active vehicles within 50 m, current pose, velocity and dimensions, with route lane geometry and width. The published MPC configuration specifies the same access. [Evidence](drive_compare/run.py)
- [x] Same current ego and nearby-vehicle state fields, including positions, velocities, headings, and dimensions. MPPI uses active vehicles within 50 m, current pose, velocity and dimensions, with route lane geometry and width. The published MPC configuration specifies the same access. [Evidence](drive_compare/run.py)
- [x] Same access to the current route and road boundaries. MPPI uses active vehicles within 50 m, current pose, velocity and dimensions, with route lane geometry and width. The published MPC configuration specifies the same access. [Evidence](drive_compare/run.py)
- [x] No future ground-truth traffic trajectories or future simulator random outcomes. The observer reads current traffic state and estimates future motion from measurements. [Evidence](drive_compare/run.py)
- [x] Disclose that MPPI uses privileged current simulator state. For comparison, PPO initially uses MetaDrive’s 275-dimensional sensor-based observation with LiDAR and navigation features. Page 3 describes the 50 m MPPI state inputs and the 275-dimensional PPO observation with LiDAR and navigation features. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Describe this as a system-level comparison because the methods receive different observations. Page 3 explains how information access affects the interpretation of the system-level comparison. [Evidence](reports/Grishma_MPPI_Report.docx)

## 8. Classify timeouts

- [x] Let's retain 1000 steps (100 simulated seconds) as the primary benchmark because this is what our existing results use. Primary results retain the 1000-decision limit and separate the longer diagnostics. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Timeouts caused by continuing to make progress but running out of time. Per-episode timeout_progress records at least 0.5 percentage points of net progress during the final 10 s. [Evidence](results/validation/episodes.csv)
- [x] Timeouts caused by persistent stalling or deadlock. Per-episode terminal_stall distinguishes persistent stalling at the cap from an earlier slow interval. [Evidence](results/validation/episodes.csv)
- [x] Failures attributable to excessively conservative speed targets. The historical reset-corrected 5 m/s reference timed out in 14/40 paired validation cases. Those 14 reached the goal at 6.5 m/s. [Evidence](results/provenance/reset_validation_episodes.csv)
- [x] Optional. If feasible, run a separate 2000-step sensitivity experiment with the same frozen MPPI policy and assess how the longer duration changes success rates. Forty frozen three-block validation episodes used the 200 s cap. The report also compares the two limits for longer roads. [Evidence](results/provenance/extended_episodes.csv)
- [x] We should not silently replace the existing 1000-step benchmark with 2000 steps. Primary results retain the 1000-decision limit and separate the longer diagnostics. [Evidence](reports/Grishma_MPPI_Report.docx)

## 9. Freeze MPPI and run the final seeds

- [x] Reserve the definitive common comparison for the coordinated team run. The validation entry point is restricted to the validation split. [Validation scope](README.md)
- [x] Use development and validation seeds for selection. The release runner accepts validation seeds 800 through 899. [Evidence](scripts/validate_frozen.py)
- [ ] Select the MPPI configuration using development and validation scenarios, freeze its parameters, and evaluate it once on the same final scenarios as the other methods. Configuration freeze is complete. The definitive common comparison is deferred at the team’s request. [Evidence](results/validation/frozen.json)
- [x] We'll preserve 2000–2099 as previously evaluated results rather than discarding them. The earlier test suite is retained and separately labelled in the original-versus-corrected comparisons. [Evidence](results/provenance/reset_comparison.csv)

## 10. Write the MPPI report

- [x] Actual bicycle-model dynamics and comparison with MetaDrive's simulator physics. Report page 2 gives states, actions, equations, parameter sources and the Bullet physics comparison. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Report the parameters used by MPPI. Report pages 2-3 give the model, objective, weights, noise, sampling budget, forecast assumptions and update interval. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Exact state and action definitions Report page 2 gives states, actions, equations, parameter sources and the Bullet physics comparison. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Complete discrete-time vehicle dynamics equations Report page 2 gives states, actions, equations, parameter sources and the Bullet physics comparison. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Effective vehicle parameters and their source Report page 2 gives states, actions, equations, parameter sources and the Bullet physics comparison. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Prediction horizon and update rate Report pages 2-3 give the model, objective, weights, noise, sampling budget, forecast assumptions and update interval. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] MPPI objective, sampling parameters, and cost weights Report pages 2-3 give the model, objective, weights, noise, sampling budget, forecast assumptions and update interval. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Traffic prediction assumptions Report pages 2-3 give the model, objective, weights, noise, sampling budget, forecast assumptions and update interval. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Solver and sampling settings Report pages 2-3 give the model, objective, weights, noise, sampling budget, forecast assumptions and update interval. [Evidence](reports/Grishma_MPPI_Report.docx)
- [x] Development/validation seed sets The report and historical development notes identify the seed subsets, tuning stages, ranking criteria and fixed defaults. [Evidence](README.md)
- [x] Hyperparameter candidates tested and selection criteria The report and historical development notes identify the seed subsets, tuning stages, ranking criteria and fixed defaults. [Evidence](README.md)
- [x] Final frozen configuration Validation selected 8 m/s, simple model, 20 steps and 128 samples. [Evidence](results/validation/frozen.json)
- [x] Decision-time statistics Per-density table gives episode counts, denominators, progress, speeds, successful arrival time and per-decision timing statistics. [Evidence](results/validation/by_density.csv)
- [ ] Final evaluation results and reproducibility information Validation outcomes, source and reproduction commands are published. Definitive comparison reporting is deferred. [Evidence](README.md)
- [x] Please distinguish tuned parameters from chosen defaults, and development results from validation and final-test results. The report and historical development notes identify the seed subsets, tuning stages, ranking criteria and fixed defaults. [Evidence](README.md)
