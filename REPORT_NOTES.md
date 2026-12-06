# Grishma’s MPPI checklist

This checklist links each of the 97 project requirements to its implementation or results. The two open items concern the coordinated final evaluation.

## 1. Freeze the MPPI benchmark

- [x] The primary benchmark uses three procedural road blocks. [Evidence](drive_compare/project9_policy.py)
- [x] The environment lock pins MetaDrive 0.4.3 at commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`. [Evidence](requirements.txt)
- [x] The evaluator creates each episode with `MetaDriveEnv`. [Evidence](drive_compare/project9_policy.py)
- [x] The map generator uses `map=3`. [Evidence](drive_compare/project9_policy.py)
- [x] Each road has three lanes, each 3.5 m wide. [Evidence](drive_compare/project9_policy.py)
- [x] Each validation seed runs once at densities 0.00, 0.05, 0.10 and 0.20. [Evidence](results/val/end/mppi.csv)
- [x] The environment uses trigger traffic with `random_traffic=False`. [Evidence](drive_compare/project9_policy.py)
- [x] The benchmark sets the probability of scripted accidents to zero. [Evidence](drive_compare/project9_policy.py)
- [x] MetaDrive advances its physics simulation in 0.02 s increments. [Evidence](drive_compare/project9_policy.py)
- [x] The controller issues one command every five physics steps, or 0.1 s. [Evidence](drive_compare/project9_policy.py)
- [x] The primary episode limit is 1,000 control decisions. [Evidence](drive_compare/project9_policy.py)
- [x] The ego vehicle uses the default vehicle model, normalized steering and throttle/brake commands, and the benchmark’s collision and road-departure rules. [Evidence](drive_compare/project9_policy.py)
- [x] The controller estimates future traffic motion from current measurements and past headings. [Evidence](drive_compare/run.py)
- [x] The environment configuration specifies the vehicle, lane geometry, traffic mode and termination conditions. [Evidence](drive_compare/project9_policy.py)
- [x] For seed 200 at all four densities, the MPPI, MPC and PPO reset checks agreed on sampled road geometry, route checkpoints, ego state and initial traffic. [Evidence](results/reproduction/ppo_environment_parity.json)
- [x] The longer-road experiment evaluated 40 five- and seven-block episodes at the 100 s limit. The three-block reference contained 20 corresponding cases. [Evidence](results/val/long_roads/long_roads.json)

## 2. Reset MPPI for every episode

- [x] Each episode starts in a fresh MetaDrive environment. [Evidence](scripts/validate_frozen.py)
- [x] The evaluator resets the environment to the requested seed and checks the map before taking an action. [Evidence](drive_compare/project9_episode.py)
- [x] The evaluator constructs a new `TeamMPPI` controller after each reset. [Evidence](drive_compare/project9_episode.py)
- [x] The controller starts each episode with sampler seed zero, an empty observation history and a fresh nominal control sequence. [Evidence](drive_compare/project9_policy.py)
- [x] The evaluator records each action, the resulting ego state and the simulator’s event flags until the episode ends. [Evidence](drive_compare/project9_episode.py)
- [x] The evaluator closes each environment in a `finally` block. [Evidence](scripts/validate_frozen.py)
- [x] Seed 811 produced the same initial fingerprint and driving trace when run alone and after seed 800. [Evidence](results/reproduction/reset_check.json)
- [x] The reset comparison table contains 480 paired records with the earlier and corrected outcomes. [Evidence](results/reproduction/reset_comparison.csv)

## 3. Document development and validation

- [x] The configuration notes list the seeds used in the early native-road and custom-city experiments. [Evidence](MPPI_CONFIGURATION.md)
- [x] The historical scenario table records the road layouts, traffic densities and available map, route and traffic seeds. [Evidence](results/city_practice/historical_scenarios.csv)
- [x] The configuration notes identify the parameters tested in sweeps and explain how the remaining values were chosen. [Evidence](MPPI_CONFIGURATION.md)
- [x] The development table records the speed, predictor, horizon and sample count for each candidate. [Evidence](results/sweeps/dev/end/dev_selection_episodes.csv)
- [x] The selection plan identifies the development and validation seeds used to choose the controller. [Evidence](results/sweeps/selection_design.json)
- [x] Final tuning used five development seeds. Ten validation seeds supported selection, and the full validation set covered seeds 800–899. [Evidence](README.md)
- [x] The results guide links the historical scenarios, candidate evaluations and reset comparisons. [Evidence](results/)

## 4. Select the cruising speed

- [x] The speed study evaluated straight-road targets of 6.5, 8.0 and 9.5 m/s. [Evidence](results/val/end/frozen.json)
- [x] Each speed candidate used the same five development seeds at four traffic densities. [Evidence](results/sweeps/selection_design.json)
- [x] The density summary counts collision-free goals out of 100 episodes per density. [Evidence](results/val/end/by_density.csv)
- [x] The density summary counts episodes with a vehicle collision. [Evidence](results/val/end/by_density.csv)
- [x] The density summary counts episodes in which the ego vehicle left the road. [Evidence](results/val/end/by_density.csv)
- [x] The density summary reports timeouts and stalls separately. [Evidence](results/val/end/by_density.csv)
- [x] Mean route completion is reported for each density. [Evidence](results/val/end/by_density.csv)
- [x] Mean realized driving speed is reported in metres per second for each density. [Evidence](results/val/end/by_density.csv)
- [x] Mean travel time is calculated over successful arrivals at each density. [Evidence](results/val/end/by_density.csv)
- [x] The timing summary reports the duration of each controller decision in milliseconds. [Evidence](results/val/end/by_density.csv)
- [x] The selection study chose an 8.0 m/s straight-road target with the simple bicycle predictor. [Evidence](results/val/end/frozen.json)
- [x] The controller reduces its speed reference on curves, checks predicted vehicle clearances and can apply full braking. [Evidence](drive_compare/project9_policy.py)
- [x] The frozen configuration uses the selected 8.0 m/s target, 20 prediction steps and 128 sampled control sequences. [Evidence](results/val/end/frozen.json)
- [x] All 400 primary validation episodes use the 8.0 m/s straight-road target. [Evidence](results/val/end/mppi.csv)

## 5. Test the bicycle prediction models

- [x] The report compares both bicycle predictors with MetaDrive’s three-dimensional Bullet vehicle dynamics. [Evidence](Grishma_MPPI_Report.docx)
- [x] Both predictors were evaluated at 1, 2 and 4 seconds on the same 338 development windows. [Evidence](results/open_loop_rmse.json)
- [x] At 8.0 m/s, 40 steps and 128 samples, the identified predictor reduced open-loop error. In closed-loop driving it reached 17 of 20 goals, compared with 19 for the simple predictor. [Evidence](Grishma_MPPI_Report.docx)
- [x] The identified predictor uses the steering command from the previous decision. [Evidence](drive_compare/project9_policy.py)
- [x] Its yaw response depends on speed and the fitted understeer coefficient. [Evidence](drive_compare/project9_policy.py)
- [x] It uses separate fitted coefficients for throttle and braking. [Evidence](drive_compare/project9_policy.py)
- [x] Its longitudinal model includes speed-dependent drag and a constant acceleration offset. [Evidence](drive_compare/project9_policy.py)
- [x] The development results record goals, crashes and road departures for both predictors under the same conditions. [Evidence](Grishma_MPPI_Report.docx)
- [x] The MPPI development study tested the team’s identified vehicle coefficients on 20 cases. [Evidence](results/sweeps/dev/end/dev_selection_episodes.csv)
- [x] Both predictors and their development results are available for comparison. [Evidence](results/sweeps/dev/end/dev_selection_episodes.csv)

## 6. Run the MPPI sensitivity study

- [x] The candidate manifest lists the configurations used in the sensitivity study. [Evidence](results/val/end/frozen.json)
- [x] The horizon study evaluated 20, 40 and 60 control steps. [Evidence](results/val/end/frozen.json)
- [x] The sampling study evaluated 128 and 256 candidate trajectories per decision. [Evidence](results/val/end/frozen.json)
- [x] The report compares goals, crashes, road departures and mean decision time across horizons and sample counts. [Evidence](Grishma_MPPI_Report.docx)
- [x] The study held temperature and sampling noise fixed at their engineering defaults. [Evidence](README.md)
- [x] The closed-loop results show how changing the predictor affected road following and collision avoidance. [Evidence](Grishma_MPPI_Report.docx)
- [x] The freeze manifest identifies the selected configuration and the alternatives considered during selection. [Evidence](results/val/end/frozen.json)
- [x] The study used a targeted set of candidates to examine speed, prediction model, horizon and sampling budget. [Evidence](results/val/end/frozen.json)
- [x] The density summary reports mean, 95th-percentile and maximum decision time and the percentage above 100 ms. [Evidence](results/val/end/by_density.csv)

## 7. Standardize MPPI observations

- [x] The traffic observer uses a 50 m radius around the ego vehicle. [Evidence](drive_compare/run.py)
- [x] A vehicle becomes observable when it is active in the simulation and within the sensing radius. [Evidence](drive_compare/run.py)
- [x] The final observer filters out vehicles waiting for their traffic trigger. [Evidence](drive_compare/run.py)
- [x] The controller receives the ego state and nearby vehicles’ current positions, velocities, headings and dimensions. [Evidence](drive_compare/run.py)
- [x] The controller reads the current route, lane geometry and lane widths. [Evidence](drive_compare/run.py)
- [x] Traffic predictions extrapolate from observations available at the current decision. [Evidence](drive_compare/run.py)
- [x] MPPI uses current simulator state. The report also describes PPO’s 275-dimensional observation, which includes LiDAR and navigation features. [Evidence](Grishma_MPPI_Report.docx)
- [x] The report explains how differences in observation access affect the interpretation of the controller comparison. [Evidence](Grishma_MPPI_Report.docx)

## 8. Classify timeouts

- [x] The primary validation benchmark allows 100 simulated seconds per episode. [Evidence](Grishma_MPPI_Report.docx)
- [x] The evaluator marks a timeout as progressing when net route completion increases by at least 0.5 percentage points during the final 10 s. [Evidence](results/val/end/mppi.csv)
- [x] The terminal-stall flag identifies a vehicle that remains stalled at the time limit. The episode also records earlier stalls. [Evidence](results/val/end/mppi.csv)
- [x] In the historical reset-corrected comparison, 14 of 40 cases timed out at 5 m/s. All 14 reached the goal at the 6.5 m/s candidate setting. [Evidence](results/reproduction/reset_validation_episodes.csv)
- [x] The time-limit study evaluated 40 frozen three-block episodes at 200 s and separately compared the two limits on longer roads. [Evidence](results/val/long_roads/extended_episodes.csv)
- [x] The primary summary uses the 100 s limit. The longer runs are reported separately. [Evidence](Grishma_MPPI_Report.docx)

## 9. Frozen configuration and final evaluation status

- [x] The public validation runner processes seeds 800–899. [Validation scope](README.md)
- [x] The selection plan records which development and validation scenarios determined the freeze. [Evidence](scripts/validate_frozen.py)
- [ ] The controller parameters are frozen. The coordinated final evaluation is pending. [Evidence](results/val/end/frozen.json)
- [x] The reset comparison retains the earlier suite for seeds 2000–2099 and labels its original and corrected outcomes. [Evidence](results/reproduction/reset_comparison.csv)

## 10. Write the MPPI report

- [x] The report explains how the bicycle predictor relates to the simulator’s vehicle dynamics. [Evidence](Grishma_MPPI_Report.docx)
- [x] The parameter table gives the update interval, sampling budget, noise, objective weights and traffic prediction assumptions. [Evidence](Grishma_MPPI_Report.docx)
- [x] The dynamics section defines the ego state and both normalized control inputs. [Evidence](Grishma_MPPI_Report.docx)
- [x] The report gives the discrete-time position, heading and speed updates for each predictor. [Evidence](Grishma_MPPI_Report.docx)
- [x] The vehicle parameters identify the source of the wheelbase, maximum steering, physical dimensions and acceleration coefficients. [Evidence](Grishma_MPPI_Report.docx)
- [x] The frozen controller replans at 10 Hz and predicts 20 steps, covering 2 s. [Evidence](Grishma_MPPI_Report.docx)
- [x] The objective includes route tracking, speed tracking, control changes and penalties for unsafe trajectories. [Evidence](Grishma_MPPI_Report.docx)
- [x] The report describes how MPPI estimates surrounding vehicle motion and checks junction conflicts. [Evidence](Grishma_MPPI_Report.docx)
- [x] The solver draws 128 candidate sequences per decision and weights them using temperature 5. [Evidence](Grishma_MPPI_Report.docx)
- [x] The development and selection tables identify the exact seed subsets used at each stage. [Evidence](README.md)
- [x] The report records the candidate settings and the criteria used to choose among them. [Evidence](README.md)
- [x] The freeze manifest specifies the simple bicycle model, 8.0 m/s target, 20-step horizon and 128 samples. [Evidence](results/val/end/frozen.json)
- [x] The timing results include tail latency and the proportion of decisions exceeding the 100 ms interval. [Evidence](results/val/end/by_density.csv)
- [ ] The validation results and reproduction commands are published. Reporting the coordinated final evaluation remains pending. [Evidence](README.md)
- [x] The report distinguishes tuned settings from fixed defaults and identifies which episodes contributed to selection and validation. [Evidence](README.md)
