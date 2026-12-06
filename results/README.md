# MPPI results

The primary evaluation covers 400 episodes. Each of the 100 seeds from 800 through 899 has one run at each of four traffic densities. In the directory name `val/end`, `val` denotes the validation split and `end` denotes the protocol in which a collision ends the episode.

| Folder | Contents |
| --- | --- |
| [val/end/](val/end/) | Frozen controller settings, one CSV row per episode, summary statistics by density, and the decision-time archive. The [records folder](val/end/records/) holds the episode JSON files and per-step NPZ traces. |
| [val/long_roads/](val/long_roads/) | Separate experiments on five- and seven-block roads with 100 s and 200 s time limits. |
| [sweeps/dev/end/](sweeps/dev/end/) | Development episodes grouped by candidate speed, predictor, horizon and sampling budget. |
| [sweeps/val/end/](sweeps/val/end/) | Validation episodes used to choose among the shortlisted candidates. |
| [dev/report_protocol/](dev/report_protocol/) | Scenario list for earlier native-road development runs. |
| [city_practice/](city_practice/) | Historical scenario lists, the SCXO demonstration map, city tuning cases and eight additional city cases. |
| [reproduction/](reproduction/) | Source hashes, reset comparisons and checks of the initial map, route and traffic across controllers. |

The [map table](maps_evaluated.csv) lists each validation seed’s route length, navigation checkpoints and sampled road-geometry fingerprint. The [model-validation table](model_validation.csv) reports open-loop prediction errors by horizon, with position in metres, heading in radians and speed in m/s.

Use the [per-episode CSV](val/end/mppi.csv) to look up an outcome by seed and numeric density. In the [timing archive](val/end/mppi.times.npz), the key `mppi|end|medium|800` contains the per-decision times in milliseconds for seed 800 at density 0.10. The timing and video indexes use the labels zero (0.00), low (0.05), medium (0.10) and high (0.20).
