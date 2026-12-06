# MPPI results

| Question | File or folder |
| --- | --- |
| How did the frozen controller perform? | [400 primary validation episodes](val/end/mppi.csv) · [Summary by density](val/end/by_density.csv) |
| Which maps did it drive? | [100 three-block validation maps](maps_evaluated.csv), one row per seed with route length, navigation checkpoints and sampled geometry fingerprint |
| Where are the original traces and timings? | [Episode JSON and NPZ by density](val/end/records/) · [Per-step decision times in milliseconds](val/end/mppi.times.npz), keyed by `mppi\|end\|density label\|seed` |
| Which parameters were compared? | [Development sweep summary](sweeps/dev_sweep_summary.csv) · [Development candidate folders](sweeps/dev/end/) · [Validation candidate folders](sweeps/val/end/) |
| How accurately did the bicycle model predict motion? | [Open-loop errors by horizon](model_validation.csv), with position in metres, heading in radians and speed in m/s |
| What other roads were evaluated? | [Five- and seven-block runs](val/long_roads/) · [Native-road development scenarios](dev/report_protocol/) · [City tuning scenarios](city_practice/tuning/mppi/) · [Eight additional city cases](city_practice/unseen/mppi/) |
| How can the experiment be checked? | [Controller fingerprint and environment parity checks](reproduction/) |

`val/end` is the primary validation protocol. A collision ends the episode. Seeds 800–899 each have runs at densities 0.00, 0.05, 0.10 and 0.20. Timing and video indexes use the corresponding team labels zero, low, medium and high. The longer-road runs and development sweeps have their own folders and are excluded from the primary 400.
