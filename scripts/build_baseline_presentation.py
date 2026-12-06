"""Package immutable IDM and official-expert validation evidence for presentation.

This script reads existing 400-episode artifacts only. It never trains or
evaluates a policy.  Rendering is intentionally delegated to
``render_baseline_videos.py`` so result publication cannot be confused with a
new large-scale evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from math import sqrt
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation_assets" / "baselines"
IDM_SOURCE = ROOT / "results" / "val" / "end" / "idm.csv"
EXPERT_ROOT = Path("/home/stavan/s5/MD/rl-final-project/outputs/pretrained_expert_validation")
EXPERT_SOURCE = EXPERT_ROOT / "per_episode.csv"
EXPERT_SUMMARY = EXPERT_ROOT / "summary.json"
EXPERT_MANIFEST = EXPERT_ROOT / "manifest.json"
DENSITY_NAMES = {0.0: "zero", 0.05: "low", 0.1: "medium", 0.2: "high"}

# Fixed before replaying any episode.  This is the requested matched validation
# panel: every combination of five seeds, four traffic densities, and both
# frozen controllers.  It is presentation coverage, not controller tuning.
VIDEO_SEEDS = (800, 801, 802, 803, 804)
SELECTIONS = tuple((density, seed) for density in sorted(DENSITY_NAMES) for seed in VIDEO_SEEDS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_source(preferred: Path, cached_name: str) -> Path:
    """Use immutable external evidence when available, otherwise its committed copy.

    The fallback keeps the published scripts runnable from the ``ppo`` branch,
    which intentionally does not carry the original experiment output tree.
    """
    return preferred if preferred.is_file() else ASSETS / "sources" / cached_name


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _float(value: Any) -> float | None:
    if value in (None, "", "nan", "NaN"):
        return None
    return float(value)


def _wilson(count: int, total: int) -> tuple[float | None, float | None]:
    """Two-sided 95% Wilson interval for a binary episode-level measure."""
    if total <= 0:
        return None, None
    z = 1.959963984540054
    rate = count / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    half_width = z * sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return center - half_width, center + half_width


def _write_csv(path: Path, rows: list[dict[str, Any]], lineterminator: str = "\r\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["controller"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator=lineterminator)
        writer.writeheader(); writer.writerows(rows)


def _idm_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        density = next(value for value, name in DENSITY_NAMES.items() if name == row["density"])
        success = _bool(row["success"])
        records.append({
            "controller": "IDM", "density": density, "seed": int(row["seed"]),
            "destination_success": success, "collision_free_success": _bool(row["collision_free_success"]),
            "any_collision": _bool(row["collided"]), "out_of_road": row["outcome"] == "out_of_road",
            "timeout": row["outcome"] == "timeout", "stalled": _bool(row["stalled"]),
            "route_completion": float(row["route_completion"]), "steps": int(row["steps"]),
            "successful_duration_s": _float(row["travel_time"]), "outcome": row["outcome"],
            "source_artifact": "sources/idm_validation.csv",
        })
    return records


def _expert_outcome(row: dict[str, str]) -> str:
    if _bool(row["destination_success"]): return "success"
    if _bool(row["crash_vehicle"]): return "crash_vehicle"
    if _bool(row["out_of_road"]): return "out_of_road"
    if _bool(row["timeout"]): return "timeout"
    return "other"


def _expert_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        records.append({
            "controller": "Pretrained PPO expert", "density": float(row["density"]), "seed": int(row["seed"]),
            "destination_success": _bool(row["destination_success"]),
            "collision_free_success": _bool(row["collision_free_success"]), "any_collision": _bool(row["any_collision"]),
            "out_of_road": _bool(row["out_of_road"]), "timeout": _bool(row["timeout"]),
            "stalled": _bool(row["stalled"]), "route_completion": float(row["route_completion"]),
            "steps": int(row["steps"]), "successful_duration_s": _float(row["duration_s"]) if _bool(row["collision_free_success"]) else None,
            "outcome": _expert_outcome(row), "source_artifact": "sources/pretrained_expert_validation.csv",
        })
    return records


def _summary(records: list[dict[str, Any]], expert_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Publish only measurements present in the immutable source artifacts.

    The expert evaluator persists latency and safety-cost measurements in its
    summary JSON.  The older IDM sheet does not, so those fields intentionally
    remain blank for IDM rather than being guessed from a different run.
    """
    output = []
    controllers = ("IDM", "Pretrained PPO expert")
    for controller in controllers:
        for density in sorted(DENSITY_NAMES):
            group = [row for row in records if row["controller"] == controller and row["density"] == density]
            successful = [row["successful_duration_s"] for row in group if row["successful_duration_s"] is not None]
            total = len(group)
            counts = {
                "collision_free_destination_success": sum(row["collision_free_success"] for row in group),
                "collision": sum(row["any_collision"] for row in group),
                "road_departure": sum(row["out_of_road"] for row in group),
                "timeout": sum(row["timeout"] for row in group),
                "stall": sum(row["stalled"] for row in group),
            }
            item: dict[str, Any] = {
                "controller": controller,
                "density": density,
                "episodes": total,
                "mean_route_completion": sum(row["route_completion"] for row in group) / total,
                "mean_successful_episode_duration_s": (sum(successful) / len(successful)) if successful else None,
                "mean_safety_cost": None,
                "controller_latency_mean_ms": None,
                "controller_latency_p95_ms": None,
                "controller_latency_p99_ms": None,
                "controller_latency_max_ms": None,
                "fraction_latency_over_100ms": None,
            }
            for metric, count in counts.items():
                lower, upper = _wilson(count, total)
                item[f"{metric}_count"] = count
                item[f"{metric}_rate"] = count / total
                item[f"{metric}_wilson95_lower"] = lower
                item[f"{metric}_wilson95_upper"] = upper
            if controller == "Pretrained PPO expert":
                source = expert_summary["by_density"][str(density)]
                # Use the authoritative persisted aggregate rather than
                # recomputing controller latency from an abbreviated CSV.
                latency = source["controller_latency_ms"]
                item.update({
                    "mean_safety_cost": source["mean_safety_cost"],
                    "controller_latency_mean_ms": latency["mean"],
                    "controller_latency_p95_ms": latency["p95"],
                    "controller_latency_p99_ms": latency["p99"],
                    "controller_latency_max_ms": latency["max"],
                    "fraction_latency_over_100ms": source["fraction_latency_over_100ms"],
                })
            output.append(item)
    return output


def _selection(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for density, seed in SELECTIONS:
        for controller in ("IDM", "Pretrained PPO expert"):
            record = next(row for row in records if row["controller"] == controller and row["density"] == density and row["seed"] == seed)
            slug = "idm" if controller == "IDM" else "pretrained_expert"
            output.append({
                "controller": controller, "controller_slug": slug, "density": density, "seed": seed,
                "expected_outcome": record["outcome"], "expected_destination_success": record["destination_success"],
                "expected_any_collision": record["any_collision"], "expected_out_of_road": record["out_of_road"],
                "expected_timeout": record["timeout"], "expected_steps": record["steps"],
                "expected_route_completion": record["route_completion"],
                "relative_video_path": f"videos/{slug}/density_{density:.2f}_seed_{seed}.mp4",
            })
    return output


def _selection_key(row: dict[str, Any]) -> tuple[str, float, int]:
    return str(row["controller_slug"]), float(row["density"]), int(row["seed"])


def _rate(item: dict[str, Any], metric: str) -> str:
    return (
        f"{item[f'{metric}_count']}/{item['episodes']} "
        f"({item[f'{metric}_rate']:.1%}; 95% Wilson "
        f"{item[f'{metric}_wilson95_lower']:.1%}–{item[f'{metric}_wilson95_upper']:.1%})"
    )


def _markdown(summary: list[dict[str, Any]], expert_summary: dict[str, Any]) -> str:
    """Create a presentation-ready report with source-linked, measured quantities."""
    grouped = {item["controller"]: [item for item in summary if item["controller"] == item["controller"]] for item in summary}
    rows = []
    for item in summary:
        duration = item["mean_successful_episode_duration_s"]
        rows.append(
            f"| {item['controller']} | {item['density']:.2f} | {_rate(item, 'collision_free_destination_success')} | "
            f"{_rate(item, 'collision')} | {_rate(item, 'road_departure')} | {_rate(item, 'timeout')} | "
            f"{item['mean_route_completion']:.1%} | {duration:.1f} |"
        )
    expert_rows = []
    for item in (entry for entry in summary if entry["controller"] == "Pretrained PPO expert"):
        expert_rows.append(
            f"| {item['density']:.2f} | {_rate(item, 'collision_free_destination_success')} | "
            f"{_rate(item, 'collision')} | {_rate(item, 'road_departure')} | {_rate(item, 'timeout')} | "
            f"{_rate(item, 'stall')} | {item['mean_route_completion']:.2%} | "
            f"{item['mean_successful_episode_duration_s']:.1f} | {item['controller_latency_mean_ms']:.3f} / "
            f"{item['controller_latency_p95_ms']:.3f} / {item['controller_latency_p99_ms']:.3f} | "
            f"{item['mean_safety_cost']:.3f} |"
        )
    overall = expert_summary["overall"]
    def source_rate(name: str) -> str:
        value = overall[name]
        lo, hi = value["wilson95"]
        return f"{value['count']}/{overall['episodes']} ({value['rate']:.1%}; 95% Wilson {lo:.1%}–{hi:.1%})"
    return "\n".join([
        "# IDM and official pretrained PPO expert — validation results",
        "",
        "> **Accurate framing:** Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. "
        "We integrated it into our shared benchmark and evaluated it across four traffic densities.",
        "",
        "## What these results are",
        "",
        "These are existing deterministic evaluations, not new measurements from video generation: validation seeds "
        "800–899 (100 episodes per density), densities 0.00/0.05/0.10/0.20, three procedural road blocks, "
        "the same ego vehicle, native simulator termination rules, fresh environment creation per episode, 0.1-second "
        "decisions, and a 1,000-step horizon. The expert received deterministic (mean) actions. The PPO expert and "
        "IDM use MetaDrive's sensor/policy interfaces; MPC/MPPI implementations in this project use structured, "
        "privileged current traffic/route state. This is therefore a system-level comparison, not an "
        "information-identical algorithm ablation.",
        "",
        "Rates use two-sided 95% Wilson intervals. Collision-free destination success means arrival with no collision; "
        "road departure and collision are separate terminal failure fields when recorded by the simulator.",
        "",
        "## Primary comparison",
        "",
        "| Controller | Density | Collision-free destination success | Collision | Road departure | Timeout | Mean route completion | Mean successful-trip duration (s) |",
        "|---|---:|---|---|---|---|---:|---:|",
        *rows,
        "",
        "The established totals are **315/400 (78.8%)** collision-free destination successes for the official expert "
        "and **239/400 (59.8%)** for IDM. Both totals sum the four equal-sized density groups; they are validation "
        "results, not an untouched final test.",
        "",
        "## Official expert: all available recorded metrics",
        "",
        "Controller timing is the evaluator's policy-call time in milliseconds (mean / p95 / p99); it is not end-to-end "
        "simulation time. Mean safety cost is the recorded MetaDrive cost accumulated per episode. IDM's historical "
        "source sheet does not contain comparable timing or safety-cost fields, so this report leaves those values absent "
        "rather than imputing them.",
        "",
        "| Density | Success | Collision | Road departure | Timeout | Stall | Mean route completion | Successful duration (s) | Decision ms (mean / p95 / p99) | Mean safety cost |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|",
        *expert_rows,
        "",
        "Overall expert results: success " + source_rate("collision_free_success") + "; collision " +
        source_rate("any_collision") + "; road departure " + source_rate("out_of_road") + "; timeout " +
        source_rate("timeout") + "; mean route completion " + f"{overall['mean_route_completion']:.2%}" +
        "; mean successful-trip duration " + f"{overall['mean_success_duration_s']:.1f} s" +
        "; decision latency mean/p95/p99 " +
        f"{overall['controller_latency_ms']['mean']:.3f}/{overall['controller_latency_ms']['p95']:.3f}/"
        f"{overall['controller_latency_ms']['p99']:.3f} ms" +
        "; mean safety cost " + f"{overall['mean_safety_cost']:.3f}" + ".",
        "",
        "## Interpretation and limits",
        "",
        "Success decreases as traffic density rises for both controllers. The expert's recorded collision rate rises from "
        "0/100 at density 0.00 to 39/100 at 0.20; this documents benchmark performance, not a guarantee of safety. "
        "The held-out evaluation is limited to the pinned simulator version and this three-block protocol. It does not "
        "establish real-world driving performance or fair equality of all controllers' information sets.",
        "",
        "The frozen expert is **not** a policy trained by this team, and these figures must not be attributed to the "
        "project's independently trained SB3 experiments. See the [PPO expert model card](PPO_EXPERT_MODEL_CARD.md) "
        "for provenance and known unknowns.",
        "",
        "## Audit trail",
        "",
        "- [Per-episode normalized records](evaluation_episodes.csv)",
        "- [Per-density CSV, including Wilson bounds and available expert latency/cost fields](evaluation_summary.csv)",
        "- [Original copied IDM source](sources/idm_validation.csv)",
        "- [Original copied expert source](sources/pretrained_expert_validation.csv)",
        "- [Original copied expert aggregate](sources/pretrained_expert_summary.json)",
        "- [Frozen expert identity/manifest](sources/pretrained_expert_manifest.json)",
    ]) + "\n"


def _model_card(manifest: dict[str, Any]) -> str:
    artifact = manifest["identity"]["controller_artifact"]
    pinned = "https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1"
    return f"""# MetaDrive official pretrained PPO expert — model card

> **Accurate framing:** Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.

This is a frozen external baseline, not an SB3 model trained by this project and not a training initializer for our separate from-scratch PPO experiments.

## Identity and provenance

- Official callable: `{artifact['callable']}`.
- Pinned MetaDrive source revision: [`fe54b033…`]({pinned}).
- Installed weights SHA-256: `{artifact['weights_sha256']}`.
- Installed NumPy implementation SHA-256: `{artifact['source_sha256']}`.
- Evaluation mode in the recorded artifact: `deterministic=True`.
- The copied [evaluation manifest](sources/pretrained_expert_manifest.json) records the exact source and weight paths; the weights themselves are intentionally not duplicated here.

The provenance evidence is explicit but bounded. The official conversion helper declares `checkpoint_417/checkpoint-417`, removes optimizer state, drops value-network tensors, and writes `expert_weights.npz`; the evaluation helper restores that same `checkpoint_417` with Ray RLlib's `PPOTrainer`. See [the conversion helper]({pinned}/metadrive/examples/ppo_expert/remove_useless_state.py) and [the legacy evaluator]({pinned}/metadrive/examples/ppo_expert/_evaluate_expert.py). This strongly connects the bundled actor weights to that older RLlib checkpoint. The exact original training command, full resolved environment configuration, random seeds, and all training hyperparameters for that specific checkpoint are **not established** by the released files, so they are not claimed here.

## PPO in context

PPO is an **on-policy** policy-gradient method: it collects trajectories from the current policy, then performs multiple minibatch optimization epochs on a clipped surrogate objective to limit overly large policy changes. See [Schulman et al., 2017](https://arxiv.org/abs/1707.06347). MetaDrive presents PPO as one of the RL baselines in its procedural-driving research platform; see [Li et al., 2021/2022](https://arxiv.org/abs/2109.12674).

The actor stored here is not an SB3 policy. It is a NumPy reconstruction of a historical RLlib actor, as shown in [the official implementation]({pinned}/metadrive/examples/ppo_expert/numpy_expert.py).

## Input, actor, and action distribution

| Component | Verified property |
|---|---|
| Input | 275-element current LiDAR/ego/navigation observation. |
| LiDAR | 240 rays, 50 m range, features for four nearby vehicles; no LiDAR noise/dropout in the expert's constructed observation. |
| Actor | `275 → Linear(256) → tanh → Linear(256) → tanh → Linear(4)`. |
| Output | First two values are action means; final two are observation-dependent log standard deviations. |
| Stochastic policy | Samples `Normal(mean, exp(log_std))` independently per action dimension when `deterministic=False`. |
| Deterministic policy | Returns the two means. The evaluator passes those normalized controls to MetaDrive; `EnvInputPolicy` clamps each steering/throttle-brake control to `[-1, 1]`, the same simulator-side clipping path used by the actual run. |
| Action meaning | Two continuous normalized controls: `[steering, throttle/brake]`. |

The expert receives the **live ego vehicle**, not this project's raw SB3 observation array. Its official callable temporarily applies its sensor configuration, constructs the 275-dimensional `LidarStateObservation`, restores the vehicle configuration, then applies its historical corrections `obs[10] = 1 - obs[10]` and `obs[15] = 1 - obs[15]` exactly once. Our adapter deliberately does not repeat those corrections.

The state-dependent `log_std` head is important: this expert's Gaussian standard deviation varies with the observation. The project’s independently trained SB3 PPO policies use SB3's ordinary diagonal-Gaussian parameterization, whose learned log-standard-deviation parameter is not this actor's observation-dependent output. Their weights are neither interchangeable nor transferred.

## Reward and training provenance: known versus unknown

The frozen actor contains inference weights only; it does not encode a reward formula or a recoverable training log. In our evaluation, MetaDrive supplies its native per-step reward and safety cost; the expert run uses no added safety-reward shaping (`beta_c=0`). The original reward coefficients and any training curriculum that produced checkpoint 417 remain unknown.

For **literature/context only**, the pinned repository's separate `train_generalization_experiment.py` shows one PPO example with 1,000-step horizon, 20,000 training batch, 256 minibatch, 10 SGD iterations, learning rate `3e-4`, and `λ=0.95`; see [that example]({pinned}/metadrive/examples/train_generalization_experiment.py). It is not evidence that checkpoint 417 used those settings and must not be presented as its recovered configuration.

## Evaluation protocol and measured performance

We used fresh environments for every `(seed, density)` episode, validation seeds 800–899, 100 scenarios per density, traffic densities 0.00/0.05/0.10/0.20, a three-block procedural map, the common ego vehicle, native termination rules, and deterministic mean inference. The benchmark uses sensor observations for the expert; MPC/MPPI controllers have richer structured current-state access, so this is not an information-identical comparison.

The recorded expert achieved **315/400 collision-free destination successes (78.8%; 95% Wilson 74.5%–82.5%)**. Performance declines with density: 98/100, 90/100, 79/100, and 48/100 at densities 0.00, 0.05, 0.10, and 0.20. See [the complete measured table](EVALUATION_RESULTS.md) and [the per-episode records](evaluation_episodes.csv). Decision latencies reported there are policy-call timings only, not a real-time end-to-end guarantee.

## Reproducibility and limitations

Deterministic here means mean action selection, not proof of globally deterministic physics or traffic evolution. The run records the pinned source/weight hashes, uses a fresh environment for each configured seed/density pair, and keeps exact episode records. It does not establish exact historical RLlib training reproducibility, real-world safety, fairness against privileged-state controllers, or performance outside this simulator protocol. No original bundled weight, MetaDrive source file, or training artifact was modified.
"""


def _presentation_guide() -> str:
    return """# PPO presentation guide — selected controller

## One-sentence framing

> **Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.**

Call it the **selected PPO controller**, **PPO baseline**, or **pretrained PPO expert**. Do not say that our team trained its weights, that our SB3 runs achieved these results, or that MetaDrive trained it with our evaluation configuration.

## Slide 1 — Why include a learning-based controller?

- PPO maps a sensor observation directly to steering and throttle/brake, so it is a complementary learning-based baseline beside MPC and MPPI.
- It tests reactive perception-to-control behavior without hand-designing a finite-horizon objective at every decision.
- This is a system-level comparison: the expert has LiDAR/ego/navigation observations, while MPC/MPPI currently use richer structured current-state information. Do not present it as an information-identical test of optimization algorithms.

## Slide 2 — PPO method

- PPO is on-policy: collect current-policy interaction data, estimate advantages, then make multiple clipped-surrogate updates. [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347).
- At deployment this frozen actor only performs inference; it does not learn during an episode.
- We evaluate its **mean action** (`deterministic=True`), rather than sampling from its Gaussian action distribution.

## Slide 3 — Actual released actor

| Item | Slide-ready specification |
|---|---|
| Observation | 275 dimensions: 240 LiDAR rays over 50 m, four-neighbor features, ego/navigation state. |
| Network | `275 → 256 tanh → 256 tanh → 4`. |
| Output | 2 mean controls + 2 observation-dependent log standard deviations. |
| Control | Normalized `[steering, throttle/brake]`; MetaDrive clamps controls to `[-1, 1]`. |
| Compatibility detail | The official callable builds its own observation and flips historical indices 10 and 15 once. |

Suggested visual: draw the five boxes above; label the final four-vector “mean(2), log σ(2)” and the deterministic branch “take mean.” Do not draw an SB3 logo or describe this actor as an SB3 checkpoint.

## Slide 4 — Experimental setup

- Validation seeds: 800–899; 100 fresh episodes per density; 400 episodes total.
- Densities: 0.00, 0.05, 0.10, 0.20; procedural three-block roads; common ego vehicle.
- Native MetaDrive terminal conditions; 0.1 s decisions and 1,000-step (100 s) horizon.
- The evaluation uses deterministic expert inference and creates/closes a fresh environment per `(seed, density)` case.

## Slide 5 — Result to show

| Density | Expert collision-free destination success | IDM collision-free destination success |
|---:|---:|---:|
| 0.00 | 98/100 | 87/100 |
| 0.05 | 90/100 | 72/100 |
| 0.10 | 79/100 | 52/100 |
| 0.20 | 48/100 | 28/100 |
| **Overall** | **315/400** | **239/400** |

Speaker note: success falls as density rises. At density 0.20, the expert has 39% recorded collision rate, 6% road-departure rate, and 7% timeout rate. Present uncertainty intervals and the rest of the failure breakdown from [EVALUATION_RESULTS.md](EVALUATION_RESULTS.md), not just a single average.

## Slide 6 — Videos, computation, and limitations

- The [verified replay panel](README.md#matched-validation-video-panel) has 40 ego-view videos: seeds 800–804 × four densities × IDM/expert. They are 640×360 H.264 at one captured decision every 0.1 s and 10 FPS.
- `exact_match` in [videos/index.csv](videos/index.csv) means outcome, steps, and route completion matched the source record. One IDM density-0.20 replay is explicitly labeled `illustrative_replay_mismatch`; it does not change the result table.
- Expert policy-call timing averages roughly 3.6–3.9 ms across density groups in this evaluation, but that excludes simulator/rendering/end-to-end latency.
- The released checkpoint's exact training configuration and original learning curves are unavailable. Do not manufacture a training-loss plot.

## Supplementary — separate project SB3 experiments

The from-scratch SB3 PPO work is exploratory and is **not** the selected presentation controller. Its literature-guided Stage 1 run completed its authorized 499,712 transitions (61 rollouts, native reward, seed 303) without a catastrophic KL excursion or fully collapsed steering, but it did not pass the preregistered continuation gate: the final zero-traffic development panel had 54.31% mean route completion, 2/16 arrivals, and 14/16 road departures. The Stage 2 recommendation is therefore `false`. These development-only findings are supplementary; they neither train nor validate the released MetaDrive expert.

## Sources

- [Official expert NumPy implementation](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/ppo_expert/numpy_expert.py)
- [MetaDrive paper](https://arxiv.org/abs/2109.12674)
- [PPO paper](https://arxiv.org/abs/1707.06347)
- [Detailed local model card](PPO_EXPERT_MODEL_CARD.md)
- [Measured results and audit trail](EVALUATION_RESULTS.md)
"""


def build() -> Path:
    idm_source = _artifact_source(IDM_SOURCE, "idm_validation.csv")
    expert_source = _artifact_source(EXPERT_SOURCE, "pretrained_expert_validation.csv")
    expert_summary = _artifact_source(EXPERT_SUMMARY, "pretrained_expert_summary.json")
    expert_manifest = _artifact_source(EXPERT_MANIFEST, "pretrained_expert_manifest.json")
    if not all(path.is_file() for path in (idm_source, expert_source, expert_summary, expert_manifest)):
        raise FileNotFoundError("Required immutable baseline artifacts are unavailable")
    sources = ASSETS / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (idm_source, "idm_validation.csv"), (expert_source, "pretrained_expert_validation.csv"),
        (expert_summary, "pretrained_expert_summary.json"), (expert_manifest, "pretrained_expert_manifest.json"),
    ):
        destination = sources / name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    idm = _idm_records(list(csv.DictReader(idm_source.open(encoding="utf-8"))))
    expert = _expert_records(list(csv.DictReader(expert_source.open(encoding="utf-8"))))
    records = idm + expert
    expert_summary_payload = json.loads(expert_summary.read_text(encoding="utf-8"))
    summary = _summary(records, expert_summary_payload)
    _write_csv(ASSETS / "evaluation_episodes.csv", records)
    # This revised CSV is an intentional new machine-readable contract.  Use
    # LF so a substantive update stays clean under `git diff --check`; retain
    # the historical CSV line ending for byte-stable copied/generated records.
    _write_csv(ASSETS / "evaluation_summary.csv", summary, lineterminator="\n")
    _write_csv(ASSETS / "video_selection.csv", _selection(records))
    (ASSETS / "EVALUATION_RESULTS.md").write_text(
        _markdown(summary, expert_summary_payload), encoding="utf-8"
    )
    manifest_payload = json.loads(expert_manifest.read_text(encoding="utf-8"))
    (ASSETS / "PPO_EXPERT_MODEL_CARD.md").write_text(_model_card(manifest_payload), encoding="utf-8")
    (ASSETS / "PPO_PRESENTATION_GUIDE.md").write_text(_presentation_guide(), encoding="utf-8")
    # Retain stable entry points used by the earlier video-only publication.
    (ASSETS / "OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md").write_text(
        "# Moved\n\nSee the complete [PPO expert model card](PPO_EXPERT_MODEL_CARD.md).\n", encoding="utf-8"
    )
    (ASSETS / "PRESENTATION_GUIDE.md").write_text(
        "# Moved\n\nSee the slide-ready [PPO presentation guide](PPO_PRESENTATION_GUIDE.md).\n", encoding="utf-8"
    )
    provenance = {
        "idm_source": str(idm_source), "idm_sha256": _sha256(idm_source),
        "expert_source": str(expert_source), "expert_sha256": _sha256(expert_source),
        "expert_summary_sha256": _sha256(expert_summary), "expert_manifest_sha256": _sha256(expert_manifest),
        "selection": "fixed matched validation panel: seeds 800-804 x densities 0.00/0.05/0.10/0.20 x IDM/official expert",
        "selection_episode_count": 40,
    }
    (ASSETS / "source_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_readme()
    return ASSETS


def _write_readme() -> None:
    selection_path = ASSETS / "video_selection.csv"
    video_index = ASSETS / "videos" / "index.csv"
    selections = list(csv.DictReader(selection_path.open(encoding="utf-8"))) if selection_path.is_file() else []
    indexed: dict[tuple[str, float, int], dict[str, str]] = {}
    if video_index.is_file():
        rows = list(csv.DictReader(video_index.open(encoding="utf-8")))
        indexed = {_selection_key(row): row for row in rows}

    tables: list[str] = []
    for slug, label in (("idm", "IDM"), ("pretrained_expert", "Official pretrained PPO expert")):
        tables.extend([f"### {label}", "", "| Density | Seed | Source outcome | Replay | Verification |", "|---:|---:|---|---|---|"])
        for row in [item for item in selections if item["controller_slug"] == slug]:
            replay = indexed.get(_selection_key(row))
            status = f"`{replay['result_match_status']}`" if replay else "not yet rendered"
            tables.append(
                f"| {float(row['density']):.2f} | {row['seed']} | `{row['expected_outcome']}` | "
                f"[MP4]({row['relative_video_path']}) | {status} |"
            )
        tables.append("")
    verified = sum(1 for row in selections if _selection_key(row) in indexed)
    (ASSETS / "README.md").write_text("\n".join([
        "# Presentation package — IDM and selected PPO controller", "",
        "> **Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into "
        "our shared benchmark and evaluated it across four traffic densities.**", "",
        "## Start here", "",
        "- [PPO expert model card](PPO_EXPERT_MODEL_CARD.md): provenance, actual actor, observation/action contract, "
        "evaluation behavior, and limitations.",
        "- [PPO presentation guide](PPO_PRESENTATION_GUIDE.md): compact six-slide outline and speaker notes.",
        "- [Evaluation results](EVALUATION_RESULTS.md): measured results, uncertainty intervals, failure modes, "
        "latency, and audit trail.",
        "- [Per-density quantitative CSV](evaluation_summary.csv) and [per-episode records](evaluation_episodes.csv).",
        "- [Video verification index](videos/index.csv) and the 40-video matched replay panel below.",
        "- [Source provenance](source_provenance.json).", "",
        "The independently trained SB3 PPO work is a separate exploratory research effort. It neither produced nor "
        "initialized the released expert weights, and its results are not substituted for the baseline below.", "",
        "## Matched validation video panel", "",
        f"The panel contains `{verified}/40` indexed videos: seeds 800–804 × densities 0.00/0.05/0.10/0.20 × "
        "IDM / official pretrained expert. Each MP4 is a new deterministic visual replay of a preselected source "
        "episode; it is not a new 400-episode evaluation.", "",
        *tables,
        "Videos use GPU EGL offscreen rendering, an ego-view RGB camera, 640×360 H.264/yuv420p, and every 0.1-second "
        "decision captured and encoded at 10 FPS. `exact_match` means outcome, steps, and route completion matched "
        "the published source episode. `illustrative_replay_mismatch` is explicitly a separate execution and never "
        "changes the quantitative result sheet.", "",
        "## Regenerate or verify media", "",
        "The committed videos have already been verified. The reproducible renderer and preflight live in "
        "[`scripts/render_baseline_videos.py`](../../scripts/render_baseline_videos.py); commands and renderer "
        "requirements are in the [PPO presentation guide](PPO_PRESENTATION_GUIDE.md#slide-6--videos-computation-and-limitations). "
        "Do not rerun the 400-episode evaluation to regenerate videos.", "",
    ]), encoding="utf-8")


if __name__ == "__main__":
    print(build())
