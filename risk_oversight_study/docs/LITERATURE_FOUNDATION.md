# Literature foundation

This prototype is an observational warning monitor. It does not reproduce any of the methods below; it borrows
specific design ideas from them and keeps their limits in view.

| Source | Idea we use | What we do NOT claim |
|---|---|---|
| Simplex-Drive: runtime safety assurance for learning-enabled control of autonomous vehicles ([arXiv:2109.13446](https://arxiv.org/abs/2109.13446)) | An **independent supervisor** that watches a learning-enabled controller at run time and decides when the situation is unsafe. Our monitor is independent of the controller and is the same for PPO, IDM and MPC. | No switching to a safety controller, no formal safety guarantee. Our monitor only warns. |
| Safe Driving via Expert Guided Policy Optimization, EGPO ([PMLR v164](https://proceedings.mlr.press/v164/peng22a.html)) | A **guardian** that intervenes based on an explicit intervention criterion. We use physically interpretable criteria (predicted time to collision, predicted time to road departure). | We do not train with a guardian and do not reproduce EGPO's criterion. |
| Human-AI Copilot Optimization, HACO ([project page](https://decisionforce.github.io/HACO/)) | Motivation: human takeover is a realistic safety layer for learned driving policies in MetaDrive. | HACO uses human interventions during policy learning; we do not reproduce it and use no human data. |
| Systematic review and meta-analysis of takeover performance in conditionally automated driving ([PubMed 33307821](https://pubmed.ncbi.nlm.nih.gov/33307821/)) | A warning is only useful if it comes **early enough for a human to take over**, so we report **warning lead time**, not just detection. | We do not measure or simulate human response times; lead time is the time between warning and incident in simulation. No single human takeover time is assumed to be universal. |

Design choices supported by these sources: an independent, controller-agnostic supervisor; interpretable
intervention criteria; evaluation of lead time. Choices that are our own research assumptions (and are calibrated on
development seeds): the 3 s collision and 2 s road prediction horizons, the 0.3 m safety margin, the warning
thresholds, the 1 s event-merging rule and the false-alarm budget.
