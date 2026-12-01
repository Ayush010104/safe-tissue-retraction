# Blend, Don't Switch: safe, tissue-aware autonomous retraction

**Project page:** https://ayush010104.github.io/safe-tissue-retraction/ (served from `docs/`)

An autonomous retractor has to lift tissue far enough to expose what lies beneath, but never past the strain at which
that tissue tears, and that limit differs from tissue to tissue. This repository contains:

- **A limit-active retraction task (`TissueRetractClearance-v0`)** for the simulated da Vinci environment of
  [Singh et al., 2023](https://arxiv.org/abs/2309.00837). In the original task one gentle pull solves every tissue,
  so methods never have to use the tissue limit. In the new task the best safe retraction sits at each tissue's own limit.
- **A blended safety referee**: a task policy and a safety policy whose Gaussian actions are combined as a product of
  experts. The safety weight rises smoothly as a peak-strain critic predicts the strain nearing the tissue's safe limit.
  A strain barrier filter guards the first 100 training episodes.
- **Baselines**: PEAK v2 (single policy with a peak-strain critic), SAC-Lagrangian, and LEASH+ (two policies with a
  switching, line-search referee).
- **Analysis**: the wrong-limit stress test that exposed the original benchmark's blind spot, and toy-model checks of
  the theory.

Simulation only. Work in progress: a paper is in preparation.

## Main results (clearance task)

Safe success = target reached while holding the tissue, with the strain never above the safe limit (0.5 × failure
strain) and no tear. 50 fixed test episodes per tissue; mean over seeds, per-seed values in brackets. Policies are
trained on fragile (failure strain 0.30) and tough (0.63) tissue; liver (0.47) is never seen in training.

| Method | Seeds | Fragile | Liver (unseen) | Tough | Max over limit |
|---|---|---|---|---|---|
| PEAK v2 (single policy, peak-strain critic) | 3 | 5% (6, 4, 4) | 23% (8, 30, 32) | 40% (24, 54, 42) | 0% |
| Blended referee, sharp gate (ours) | 3 | 37% (42, 68, 2) | 67% (78, 62, 62) | 76% (94, 72, 62) | 2% |
| Blended referee, soft gate | 3 | 15% (6, 16, 22) | 59% (34, 68, 76) | 78% (78, 74, 82) | 2% |

Tissue tears during training (1,000 episodes per seed): PEAK v2 31, 10, 16; blended referee (sharp gate) 0, 0, 0.
After the warm-up, however, the blended referee goes over the safe limit during
training more often than PEAK v2 (episodes per seed: 29, 15, 21 against 5, 3, 10). A limit-aware scripted expert reaches
80% / 80% / 85% (no result file is shipped for this; run a trainer with `--eval_only expert` to measure it). The full tables, including the referee-removed ablation, the
original task (`TissueRetractExposure-v0`) and the wrong-limit stress test, are in [`results/RESULTS.md`](results/RESULTS.md).

## Setup

Tested with Python 3.10 on Linux (CPU only).

```bash
git clone https://github.com/Ayush010104/safe-tissue-retraction.git
cd safe-tissue-retraction
bash setup.sh
```

On macOS, prefix the command with `CFLAGS="-Dfdopen=fdopen"` so that pybullet compiles.

`setup.sh` clones the base simulator ([tissue_retract](https://github.com/Amritpal-001/tissue_retract), which
contains SurRoL) into `third_party/` at the commit used for these results, copies this project's task files from
`surrol_ext/` into it, registers the environments, and installs the dependencies with pip. To use an existing checkout
instead, run `BASE_DIR=/path/to/tissue_retract bash setup.sh`.

## Reproduce

```bash
# Train and test PEAK v2 and the blended referee, one seed each (~75 min on 2 CPU cores, run in parallel)
bash scripts/run_clearance.sh "peak 1" "blend 1"
# Ablations: the original soft gate (0.02) and weaker imitation of the referee
bash scripts/run_clearance.sh "blend_soft 1" "blend_distill 1"
# Tables from your runs
python results/make_tables.py --root runs
```

Each blended-referee run is tested twice: with the referee on (the deployed system) and with it removed (ablation).
Demonstrations (150 per run, from the limit-aware scripted expert) are cached in `cache/demos/`.

Other scripts:

| Command | What it does |
|---|---|
| `python results/make_tables.py` | Rebuilds `results/RESULTS.md` and `results/summary.json` from the shipped per-episode results |
| `python docs/build_data.py` | Rewrites the charts, tables and numbers in `docs/index.html` from `results/` and `theory/` |
| `python theory/toy.py` | Numerical checks of Theorem 1 and Proposition 3, and the rate-limit claim that failed |
| `python theory/check_clearance.py` | Scripted gentle / target-chasing / limit-aware policies on the clearance task |
| `python theory/sweep_exposure_strain.py` | How exposure and clearance grow with strain (why the clearance task was needed) |
| `bash experiments/exposure_task/run.sh "peak 1" "blend 1"` | The original-task experiments |
| `bash experiments/exposure_task/run_wronglimit.sh` | The wrong-limit stress test (needs the original-task runs) |

## Repository layout

```
safe_retract/        train_peak.py (PEAK v2), train_blend.py (blended referee), metrics.py
surrol_ext/          task files added to SurRoL: tissue_retract_exposure.py, tissue_retract_clearance.py, tissue_strain.py
scripts/             run_clearance.sh
experiments/exposure_task/  trainers and launchers for the original task and the wrong-limit test
theory/              toy models and task-design checks, with their outputs
results/             per-episode test results for both tasks, training summaries, make_tables.py, RESULTS.md
docs/                project page (GitHub Pages)
```

## Limitations

- Simulation only (PyBullet mass-spring cloth, literature failure strains). No phantom, ex-vivo or robot experiments yet.
- The policy observes simulator strain and the tissue's failure strain. If it is told a limit that is too high, every
  method that uses the limit is unsafe, including ours.
- The referee must stay on at deployment. Without it, the trained task policy goes over the limit often.
- Few seeds so far, and fragile tissue is still well below the scripted expert.

## Citation

```bibtex
@misc{safe_tissue_retraction_2026,
  title  = {Blend, Don't Switch: Tissue-Aware Autonomous Retraction with a Blended Safety Referee},
  author = {Patel, Ayush B.},
  year   = {2026},
  note   = {https://github.com/Ayush010104/safe-tissue-retraction}
}
```

Please also cite the base task:

```bibtex
@inproceedings{singh2023tissueretract,
  title     = {Autonomous Soft Tissue Retraction Using Demonstration-Guided Reinforcement Learning},
  author    = {Singh, Amritpal and Shi, Wenqi and Wang, May D.},
  booktitle = {MICCAI 2023 Workshop on Augmented Environments for Computer-Assisted Interventions (AE-CAI)},
  year      = {2023},
  note      = {arXiv:2309.00837}
}
```

## License

MIT (see `LICENSE`). Builds on tissue_retract and SurRoL, both MIT-licensed; see `NOTICE.md`.
