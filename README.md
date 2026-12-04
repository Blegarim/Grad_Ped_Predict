# Pedestrian Crossing Prediction on PIE

[![CI](https://github.com/Blegarim/Grad_Ped_Predict/actions/workflows/ci.yml/badge.svg)](https://github.com/Blegarim/Grad_Ped_Predict/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Paper:** V. B. Nguyen, B. Hossain, M. A. S. Kamal, K. Yamada.
> *Who Crosses and When: What Event-Anchored Benchmarks Measure in Pedestrian Crossing Prediction.*
> AIAM 2026, IET Conference Proceedings. LaTeX source in [`paper/`](paper/).

A PyTorch codebase for predicting whether a pedestrian is about to cross the road, from dashcam video in the
[PIE dataset](https://data.nvision2.eecs.yorku.ca/PIE_dataset/). It contains a multimodal model (vision
transformer + motion encoder + cross-attention), pose-keypoint and boosted-tree models, and the evaluation
code behind the paper.

## What the paper found

The standard benchmark (the **anchored** protocol) labels a few windows per pedestrian, 1–2 s before a
reference moment. A car on the road instead sees every pedestrian continuously and has to decide at every
moment (the **streaming** setting). We split the streaming question into two parts: ***who*** will cross,
and ***when*** the crossing starts.

Models trained on the anchored benchmark rank *who* well but get *when* backwards, so their score collapses
to chance on streaming data:

| Model | Trained on | AUC, anchored test | AUC, streaming test | *who* AUC | *when* AUC | Crossers detected at 205 false alarms/h |
|---|---|---:|---:|---:|---:|---:|
| Neural net | anchored (standard) | 0.889 | **0.516** | 0.799 | **0.414** | 15.1 % |
| Neural net | streaming | 0.696 | 0.783 | 0.766 | 0.753 | 42.3 % |
| Boosted trees | anchored (standard) | 0.948 | **0.471** | 0.839 | **0.356** | 22.1 % |
| Boosted trees | streaming | 0.707 | **0.821** | 0.755 | **0.805** | **51.4 %** |

*Who*, *when* and detection are measured on the streaming test split. Mean over 3 seeds (neural net) and 5
seeds (trees). Both learners use the same input: 23 whole-body pose keypoints (DWPose) plus bounding-box
motion and ego speed per frame.

Other findings:

- **Scene context helps *who*, not *when*.** Adding traffic lights, traffic and road layout raises *who*
  from 0.755 to 0.853, above PIE's human intention rating (0.739). No input we tried raised *when* by more
  than 0.043.
- **Per-pedestrian detection.** With scene inputs, the trees warn 92.3 % of crossing pedestrians in time at
  205 false alarms per hour.
- **A timing (hazard) objective does not beat binary training** on the same windows, consistent with
  inputs that carry little timing signal.

Each study's plan was written and committed before its first result (`PREREG.md` files in
[`outputs/diagnostics/`](outputs/diagnostics/)).

## Model

```
context crop frames → ViT backbone    ──┐
                                        ├→ cross-attention → per-task heads → {actions, looks, crosses}
tight crop + motion → motion encoder  ──┘
```

The full model jointly predicts three binary tasks per pedestrian: walking vs standing, looking at traffic
or not, and crossing soon.

| Component | Role |
|---|---|
| ViT backbone | Pretrained `tiny_vit_5m_224` (frozen) over the context crop, or a from-scratch hierarchical windowed-attention ViT. |
| `MotionEncoder` | Temporal CNN over tight crops + Conv1d on box motion + GRU + attention. |
| `CrossAttentionModule` | Motion features query image features, then temporal pooling and per-task heads. |
| `EnsembleModel` | Wires the branches together; ablations swap or drop a branch. |

All modules share `d_model = 128`. Models are chosen through a typed registry: `full`, `ped_local`,
`kinematics_only`, `visual_only`, `vanilla_concat`, `pose_kinematics`, `pose_full`. The pose variants
replace or extend the box motion with 2D pose keypoints.

## Engineering

- **Installable package** (`src/pedpredict/`) with thin one-job CLIs in `scripts/`.
- **Typed configs.** Every parameter lives in `configs/*.yaml`, loaded into frozen dataclasses and
  overridable from the CLI (`--set train.lr=5e-5`). The resolved config is saved with every run.
- **Fast data path.** PIE → sequence windows → LMDB chunks (JPEG crops + motion + labels), with a
  disk-bounded, resumable build for the training split.
- **Tests and CI.** Unit tests plus golden tests that pin module numerics; ruff + pytest run on every push
  (GitHub Actions) and as pre-commit hooks.
- **Honest evaluation.** Thresholds are tuned on validation and frozen for test. Seeds are pooled and
  reported as mean ± sd.

## Repository layout

```
src/pedpredict/
  config/     yaml → dataclass → CLI override merge
  data/       PIE parsing, LMDB writer/reader, sampling, augmentation, pose features
  models/     ViT, motion encoder, cross-attention, ensemble, ablations, registry
  losses/     multitask and hazard (time-to-crossing) losses
  training/   trainer, schedules, metrics
  eval/       evaluation, detection curves, bootstrap, tree study
  baselines/  boosted trees on window summaries
  viz/ export/
scripts/      one-job CLIs (make_sequences, build_lmdb, train, evaluate, ...)
configs/      paths.yaml data.yaml model.yaml train.yaml eval.yaml
tests/        unit + golden characterization tests
paper/        LaTeX source; tables and numbers are generated from result files
docs/         full command reference and glossary
```

## Quick start

Python 3.10–3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e .[dev]

ruff check .
pytest -m "not slow"      # no dataset needed
```

The pinned `torch==2.7.1` installs CPU wheels by default; for GPU training, install the CUDA build from the
PyTorch index (see [setup.md](setup.md)). Optional extras: `.[infer]` for video inference with YOLO
tracking, `.[export]` for ONNX export.

Training needs the PIE dataset. Typical flow:

```bash
python scripts/make_sequences.py --split all
python scripts/build_lmdb.py --split val
python scripts/train.py --set eval.model_type=full
python scripts/evaluate.py --split val  --checkpoint <best.pth>
python scripts/evaluate.py --split test --checkpoint <best.pth>
```

- [setup.md](setup.md): fresh machine to trained model, step by step.
- [docs/commands.md](docs/commands.md): every script, plus a glossary of terms used in the code.

## License

[MIT](LICENSE)
