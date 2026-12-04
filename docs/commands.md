# Command reference

Every job is a thin CLI in `scripts/` over a module in `src/pedpredict/`. All of them read `configs/*.yaml`
and accept `--set section.field=value` overrides. For a step-by-step setup on a fresh machine, see
[setup.md](../setup.md).

## Terms used in this repo

| Term | Meaning |
|---|---|
| **Anchored protocol** | The standard PIE/JAAD benchmark: a few windows per pedestrian, ending 1–2 s before a reference moment, labelled by whether the pedestrian crosses. |
| **Streaming protocol** | Windows over a pedestrian's whole track, every 3 frames, labelled by whether a crossing starts within the next ~1 s. This is what a vehicle actually faces. |
| ***Who* / *when*** | The two parts of the streaming label: whether a pedestrian crosses at all, and if so, when the crossing starts. Scored as separate AUCs. |
| **Detection curve** | The main metric: share of crossing pedestrians warned in time, and the lead time, at a fixed false-alarm budget (alarms per hour). |
| **Pre-registration (`PREREG.md`)** | A written analysis plan (hypotheses, metrics, pass/fail thresholds) committed before the first result of a study, so the result cannot shape the test. Each study folder in `outputs/diagnostics/` has one. |
| **Arm** | One model variant in a comparison (e.g. the pose-only arm, the scene arm). |
| **Cached-feature training** | Decode the context crops once, store the frozen backbone's features, and train on those (`--set data.visual_input=cached_features`). Much faster when the backbone is frozen. |
| **Research machine** | The GPU machine that holds the PIE dataset. Steps marked this way need the data; the tests do not. |

## Data pipeline

```bash
python scripts/make_sequences.py --split all            # PIE → data/sequences/sequences_<split>.pkl (+ stats json)
python scripts/make_sequences.py --benchmark            # anchored eval windows → sequences_test_benchmark.pkl
python scripts/build_lmdb.py     --split val            # sequences → preprocessed_<split>/chunk_*.lmdb
python scripts/build_lmdb.py     --split test_benchmark # anchored eval set → preprocessed_test_benchmark
python scripts/build_lmdb_incremental.py --split train  # disk-bounded, resumable build (see setup.md)
python scripts/balance_dataset.py                       # optional offline majority down-sample (default off)
python scripts/augment_dataset.py                       # offline minority-class augmentation
python scripts/extract_pose.py --split all              # pose keypoint cache (--dry-run = synthetic data)
```

`build_lmdb` needs every frame a split uses on disk. `build_lmdb_incremental` extracts only the frames each
chunk uses, builds the chunk, deletes those frames, and resumes from the last finished chunk.

Crops are stored un-normalized (JPEG); ImageNet normalization happens at read time. The stored motion vector
is 9-dim, `(cx, cy, dx, dy, w, h, dw, dh, ego_speed)`, documented in
[data/transforms.py](../src/pedpredict/data/transforms.py). The LMDB schema is in
[data/lmdb_writer.py](../src/pedpredict/data/lmdb_writer.py).

### Pose keypoints

`scripts/extract_pose.py` runs a whole-body pose estimator (DWPose via `rtmlib`, with PIE's ground-truth
boxes as the person prior) once per frame and caches raw `[23, 3]` keypoints. With `pose.enabled`, the
dataset builds a 49-dim box-normalized feature block (joint coordinates, confidences, head and body facing
angles) at read time and appends it to the 9-dim motion vector (58 dims in total). `pose_kinematics` is the
pixel-free model on this input; `pose_full` uses it as the cross-attention query in place of the tight crop.
All pose math is in [data/pose.py](../src/pedpredict/data/pose.py).

## Train and evaluate

The model is chosen by `eval.model_type`: `full`, `ped_local`, `kinematics_only`, `visual_only`,
`vanilla_concat`, `pose_kinematics` or `pose_full`.

```bash
python scripts/train.py    --set eval.model_type=full --set train.lr=5e-5
python scripts/train.py    --resume outputs/runs/<run>/checkpoints/last.pth   # resume into the same run dir;
                                                                          # pass the same --set flags again
python scripts/evaluate.py --split val  --checkpoint <best.pth>   # tune and store thresholds on val
python scripts/evaluate.py --split test --checkpoint <best.pth>   # report test at the frozen val thresholds
python scripts/run_arm.py  --set eval.model_type=full             # train on both protocols, evaluate each
                                                                  # on val+test × anchored+streaming;
                                                                  # --dry-run previews the steps
```

Always evaluate `val` before `test`: thresholds are tuned on val and frozen for test, never tuned on test.

The ViT backbone is set by `model.vit_backbone`. The default is a pretrained, frozen `tiny_vit_5m_224`;
`legacy` selects the from-scratch hierarchical ViT in [models/vit.py](../src/pedpredict/models/vit.py).

## Detection curves and studies

```bash
python scripts/dump_onset_predictions.py --split test --checkpoint <best.pth> --out <dump.npz>
        # per-window probabilities, hazard logits and onset labels
python scripts/report_detection_curve.py --arm "binary=<dump.npz>#p_frame" --arm "hazard=<dump.npz>#p_readout"
        # detection rate + lead time at matched false-alarm budgets; repeat a label to pool seeds
python scripts/export_window_features.py --lmdb preprocessed_test --out outputs/features/pose58/test.npz \
    --check-dump <dump.npz>
        # model inputs + labels → one .npz (metadata only); --check-dump refuses a misaligned export
python scripts/run_tree_study.py verify|run|report --exports outputs/features/pose58
        # boosted-tree study (plan: outputs/diagnostics/tree_study/PREREG.md); CPU only
python scripts/run_scene_audit.py features|run|report
        # which inputs (lights, traffic, layout) move who and when; needs the dataset.
        # run_waiting_audit.py does the same for standing and looking history
python scripts/build_scene_sidecar.py build|check|same-dump
        # scene features encoded for the neural network (plan: outputs/diagnostics/deep_scene/PREREG.md)
python scripts/check_run_config.py --reference <run>/resolved_config.yaml --allow train.seed <--set flags>
        # refuse a run whose config differs from the reference beyond the allowed fields
```

## Utilities

```bash
python scripts/report_distribution.py     # effective per-task sampler distribution
python scripts/count_labels.py            # dataset-stats drift check (nonzero exit on drift)
python scripts/build_feature_cache.py --split all --verify-windows 64
                                          # cache frozen-backbone features for cached-feature training
python scripts/reshuffle_train_lmdb.py --dry-run
                                          # merge train LMDB dirs into one globally shuffled dir;
                                          # --meta-only writes metadata only (for pixel-free models)
python scripts/compute_input_stats.py --out <stats.json>
                                          # per-channel mean/std of the pose input; pass back with
                                          # --set pose.input_stats=<stats.json>
python scripts/visualize.py               # plots and qualitative panels
python scripts/infer_video.py             # video inference; needs the [infer] extra (YOLO detect + track)
python scripts/export_onnx.py             # ONNX export; needs the [export] extra; checks onnxruntime parity
```
