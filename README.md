# WSL_Seg_ToCo

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-STEP 96 x 320 with image-level / scribble labels derived from the ground truth |
| Verdict | **pass** - converged, mIoU above the most-frequent-class reference |
| Metric | val mIoU (19 classes) = **0.0253** (reference: chance / trivial baseline = 0.0182) |
| Training loss, first 10 % → last 10 % | 0.3471 → 0.13688 |
| Compute | 0.012 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

ToCo (Ru et al. 2023) reduced: single-stage ViT (dim 192, depth 6, patch 8), CAM from patch tokens, patch-token contrast (PTC) on confident CAM tokens, online segmentation head trained on CAM pseudo labels after 1/4 of the steps. Workshop: no class-token contrast (CTC), no CRF; 5027 train / 2981 val frames, 3000 steps (first stage); seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsl_seg.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsl_seg.py --model toco
python - <<'EOF'
import json; print(json.load(open("runs/wsl_toco/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
