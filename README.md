# FG-LCNet

This is the official repository for **FG-LCNet: A Two-Stage Foreground-Guided Network for Whole-Tree Litchi Counting**.

FG-LCNet follows a two-stage pipeline:

1. **Stage 1: Litchi fruit-cluster detection**
   An improved YOLOv11 detector is used to locate fruit-cluster foreground regions.
2. **Stage 2: Foreground-guided density regression**
   Detection boxes from Stage 1 are used to generate foreground masks. A Hybrid-Attention Density Network then predicts the density map and integrates it to obtain the final fruit count.

## Structure

```text
FG-LCNet/
  stage1_yolov11_p2_glsa/          # Stage-1 YOLOv11-related config and module files
  stage2_hybrid_attention_density_network/
                                    # Density-regression training, inference, and model code
  PDlichee.py                       # Preprocess txt point annotations into npy labels
  requirements.txt
  SOURCE_MAP.md                     # Notes on where the organized code came from
```

## Main Files

- `stage1_yolov11_p2_glsa/configs/yolo11-GLSA-p2.yaml`: Stage-1 detector config.
- `stage1_yolov11_p2_glsa/modules/block.py`: GLSA module implementation.
- `stage2_hybrid_attention_density_network/train_density.py`: Stage-2 density-regression training entry.
- `stage2_hybrid_attention_density_network/infer_density.py`: End-to-end Stage 1 + Stage 2 inference entry.
- `stage2_hybrid_attention_density_network/models/`: Hybrid-Attention Density Network model code.

See `SOURCE_MAP.md` for more details about the source of the organized files.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

For Stage 1, prepare the detection dataset in the standard Ultralytics YOLO format and train the detector with `yolo11-GLSA-p2.yaml`.

For Stage 2, prepare point annotations under `train/`, `val/`, and `test/`. Each image should have a same-name `.txt` file:

```text
0 x_ratio y_ratio
```

Preprocess annotations:

```bash
python PDlichee.py --origin-dir path/to/dataset
```

Train Stage 2:

```bash
cd stage2_hybrid_attention_density_network
python train_density.py --data-dir path/to/dataset --save-dir checkpoints/stage2_density --device 0
```

Run end-to-end inference:

```bash
python infer_density.py \
  --data-dir path/to/dataset \
  --stage1-weights path/to/stage1_best.pt \
  --stage2-weights path/to/best_val.pth \
  --save-dir checkpoints/FG-LCNet-stage2 \
  --device 0
```

## Dataset

The dataset will be released gradually in future updates.

## Acknowledgement

This project refers to and builds on several excellent open-source projects. We thank [**A Generalized Loss Function for Crowd Counting and Localization**](https://github.com/jia-wan/GeneralizedLoss-Counting-Pytorch) (GL crowd-counting project), [**Bayesian Loss for Crowd Count Estimation with Point Supervision**](https://github.com/zhiheng-ma/Bayesian-Crowd-Counting) (BL crowd-counting project), and the [**Ultralytics YOLO**](https://github.com/ultralytics/ultralytics) library for their valuable contributions.
