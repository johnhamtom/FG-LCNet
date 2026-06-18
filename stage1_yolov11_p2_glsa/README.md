# Stage 1: YOLOv11 + P2 + GLSA

This stage detects litchi fruits with an improved YOLOv11 detector.

## Core Files

- `configs/yolo11-GLSA-p2.yaml`: YOLOv11 architecture with P2/P3/P4/P5 detection outputs.
- `modules/block.py`: GLSA block implementation extracted from the Ultralytics extra module file.

## Notes

Stage 1 is implemented inside the Ultralytics YOLO library. In this repository, `GLSA` already exists in `yolo/ultralytics-main/ultralytics/nn/extra_modules/block.py` and is registered in `yolo/ultralytics-main/ultralytics/nn/tasks.py`.

For a clean Ultralytics checkout:

1. Put the GLSA block code into `ultralytics/nn/extra_modules/block.py`.
2. Register `GLSA` in the parser module list used by `parse_model` in `ultralytics/nn/tasks.py`.
3. Use `configs/yolo11-GLSA-p2.yaml` as the YOLOv11 model config.
