import argparse
import os

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from datasets.crowd_yolo import Crowd
from models import build_stage2_hybrid_attention_density_network


def normalize_boxes(merged_boxes) -> np.ndarray:
    if merged_boxes is None:
        return np.zeros((0, 4), dtype=float)

    mb = merged_boxes
    if isinstance(mb, (list, tuple)) and len(mb) == 1:
        mb = mb[0]

    def to_float(x):
        if torch.is_tensor(x):
            t = x.detach().cpu()
            if t.numel() == 0:
                return None
            return float(t.view(-1)[0].item())
        try:
            return float(x)
        except Exception:
            return None

    boxes = []

    if torch.is_tensor(mb):
        t = mb.detach().cpu()
        if t.numel() == 0:
            return np.zeros((0, 4), dtype=float)
        if t.dim() == 1:
            if t.numel() >= 4:
                boxes.append([float(t.view(-1)[i].item()) for i in range(4)])
        else:
            t = t.view(-1, t.shape[-1])
            if t.shape[1] >= 4:
                for row in t:
                    boxes.append([float(row[i].item()) for i in range(4)])
        return np.asarray(boxes, dtype=float) if boxes else np.zeros((0, 4), dtype=float)

    if isinstance(mb, (list, tuple)) and len(mb) > 0:
        if isinstance(mb[0], (list, tuple)) and len(mb[0]) >= 4:
            for b in mb:
                x1 = to_float(b[0])
                y1 = to_float(b[1])
                x2 = to_float(b[2])
                y2 = to_float(b[3])
                if None not in (x1, y1, x2, y2):
                    boxes.append([x1, y1, x2, y2])
            return np.asarray(boxes, dtype=float) if boxes else np.zeros((0, 4), dtype=float)

        if torch.is_tensor(mb[0]):
            for t in mb:
                if torch.is_tensor(t) and t.numel() >= 4:
                    tt = t.detach().cpu().view(-1)
                    boxes.append([float(tt[i].item()) for i in range(4)])
            return np.asarray(boxes, dtype=float) if boxes else np.zeros((0, 4), dtype=float)

        try:
            arr = np.asarray(mb, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 4:
                return arr[:, :4].astype(float)
            if arr.ndim == 1 and arr.size >= 4:
                return arr[:4].reshape(1, 4).astype(float)
        except Exception:
            pass

    return np.zeros((0, 4), dtype=float)


def draw_boxes_cv2(img_rgb, merged_boxes, color=(0, 255, 0), thickness=2):
    boxes = normalize_boxes(merged_boxes)
    if boxes.shape[0] == 0:
        return img_rgb

    out_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_rgb.shape[:2]

    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        cv2.rectangle(out_bgr, (x1, y1), (x2, y2), color, thickness)

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def train_collate(batch):
    transposed_batch = list(zip(*batch))
    images = torch.stack(transposed_batch[0], 0)
    points = transposed_batch[1]
    targets = transposed_batch[2]
    st_sizes = torch.FloatTensor(transposed_batch[3])
    return images, points, targets, st_sizes


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end FG-LCNet inference.")
    parser.add_argument("--data-dir", default="path/to/dataset", help="dataset root containing the test folder")
    parser.add_argument("--save-dir", default="checkpoints/FG-LCNet-stage2", help="directory for logs and outputs")
    parser.add_argument("--stage1-weights", default="path/to/stage1_best.pt", help="trained Stage 1 YOLOv11 weights")
    parser.add_argument("--stage2-weights", default=None, help="trained Stage 2 checkpoint; defaults to save-dir/best_val.pth")
    parser.add_argument("--stage1-conf", type=float, default=0.5, help="Stage 1 confidence threshold")
    parser.add_argument("--merge-iou", type=float, default=0.3, help="box merge IoU threshold")
    parser.add_argument("--device", default="0", help="CUDA visible device id")
    parser.add_argument("--output-excel", default="BL.xlsx", help="output Excel filename")
    parser.add_argument("--density-map-visual", type=int, default=0, help="save density-map visualizations")
    parser.add_argument("--boxes", type=int, default=1, help="save detected boxes when visualizing")
    return parser.parse_args()


def main():
    mp.set_start_method("spawn", force=True)
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device.strip()
    os.makedirs(args.save_dir, exist_ok=True)

    datasets = Crowd(
        os.path.join(args.data_dir, "test"),
        512,
        8,
        is_gray=False,
        method="val",
        stage1_weights=args.stage1_weights,
        conf=args.stage1_conf,
        merge_iou=args.merge_iou,
    )
    dataloader = torch.utils.data.DataLoader(datasets, 1, shuffle=False, num_workers=1, pin_memory=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_stage2_hybrid_attention_density_network()
    model.to(device)
    stage2_weights = args.stage2_weights or os.path.join(args.save_dir, "best_val.pth")
    model.load_state_dict(torch.load(stage2_weights, map_location=device))
    model.eval()

    if int(args.density_map_visual) == 1:
        os.makedirs(os.path.join(args.save_dir, "yolo_result"), exist_ok=True)

    epoch_minus = []
    epoch_acc = []
    results = []

    for inputs, count, name, merged_boxes in dataloader:
        print(merged_boxes)
        inputs = inputs.to(device)
        assert inputs.size(0) == 1, "the batch size should equal to 1"

        with torch.set_grad_enabled(False):
            outputs = model(inputs)
            pred_count = np.floor(torch.sum(outputs).item())
            temp_minu = len(count[0]) - pred_count
            print(name, temp_minu, len(count[0]), pred_count)
            epoch_minus.append(temp_minu)
            acc = 1 - abs(temp_minu) / len(count[0])
            epoch_acc.append(acc)
            results.append(
                {
                    "Image Name": name[0],
                    "Ground Truth Count": len(count[0]),
                    "Predicted Count": pred_count,
                    "Error": temp_minu,
                }
            )

        if int(args.density_map_visual) == 1:
            original_img = cv2.cvtColor(cv2.imread(os.path.join(args.data_dir, "test", name[0] + ".jpg")), cv2.COLOR_BGR2RGB)
            h, w = original_img.shape[:2]
            dm = outputs.squeeze().detach().cpu().numpy()
            dm_resized = cv2.resize(dm, (w, h), interpolation=cv2.INTER_LINEAR)
            original_with_boxes = draw_boxes_cv2(original_img, merged_boxes, color=(0, 255, 0), thickness=3)

            plt.figure()
            plt.imshow(original_with_boxes)
            plt.imshow(dm_resized, cmap=plt.cm.jet, alpha=0.5)
            plt.axis("off")
            plt.savefig(
                os.path.join(args.save_dir, "yolo_result", name[0] + "_overlay.jpg"),
                dpi=200,
                pad_inches=0,
                bbox_inches="tight",
            )
            plt.close()

            if int(args.boxes) == 1:
                cv2.imwrite(
                    os.path.join(args.save_dir, "yolo_result", name[0] + "_boxes.jpg"),
                    cv2.cvtColor(original_with_boxes, cv2.COLOR_RGB2BGR),
                )

            plt.figure()
            plt.imshow(dm_resized, cmap=plt.cm.jet)
            plt.axis("off")
            plt.savefig(
                os.path.join(args.save_dir, "yolo_result", name[0] + "_dm.jpg"),
                bbox_inches="tight",
                pad_inches=0,
            )
            plt.close("all")

    df = pd.DataFrame(results)
    df.to_excel(os.path.join(args.save_dir, args.output_excel), index=False)
    print(f"Results saved to {os.path.join(args.save_dir, args.output_excel)}")

    epoch_minus = np.array(epoch_minus)
    mse = np.sqrt(np.mean(np.square(epoch_minus)))
    mae = np.mean(np.abs(epoch_minus))
    acc = np.mean(epoch_acc)
    log_str = "Final Test: mae {}, mse {}, acc {}".format(mae, mse, acc)
    with open(os.path.join(args.save_dir, "yolo_mae_mse.txt"), "a") as f:
        f.write(log_str + "\n")


if __name__ == "__main__":
    main()
