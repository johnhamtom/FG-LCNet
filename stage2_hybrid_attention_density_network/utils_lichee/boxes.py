from ultralytics import YOLO
import os
from PIL import Image
import numpy as np

from typing import List, Sequence, Optional, Tuple, Union
import numpy as np

def _to_float(x):
    # torch tensor / numpy scalar / python number -> float
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)

def _box_to_xyxy(box) -> List[float]:
    # box: [x1,y1,x2,y2] each can be tensor([..]) etc.
    return [_to_float(v) for v in box]

def _clip_box(b, w: Optional[int]=None, h: Optional[int]=None):
    x1,y1,x2,y2 = b
    if w is not None:
        x1 = max(0.0, min(x1, w-1))
        x2 = max(0.0, min(x2, w-1))
    if h is not None:
        y1 = max(0.0, min(y1, h-1))
        y2 = max(0.0, min(y2, h-1))
    return [x1,y1,x2,y2]

def _area(b):
    x1,y1,x2,y2 = b
    return max(0.0, x2-x1) * max(0.0, y2-y1)

def _inter_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2-x1) * max(0.0, y2-y1)

def compute_iou_xyxy(a, b, eps=1e-9):
    inter = _inter_area(a, b)
    ua = _area(a) + _area(b) - inter
    return inter / (ua + eps)

def compute_ios_xyxy(a, b, eps=1e-9):
    # Intersection over Smaller; values close to 1 indicate near containment or heavy overlap.
    inter = _inter_area(a, b)
    sa = _area(a)
    sb = _area(b)
    sm = min(sa, sb)
    return inter / (sm + eps)

def _uf_find(p, i):
    while p[i] != i:
        p[i] = p[p[i]]
        i = p[i]
    return i

def _uf_union(p, a, b):
    ra = _uf_find(p, a)
    rb = _uf_find(p, b)
    if ra != rb:
        p[rb] = ra

def _merge_once(
    boxes_xyxy: List[List[float]],
    iou_threshold: float,
    ios_threshold: float,
):
    # Filter invalid boxes.
    valid = []
    for b in boxes_xyxy:
        x1,y1,x2,y2 = b
        if x2 > x1 and y2 > y1:
            valid.append([x1,y1,x2,y2])
    if not valid:
        return []

    n = len(valid)
    parent = list(range(n))

    # Union condition: merge if IoU or IoS reaches the threshold.
    for i in range(n):
        for j in range(i+1, n):
            iou = compute_iou_xyxy(valid[i], valid[j])
            if iou >= iou_threshold:
                _uf_union(parent, i, j)
                continue
            ios = compute_ios_xyxy(valid[i], valid[j])
            if ios >= ios_threshold:
                _uf_union(parent, i, j)

    # Group boxes.
    groups = {}
    for idx in range(n):
        r = _uf_find(parent, idx)
        groups.setdefault(r, []).append(valid[idx])

    # Use the enclosing rectangle for each group.
    merged = []
    for group in groups.values():
        x1 = min(b[0] for b in group)
        y1 = min(b[1] for b in group)
        x2 = max(b[2] for b in group)
        y2 = max(b[3] for b in group)
        merged.append([x1,y1,x2,y2])

    return merged

def merge_boxes_no_overlap(
    boxes: Sequence[Sequence],
    iou_threshold: float = 0.5,
    ios_threshold: float = 0.9,
    max_rounds: int = 10,
    clip_hw: Optional[Tuple[int,int]] = None,  # Optional (H,W) boundary clipping.
    eps_stop: float = 1e-3,
):
    """
    Stronger merging: iteratively merge until convergence, prioritizing boxes with heavy overlap or containment.

    Args:
        boxes: list of boxes, each is [x1,y1,x2,y2] (can be tensor/list/np)
        iou_threshold: merge when IoU >= this value
        ios_threshold: merge when IoS >= this value; 0.85-0.95 is usually recommended
        max_rounds: maximum number of merge iterations
        clip_hw: pass (H,W) to clip box coordinates to the original image boundary
        eps_stop: convergence criterion; stop when coordinate changes are small

    Returns:
        merged_boxes: list[list[float]], with obvious overlaps reduced as much as possible
    """

    # 1) Convert to float.
    cur = [_box_to_xyxy(b) for b in boxes]

    # 2) Optionally clip boxes to the image boundary.
    if clip_hw is not None:
        H, W = clip_hw
        cur = [_clip_box(b, w=W, h=H) for b in cur]

    # 3) Iteratively merge until stable.
    for _ in range(max_rounds):
        nxt = _merge_once(cur, iou_threshold=iou_threshold, ios_threshold=ios_threshold)

        # Convergence check: same number of boxes and very small coordinate changes.
        if len(nxt) == len(cur):
            cur_sorted = sorted(cur)
            nxt_sorted = sorted(nxt)
            delta = 0.0
            for a, b in zip(cur_sorted, nxt_sorted):
                delta += sum(abs(x-y) for x, y in zip(a, b))
            if delta < eps_stop:
                cur = nxt
                break

        cur = nxt

    # 4) Final cleanup: merge once more if high-IoS overlaps remain.
    cur = _merge_once(cur, iou_threshold=iou_threshold, ios_threshold=ios_threshold)

    return cur



def compute_iou(box1, box2):
    # Compute IoU.
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    if x1_min >= x1_max or y1_min >= y1_max:
        return 0.0
    if x2_min >= x2_max or y2_min >= y2_max:
        return 0.0

    inter_x1 = max(x1_min, x2_min)
    inter_y1 = max(y1_min, y2_min)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0

def keep_boxes_and_blackout_others(image_path, merged_boxes, save_path=""):
    # Read the image and convert it to a NumPy array.
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)

    # Create an all-black mask with shape (H, W, 3).
    mask = np.zeros_like(img_np, dtype=np.uint8)

    # Copy regions inside merged_boxes into the mask.
    for box in merged_boxes:
        x1, y1, x2, y2 = map(int, box)
        # Copy the corresponding source-image region into the mask.
        mask[y1:y2, x1:x2] = img_np[y1:y2, x1:x2]

    # Save the result.
    result_img = Image.fromarray(mask)
    if save_path:
        result_img.save(save_path)
        print(f"Saved processed image to {save_path}")
        return result_img
    else:
        return result_img
