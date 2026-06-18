from PIL import Image
import PIL
import torch.utils.data as data
import os
from glob import glob
import json
import torch
import torchvision.transforms.functional as F
from torchvision import transforms
import random
import numpy as np
import math
from ultralytics import YOLO
from utils_lichee.boxes import  keep_boxes_and_blackout_others, merge_boxes_no_overlap


def random_crop(im_h, im_w, crop_h, crop_w):
    res_h = im_h - crop_h
    res_w = im_w - crop_w
    i = random.randint(0, res_h)
    j = random.randint(0, res_w)
    return i, j, crop_h, crop_w

def cal_innner_area(c_left, c_up, c_right, c_down, bbox):
    inner_left = np.maximum(c_left, bbox[:, 0])
    inner_up = np.maximum(c_up, bbox[:, 1])
    inner_right = np.minimum(c_right, bbox[:, 2])
    inner_down = np.minimum(c_down, bbox[:, 3])
    inner_area = np.maximum(inner_right-inner_left, 0.0) * np.maximum(inner_down-inner_up, 0.0)
    return inner_area

def get_im_list(root_path, json_file):
    with open(json_file) as f:
        im_list = json.load(f)
    im_list = [os.path.join(root_path, x.split('/')[-1]) for x in im_list]
    return im_list

def train_val(im_list, ratio=0.9):
    N = int(float(len(im_list))*ratio)
    idx = torch.randperm(len(im_list))
    train_list = [im_list[i] for i in idx[0:N]]
    val_list = [im_list[i] for i in idx[N+1:]]
    return train_list, val_list

class Crowd(data.Dataset):
    def __init__(self, root_path, crop_size,
                 downsample_ratio, is_gray=False,
                 method='train', resize=False, im_list=None, noise=0,
                 stage1_weights="path/to/stage1_best.pt",
                 conf=0.5,
                 merge_iou=0.3,
                 stage1_output="./output_stage_one.jpg"):

        self.noise = noise
        self.root_path = root_path
        self.resize = resize
        if im_list is None:
            self.im_list = sorted(glob(os.path.join(self.root_path, '*.jpg')))
        else:
            self.im_list = im_list
        if method not in ['train', 'val']:
            raise Exception("not implement")
        self.method = method

        self.c_size = crop_size
        self.d_ratio = downsample_ratio
        assert self.c_size % self.d_ratio == 0
        self.dc_size = self.c_size // self.d_ratio

        if is_gray:
            self.trans = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.trans = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        self.yolo_model = YOLO(stage1_weights)
        self.stage1_conf = conf
        self.merge_iou = merge_iou
        self.stage1_output = stage1_output

    def __len__(self):
        return 1*len(self.im_list)

    def __getitem__(self, item):
        img_path = self.im_list[item % len(self.im_list)]
        gd_path = img_path.replace('jpg', 'npy')
        img = Image.open(img_path).convert('RGB')
        keypoints = np.load(gd_path)

        if self.method == 'train':
            return self.train_transform_with_crop(img, keypoints)
        elif self.method == 'val':
            # Run YOLO inference first.
            results = self.yolo_model(img_path, conf=self.stage1_conf)
            # Extract valid detection boxes.
            boxes = []
            for result in results:
                result.save(filename=self.stage1_output)
                if result.boxes is not None:
                    for box in result.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(float, box)
                        if x2 > x1 and y2 > y1:  # Validity check.
                            boxes.append([x1, y1, x2, y2])

            merged_boxes = merge_boxes_no_overlap(boxes, self.merge_iou)
            result_img = keep_boxes_and_blackout_others(image_path=img_path, merged_boxes=merged_boxes)

            img = self.trans(result_img)
            name = os.path.basename(img_path).split('.')[0]
            if len(keypoints) == 0:
                keypoints = torch.zeros(size=(1,1))

            return img, keypoints, name, merged_boxes

    def train_transform_with_crop(self, img, keypoints):
        """random crop image patch and find people in it"""
        wd, ht = img.size
        st_size = min(wd, ht)
        # print(st_size)
        if st_size < self.c_size:
            c_size = 512
        else:
            c_size = self.c_size

        if st_size < self.c_size:
            raise ValueError(f"Image size ({st_size}) is smaller than the required crop size ({self.c_size}).")

        i, j, h, w = random_crop(ht, wd, c_size, c_size)
        img = F.crop(img, i, j, h, w)
        if len(keypoints) < 1:
            if random.random() > 0.5:
                img = F.hflip(img)
            return self.trans(img), torch.from_numpy(keypoints.copy()).float(), \
                    torch.from_numpy(keypoints.copy()).float(), st_size
        nearest_dis = np.clip(keypoints[:, 2], 4.0, 128.0)

        points_left_up = keypoints[:, :2] - nearest_dis[:, None] / 2.0
        points_right_down = keypoints[:, :2] + nearest_dis[:, None] / 2.0
        bbox = np.concatenate((points_left_up, points_right_down), axis=1)
        inner_area = cal_innner_area(j, i, j+w, i+h, bbox)
        origin_area = nearest_dis * nearest_dis
        ratio = np.clip(1.0 * inner_area / origin_area, 0.0, 1.0)
        mask = (ratio >= 0.3)

        target = ratio[mask]
        keypoints = keypoints[mask]
        keypoints = keypoints[:, :2] - [j, i]  # change coodinate
        if len(keypoints) > 0:
            if random.random() > 0.5:
                img = F.hflip(img)
                keypoints[:, 0] = w - keypoints[:, 0]
        else:
            if random.random() > 0.5:
                img = F.hflip(img)
        return self.trans(img), torch.from_numpy(keypoints.copy()).float(), \
               torch.from_numpy(target.copy()).float(), st_size
