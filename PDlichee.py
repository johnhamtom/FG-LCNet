from PIL import Image
import numpy as np
import os
from glob import glob
import cv2
import argparse
from matplotlib import pyplot as plt
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def cal_new_size(im_h, im_w, min_size, max_size):
    if im_h < im_w:
        if im_h < min_size:
            ratio = 1.0 * min_size / im_h
            im_h = min_size
            im_w = round(im_w*ratio)
        elif im_h > max_size:
            ratio = 1.0 * max_size / im_h
            im_h = max_size
            im_w = round(im_w*ratio)
        else:
            ratio = 1.0
    else:
        if im_w < min_size:
            ratio = 1.0 * min_size / im_w
            im_w = min_size
            im_h = round(im_h*ratio)
        elif im_w > max_size:
            ratio = 1.0 * max_size / im_w
            im_w = max_size
            im_h = round(im_h*ratio)
        else:
            ratio = 1.0
    return im_h, im_w, ratio


def find_dis(point):
    square = np.sum(point*points, axis=1)
    dis = np.sqrt(np.maximum(square[:, None] - 2*np.matmul(point, point.T) + square[None, :], 0.0))
    dis = np.mean(np.partition(dis, 3, axis=1)[:, 1:4], axis=1, keepdims=True)
    return dis

def generate_data(im_path):
    # Read point coordinates from the corresponding annotation file.
    # im = Image.open(im_path)
    # im_w, im_h = im.size
    # mat_path = im_path.replace('.jpg', '_ann.mat')
    # points = loadmat(mat_path)['annPoints'].astype(np.float32)
    # print(points)
    img = plt.imread(im_path)
    print(type(img))
    im_h,im_w = img.shape[0],img.shape[1]
    print(im_h,im_w)
    gtData = open(im_path.replace('.jpg','.txt'), 'r').readlines()
    points=[]
    for gtline in gtData:
        a = gtline.split(' ')
        # print([round(float(a[1]),6)*float(im_w), round(float(a[2]),6)*float(im_h)])
        points.append([round(float(a[1]),6)*float(im_w), round(float(a[2]),6)*float(im_h)])
    points = np.array(points).astype(np.float32)
    idx_mask = (points[:, 0] >= 0) * (points[:, 0] <= im_w) * (points[:, 1] >= 0) * (points[:, 1] <= im_h)
    points = points[idx_mask]
    # print(idx_mask)
    im_h, im_w, rr = cal_new_size(im_h, im_w, min_size, max_size)
    im = np.array(img)
    if rr != 1.0:
        im = cv2.resize(np.array(im), (im_w, im_h), cv2.INTER_CUBIC)
        points = points * rr
    return Image.fromarray(im), points

def find_dis(point):
    square = np.sum(point*points, axis=1)
    dis = np.sqrt(np.maximum(square[:, None] - 2*np.matmul(point, point.T) + square[None, :], 0.0))
    k = min(4, len(point)) # Some samples contain fewer than 4 annotated points.
    dis = np.mean(np.partition(dis, k-1, axis=1)[:, 1:k], axis=1, keepdims=True)
    return dis

def parse_args():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--origin-dir', default=r'/home/sx636/zyt/data/keypoint_label/easy_20250725/with_background',
                        help='original data directory')
    args = parser.parse_args()
    return args


def rename_images_to_jpg(folder_path):
    """
    Rename all supported image files in the specified folder to use the .jpg suffix.

    :param folder_path: str, target folder path
    """
    # Supported image formats.
    supported_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif', '.jfif', '.cr2'}

    # Iterate over files in the folder.
    for filename in os.listdir(folder_path):
        # Get the file path and extension.
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            name, ext = os.path.splitext(filename)
            ext = ext.lower()  # Handle extensions case-insensitively.

            # Rename supported image files to .jpg.
            if ext in supported_extensions:
                new_name = f"{name}.jpg"
                new_path = os.path.join(folder_path, new_name)

                try:
                    # Rename the file.
                    os.rename(file_path, new_path)
                    print(f"Renamed: {filename} -> {new_name}")
                except Exception as e:
                    print(f"Error renaming {filename}: {e}")
            else:
                print(f"Skipped (unsupported): {filename}")

if __name__ == '__main__':
    args = parse_args()
    # Convert all images to .jpg before preprocessing.
    # Image size limits are handled below.
    min_size = 512
    max_size = 2048

    for phase in ['train', 'val', 'test']:
        # Get image file paths.
        dir = os.path.join(args.origin_dir, phase)
        rename_images_to_jpg(dir)
        files = os.listdir(dir)
        print(files)
        img_paths = []
        for filename in files:
            portion = os.path.splitext(filename)
            if portion[1] == '.jpg':
                img_paths.append(os.path.join(dir, filename))
        for im_path in img_paths:
            print(im_path)
            # Resize the image first.
            im, points = generate_data(im_path)
            im.save(im_path)
            if phase == 'train':
                gd_save_path = im_path.replace('jpg', 'npy')
                dis = find_dis(points)
                points = np.concatenate((points, dis), axis=1)
                np.save(gd_save_path, points)
            else:
                gd_save_path = im_path.replace('jpg', 'npy')
                np.save(gd_save_path, points)
            # print("points:" + points)
