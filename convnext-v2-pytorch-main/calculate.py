import os
from PIL import Image
import torch
from torchvision import transforms
import numpy as np


def calculate_mean_std(data_path):
    image_paths = []
    for class_dir in os.listdir(data_path):
        class_path = os.path.join(data_path, class_dir)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                if img_name.endswith(('.jpg', '.bmp')):
                    image_paths.append(img_path)

    if not image_paths:
        raise ValueError("未找到图像文件！")

    # 强制统一尺寸（例如512x512）
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    sum_pixels = np.zeros(3)
    sum_squares = np.zeros(3)
    n_pixels = 0

    for img_path in image_paths:
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img)  # 自动归一化到[0,1]
        img_np = img_tensor.numpy()

        # 累积总和与平方和
        sum_pixels += np.sum(img_np, axis=(1, 2))
        sum_squares += np.sum(img_np ** 2, axis=(1, 2))
        n_pixels += img_np.shape[1] * img_np.shape[2]

    mean = sum_pixels / n_pixels
    std = np.sqrt((sum_squares / n_pixels) - (mean ** 2))

    print(f"Mean: {mean}")
    print(f"Std: {std}")
    return mean, std

import os
data_path = r"C:\Users\YAOYXI\Downloads\OneDrive_3_5-22-2025\cal"
print("路径是否存在：", os.path.exists(data_path))  # 应输出True
data_path = r"C:\Users\YAOYXI\Downloads\OneDrive_3_5-22-2025\cal"
mean, std = calculate_mean_std(data_path)