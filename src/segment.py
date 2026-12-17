from typing import List

import cv2
import numpy as np
import torch


def normalize_for_cnn(crop: np.ndarray) -> torch.Tensor:
    crop = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)
    crop = crop.astype(np.float32) / 255.0
    crop = (crop - 0.1307) / 0.3081
    return torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).float()


def baseline_segment(image: np.ndarray) -> List[np.ndarray]:
    _, binary = cv2.threshold(image, 30, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return []
    binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    projection = np.sum(binary > 0, axis=0)
    regions = []
    start = None
    for x, value in enumerate(projection):
        if value > 0 and start is None:
            start = x
        elif value == 0 and start is not None:
            regions.append((start, x))
            start = None
    if start is not None:
        regions.append((start, len(projection)))

    crops = [binary[:, x1:x2] for x1, x2 in regions if x2 - x1 >= 2]
    return [pad_crop(crop) for crop in crops]


def improved_segment(image: np.ndarray) -> List[np.ndarray]:
    _, binary = cv2.threshold(image, 20, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return []
    binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= 2 and h >= 4:
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda box: box[0])

    merged = []
    for box in boxes:
        x, y, w, h = box
        if merged and x - (merged[-1][0] + merged[-1][2]) <= 4:
            x0 = merged[-1][0]
            y0 = min(merged[-1][1], y)
            x1 = max(merged[-1][0] + merged[-1][2], x + w)
            y1 = max(merged[-1][1] + merged[-1][3], y + h)
            merged[-1] = (x0, y0, x1 - x0, y1 - y0)
        else:
            merged.append(box)

    crops = [binary[y:y + h, x:x + w] for x, y, w, h in merged]
    return [pad_crop(crop) for crop in crops]


def pad_crop(crop: np.ndarray, canvas_size: int = 28) -> np.ndarray:
    h, w = crop.shape
    scale = min(20 / max(h, w), 1.0)
    resized = cv2.resize(
        crop,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    h, w = resized.shape
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    y0, x0 = (canvas_size - h) // 2, (canvas_size - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = resized
    return canvas
