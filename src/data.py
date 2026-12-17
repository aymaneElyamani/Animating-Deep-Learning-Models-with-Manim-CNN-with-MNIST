import random
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import torch
from torchvision import datasets, transforms

from .config import DATA_DIR, IMAGE_SIZE, SEED


def mnist_loaders(batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train = datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=transform)
    test = datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)
    return train, test, train_loader, test_loader


def augmented_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomAffine(
            degrees=12,
            translate=(0.12, 0.12),
            scale=(0.88, 1.12),
            fill=0,
        ),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


def mnist_loaders_augmented(batch_size: int = 128):
    train = datasets.MNIST(
        str(DATA_DIR), train=True, download=True, transform=augmented_transform()
    )
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test = datasets.MNIST(
        str(DATA_DIR), train=False, download=True, transform=test_transform
    )
    generator = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)
    return train, test, train_loader, test_loader


def _crop_digit(image: np.ndarray) -> np.ndarray:
    mask = image > 20
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    crop = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop = np.asarray(
        __resize_image(crop, target_size=20),
        dtype=np.uint8,
    )
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    h, w = crop.shape
    y0, x0 = (28 - h) // 2, (28 - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    return canvas


def __resize_image(image: np.ndarray, target_size: int = 20) -> np.ndarray:
    import cv2
    h, w = image.shape
    scale = target_size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def make_multidigit_image(
    train_dataset,
    length: Optional[int] = None,
    height: int = 56,
    noise: bool = False,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, str]:
    rng = random.Random(seed)
    if length is None:
        length = rng.randint(2, 5)
    indices = [rng.randrange(len(train_dataset)) for _ in range(length)]
    digits = []
    label = ""
    for index in indices:
        raw, digit = train_dataset[index]
        if torch.is_tensor(raw):
            image = raw.squeeze().numpy()
            image = np.uint8(np.clip((image * 0.3081 + 0.1307) * 255, 0, 255))
        else:
            image = np.asarray(raw)
        digits.append(_crop_digit(image))
        label += str(digit)

    canvas_width = length * 28 + (length - 1) * rng.randint(2, 8)
    canvas = np.zeros((height, canvas_width), dtype=np.uint8)
    x = 0
    for digit in digits:
        scale = rng.uniform(0.78, 1.05)
        import cv2
        resized = cv2.resize(
            digit,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
        h, w = resized.shape
        y = rng.randint(0, max(0, height - h))
        canvas[y:y + h, x:x + w] = np.maximum(canvas[y:y + h, x:x + w], resized)
        x += w + rng.randint(2, 8)
    canvas = canvas[:, :x]
    if noise:
        noise_mask = np.random.default_rng(seed).normal(0, 8, canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise_mask, 0, 255).astype(np.uint8)
    return canvas, label


def make_synthetic_dataset(
    train_dataset,
    count: int = 500,
    noise: bool = True,
) -> list:
    return [make_multidigit_image(train_dataset, noise=noise, seed=i) for i in range(count)]
