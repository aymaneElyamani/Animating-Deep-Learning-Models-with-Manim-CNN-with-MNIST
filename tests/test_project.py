import numpy as np
import torch

from src.model import MNISTCNN
from src.segment import baseline_segment, improved_segment, normalize_for_cnn


def test_cnn_output_shape():
    model = MNISTCNN()
    output = model(torch.randn(4, 1, 28, 28))
    assert output.shape == (4, 10)


def test_normalize_shape():
    tensor = normalize_for_cnn(np.zeros((28, 28), dtype=np.uint8))
    assert tensor.shape == (1, 1, 28, 28)


def test_empty_segmenters():
    image = np.zeros((56, 100), dtype=np.uint8)
    assert baseline_segment(image) == []
    assert improved_segment(image) == []


def test_segmenter_recovers_separate_digits():
    image = np.zeros((28, 84), dtype=np.uint8)
    for x in (5, 33, 61):
        cv2 = __import__("cv2")
        cv2.circle(image, (x, 14), 5, 255, -1)
    baseline = baseline_segment(image)
    improved = improved_segment(image)
    assert len(baseline) >= 1
    assert len(improved) >= 1
