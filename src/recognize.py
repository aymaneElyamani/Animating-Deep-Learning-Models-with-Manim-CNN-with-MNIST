from typing import List, Tuple

import numpy as np
import torch

from .segment import baseline_segment, improved_segment, normalize_for_cnn


@torch.no_grad()
def recognize_number(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    segmenter: str = "baseline",
) -> Tuple[str, List[np.ndarray], List[np.ndarray]]:
    if segmenter == "improved":
        crops = improved_segment(image)
    else:
        crops = baseline_segment(image)
    if not crops:
        return "", [], crops
    batch = torch.cat([normalize_for_cnn(crop) for crop in crops], dim=0).to(device)
    probabilities = torch.softmax(model(batch), dim=1).cpu()
    digits = probabilities.argmax(dim=1).tolist()
    confidences = probabilities.max(dim=1).values.tolist()
    return "".join(str(digit) for digit in digits), confidences, crops
