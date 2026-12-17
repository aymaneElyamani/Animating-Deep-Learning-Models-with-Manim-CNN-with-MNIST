import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import MODEL_DIR, OUTPUT_DIR
from .data import mnist_loaders, mnist_loaders_augmented, make_synthetic_dataset
from .model import MNISTCNN
from .recognize import recognize_number


@torch.no_grad()
def digit_accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        correct += (model(inputs).argmax(1) == targets).sum().item()
        total += targets.size(0)
    return correct / total


def load_model(name: str, device):
    model = MNISTCNN().to(device)
    checkpoint = torch.load(MODEL_DIR / f"{name}_cnn.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate_experiment(name: str, segmentation: str, count: int = 500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "baseline" if name == "improved_segmentation" else name
    model, checkpoint = load_model(model_name, device)
    _, test, _, test_loader = mnist_loaders()
    digit_acc = digit_accuracy(model, test_loader, device)

    train_dataset = mnist_loaders()[0]
    synthetic = make_synthetic_dataset(train_dataset, count=count, noise=(name == "augmented"))
    digit_correct = digit_total = 0
    exact_correct = 0
    failures = []
    for image, truth in synthetic:
        predicted, confidences, crops = recognize_number(model, image, device, segmentation)
        exact_correct += int(predicted == truth)
        for i, (expected, actual) in enumerate(zip(truth, predicted)):
            digit_total += 1
            digit_correct += int(expected == actual)
        if predicted != truth and len(failures) < 5:
            failures.append({
                "truth": truth,
                "predicted": predicted,
                "image": image,
                "confidences": confidences,
            })

    return {
        "experiment": name,
        "official_mnist_digit_accuracy": digit_acc,
        "synthetic_digit_accuracy": digit_correct / digit_total if digit_total else 0.0,
        "exact_number_accuracy": exact_correct / len(synthetic),
        "failures": failures,
    }


def plot_results(results: list) -> None:
    frame = pd.DataFrame([
        {
            "Experiment": r["experiment"],
            "MNIST digit accuracy": r["official_mnist_digit_accuracy"],
            "Synthetic digit accuracy": r["synthetic_digit_accuracy"],
            "Exact-number accuracy": r["exact_number_accuracy"],
        }
        for r in results
    ])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / "experiment_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    frame.set_index("Experiment").plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment_comparison.png", dpi=180)

    failures = []
    for r in results:
        for failure in r["failures"][:3]:
            failures.append({
                "experiment": r["experiment"],
                "truth": failure["truth"],
                "predicted": failure["predicted"],
            })
    pd.DataFrame(failures).to_csv(OUTPUT_DIR / "failures.csv", index=False)
    print(frame.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    results = [
        evaluate_experiment("baseline", "baseline", args.count),
        evaluate_experiment("augmented", "baseline", args.count),
        evaluate_experiment("improved_segmentation", "improved", args.count),
    ]
    plot_results(results)


if __name__ == "__main__":
    main()
