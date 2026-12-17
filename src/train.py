import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import EPOCHS, LEARNING_RATE, MODEL_DIR, SEED
from .data import mnist_loaders, mnist_loaders_augmented
from .model import MNISTCNN


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        correct += (model(inputs).argmax(1) == targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / total


def train_experiment(name: str, augmented: bool, epochs: int = EPOCHS) -> dict:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if augmented:
        _, _, train_loader, test_loader = mnist_loaders_augmented()
    else:
        _, _, train_loader, test_loader = mnist_loaders()

    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        correct = total = 0
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.size(0)
        test_accuracy = evaluate(model, test_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": running_loss / total,
            "train_accuracy": 100.0 * correct / total,
            "test_accuracy": test_accuracy,
        })
        print(f"{name} | epoch {epoch}/{epochs} | test={test_accuracy:.2f}%")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}_cnn.pt"
    torch.save({
        "model_state": model.state_dict(),
        "history": history,
        "epoch": epochs,
    }, path)
    return {"name": name, "model": model, "path": str(path), "history": history,
            "device": str(device), "test_accuracy": history[-1]["test_accuracy"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--experiment", choices=["baseline", "augmented", "all"], default="all")
    args = parser.parse_args()

    if args.experiment in ("baseline", "all"):
        train_experiment("baseline", False, args.epochs)
    if args.experiment in ("augmented", "all"):
        train_experiment("augmented", True, args.epochs)


if __name__ == "__main__":
    main()
