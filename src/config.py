from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

SEED = 42
IMAGE_SIZE = 28
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 1e-3


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    augmentation: bool = False
