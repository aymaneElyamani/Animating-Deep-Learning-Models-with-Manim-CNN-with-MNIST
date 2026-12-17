"# Animating-Deep-Learning-Models-with-Manim-CNN-with-MNIST" 
# Animating Deep Learning: RNN, LSTM, and CNN with MNIST

A complete PyTorch project that:

- trains a CNN only on the official MNIST training set;
- reads variable-length multi-digit numbers;
- compares baseline, augmentation, and improved-segmentation experiments;
- provides RNN, LSTM, and CNN Manim scenes;
- offers a Streamlit demonstration interface.

## Setup

Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
py -3 -m pip install -r requirements.txt
```

MNIST downloads automatically into `data/`.

## Train

```powershell
py -3 -m src.train --experiment all --epochs 5
```

## Evaluate

```powershell
py -3 -m src.evaluate --count 500
```

Outputs are written to `outputs/experiment_results.csv`,
`outputs/experiment_comparison.png`, and `outputs/failures.csv`.

## Streamlit interface

```powershell
py -3 -m streamlit run app.py
```

Upload an image containing MNIST-style digits. The app automatically rejects
white-background or black-background ambiguity by normalizing the image to
white digits on black.

## Manim animations

```powershell
py -3 -m manim -pql manim_scenes.py RNNAnimation
py -3 -m manim -pql manim_scenes.py LSTMAnimation
py -3 -m manim -pql manim_scenes.py CNNPipelineAnimation
```

## Experiments

| Level | Training | Segmentation |
|---|---|---|
| Baseline | Standard MNIST | Vertical projection |
| Augmentation | Random affine augmentation | Vertical projection |
| Improved segmentation | Baseline checkpoint | Contour/merge segmentation |

Each number is exact-match correct only if every digit and digit order match.
The MNIST test accuracy is reported separately from multi-digit accuracy.

## Failure analysis

Typical failures come from touching or overlapping digits, weak strokes,
segmentation splits inside a digit, extra noise components, and unusually
large spacing. The generated `outputs/failures.csv` file identifies concrete
cases for the report.

## Project structure

- `src/model.py`: CNN architecture
- `src/data.py`: official MNIST loaders and synthetic multi-digit generation
- `src/segment.py`: baseline and improved segmentation
- `src/train.py`: experiment training
- `src/evaluate.py`: metrics, tables, graphs, failures
- `src/recognize.py`: end-to-end recognition
- `app.py`: Streamlit interface
- `manim_scenes.py`: RNN, LSTM, and CNN scenes
