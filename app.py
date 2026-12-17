from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from src.config import MODEL_DIR
from src.model import MNISTCNN
from src.recognize import recognize_number


st.set_page_config(page_title="MNIST Multi-Digit Reader", layout="wide")
st.title("MNIST Multi-Digit Recognition")
st.caption("CNN trained only on the official MNIST training set")


@st.cache_resource
def load_model(experiment: str):
    model_name = "baseline" if experiment == "improved_segmentation" else experiment
    model = MNISTCNN()
    checkpoint = torch.load(
        MODEL_DIR / f"{model_name}_cnn.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def draw_boxes(image: np.ndarray, crops):
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # The recognition module owns segmentation; this overlay is a visual aid.
    return canvas


with st.sidebar:
    st.header("Experiment")
    experiment = st.selectbox(
        "Model and segmentation",
        ["baseline", "augmented", "improved_segmentation"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    segmenter = "improved" if experiment == "improved_segmentation" else "baseline"
    uploaded = st.file_uploader("Upload a multi-digit image", type=["png", "jpg", "jpeg"])

model_path = MODEL_DIR / (
    "baseline_cnn.pt" if experiment == "improved_segmentation" else f"{experiment}_cnn.pt"
)

if not model_path.exists():
    st.warning("Train the selected model first: `py -3 src/train.py --experiment all`")
else:
    model = load_model(experiment)
    if uploaded is not None:
        data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if image is None:
            st.error("Could not read the uploaded image.")
        else:
            if image.mean() > 127:
                image = 255 - image
            image = cv2.resize(image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            predicted, confidences, crops = recognize_number(
                model, image, torch.device("cpu"), segmenter
            )
            left, right = st.columns([1.2, 1])
            with left:
                st.subheader("Input")
                st.image(
                    image,
                    width="stretch",
                    clamp=True,
                    alt="Uploaded grayscale image after background normalization",
                )
            with right:
                st.subheader("Prediction")
                st.metric("Recognized number", predicted or "(no digits)")
                if confidences:
                    st.bar_chart(
                        {
                            f"Digit {i + 1}": confidence
                            for i, confidence in enumerate(confidences)
                        }
                    )
                if crops:
                    st.write("Localized digits")
                    st.image(
                        crops,
                        width=90,
                        alt=[f"Localized digit candidate {i + 1}" for i in range(len(crops))],
                    )
    else:
        st.info("Upload an image containing one or more handwritten digits.")

    results_path = Path("outputs/experiment_results.csv")
    if results_path.exists():
        import pandas as pd
        st.subheader("Experiment comparison")
        st.dataframe(pd.read_csv(results_path), width="stretch")
