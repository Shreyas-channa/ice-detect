


## 2️⃣ `streamlit_app.py` – simple UI


import os
from typing import Tuple, Dict

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from models import build_model


# -------------------------
# Config
# -------------------------
MODEL_CONFIG: Dict[str, Tuple[str, str]] = {
    "CNN (recommended)": ("cnn", "checkpoints/cnn_best.pt"),
    "VGG16": ("vgg16", "checkpoints/vgg16_best.pt"),
    "ResNet50": ("resnet50", "checkpoints/resnet50_best.pt"),
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_model(model_key: str):
    """
    Load a model + checkpoint once and cache it for reuse.
    """
    model_name, ckpt_path = MODEL_CONFIG[model_key]

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. "
            f"Train the {model_name.upper()} model or adjust the path."
        )

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    cfg_dict = ckpt.get("config", {})

    # Build appropriate architecture
    model = build_model(cfg_dict.get("model_name", model_name))
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE)
    model.eval()

    img_size = int(cfg_dict.get("img_size", 75))

    # Same normalization as training / predict.py
    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return model, transform, img_size


def run_inference(model, transform, image: Image.Image):
    """
    Run inference on a PIL image and return (prob, label_string).
    """
    x = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits).item()

    label = "iceberg" if prob >= 0.5 else "ship"
    return prob, label


def main():
    st.set_page_config(
        page_title="SAR Iceberg Detector",
        page_icon="🧊",
        layout="centered",
    )

    st.title("🧊 SAR Iceberg Detector")
    st.write(
        "Upload a **75×75 SAR patch** (or similar), and the model will predict "
        "whether it looks more like a **ship** or an **iceberg**."
    )

    # Sidebar settings
    st.sidebar.header("Model")
    model_key = st.sidebar.selectbox(
        "Choose a model",
        list(MODEL_CONFIG.keys()),
        index=0,
    )

    st.sidebar.write(f"Device: `{DEVICE}`")

    # Load model lazily
    try:
        model, transform, img_size = load_model(model_key)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload an image (PNG/JPG). For best results, use 75×75 SAR-like tiles.",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Input image")
        st.image(image, caption=f"Uploaded image ({image.size[0]}×{image.size[1]})", use_column_width=False)

        if st.button("Run prediction"):
            with st.spinner("Running model..."):
                prob, label = run_inference(model, transform, image)

            st.success("Done!")
            st.markdown(
                f"### Prediction: **{label.upper()}**\n"
                f"- Probability of *iceberg*: **{prob:.3f}**\n"
                f"- Probability of *ship*: **{1 - prob:.3f}**"
            )

            st.caption(
                "Note: Threshold is fixed at 0.5. "
                "If you want a more conservative or aggressive detector, "
                "you can adjust the threshold in code."
            )
    else:
        st.info("👆 Upload a PNG/JPG tile to get started.")


if __name__ == "__main__":
    main()
