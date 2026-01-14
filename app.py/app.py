import streamlit as st
import sys
import os
import numpy as np
from tensorflow.keras.models import load_model

# ---- Fix Python path ----
SRC_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC_PATH)

from utils import (
    load_and_preprocess,
    make_gradcam_heatmap,
    save_and_overlay_gradcam
)


st.set_page_config(page_title="Brain Tumor Detection", layout="centered")
st.title("🧠 Brain Tumor Detection with Explainable AI")

MODEL_PATH = os.path.join("..", "brain_tumor_model.h5")
model = load_model(MODEL_PATH)

classes = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    os.makedirs("temp", exist_ok=True)
    img_path = os.path.join("temp", uploaded_file.name)

    with open(img_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    img_array, raw_img = load_and_preprocess(img_path)
    preds = model.predict(img_array)
    confidence = np.max(preds)
    label = classes[np.argmax(preds)]

    st.image(raw_img, caption="Uploaded MRI", use_column_width=True)
    st.subheader(f"Prediction: **{label}** ({confidence*100:.2f}%)")

    if confidence < 0.6:
        st.warning("⚠️ Low confidence – clinical validation required")

    # ----- GRAD-CAM -----
    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer_name="conv5_block3_out"  # ResNet50
    )

    os.makedirs("gradcam_results", exist_ok=True)
    gradcam_path = os.path.join("gradcam_results", uploaded_file.name)

    save_and_overlay_gradcam(img_path, heatmap, gradcam_path)
    st.image(gradcam_path, caption="Grad-CAM Explanation", use_column_width=True)
