import streamlit as st
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# -----------------------------
# CONFIG (MATCH COLAB EXACTLY)
# -----------------------------
IMG_SIZE = 256
THRESHOLD = 0.5

st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="centered"
)

# -----------------------------
# LOAD MODEL (CACHED & SAFE)
# -----------------------------
@st.cache_resource
def load_heart_model():
    model_path = os.path.join(os.path.dirname(__file__), "pretrained.keras")
    return load_model(model_path)

model = load_heart_model()

# -----------------------------
# PREPROCESS (IDENTICAL TO COLAB)
# -----------------------------
def preprocess_image(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_heart_disease(img):
    x = preprocess_image(img)
    prob = model.predict(x, verbose=0)[0][0]

    if prob >= THRESHOLD:
        label = "There is Heart Disease"
        confidence = prob
    else:
        label = "No Heart Disease"
        confidence = 1 - prob

    return label, confidence, prob

# -----------------------------
# UI
# -----------------------------
st.title("❤️ Heart Disease Prediction System")
st.write("Upload retinal fundus images to predict cardiovascular risk")

uploaded_files = st.file_uploader(
    "Upload image(s)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# -----------------------------
# PREDICTION LOOP
# -----------------------------
if uploaded_files:
    st.subheader("🔍 Prediction Results")

    for file in uploaded_files:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        label, confidence, raw_prob = predict_heart_disease(img)

        col1, col2 = st.columns([1, 2])

        with col1:
            st.image(img, caption=file.name, use_column_width=True)

        with col2:
            if label == "There is Heart Disease":
                st.error(f"🟥 **{label}**")
            else:
                st.success(f"🟩 **{label}**")

            st.metric("Confidence", f"{confidence:.2%}")
            st.caption(f"Raw model probability: {raw_prob:.4f}")

        st.divider()

# -----------------------------
# INFO
# -----------------------------
st.info(
    "✔ Same preprocessing as Colab\n"
    "✔ Correct pretrained.keras model loaded\n"
    "✔ Multiple image upload supported"
)
