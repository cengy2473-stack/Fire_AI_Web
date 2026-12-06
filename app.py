
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="AI 火焰辨識系統",
    page_icon="🔥",
    layout="centered"
)

st.title("🔥 AI 火焰辨識系統")
st.write("使用 MobileNetV2 進行四種類別辨識")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "fire_mobilenet_clean_model.h5",
        compile=False
    )

model = load_model()

with open("class_names.json", "r", encoding="utf-8") as f:
    class_names = json.load(f)

uploaded_file = st.file_uploader(
    "請上傳圖片",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="上傳的圖片", use_container_width=True)

    if st.button("開始辨識"):
        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array
        )

        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)[0]

        st.subheader("辨識結果")

        predicted_index = int(np.argmax(predictions))
        st.success(f"預測類別：{class_names[predicted_index]}")

        st.subheader("各類別預測分數")

        for name, score in zip(class_names, predictions):
            st.write(f"{name}：{score * 100:.2f}%")
            st.progress(float(score))
