
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
from PIL import Image
from datetime import datetime
from io import BytesIO

# 網頁設定
st.set_page_config(
    page_title="AI 火焰辨識系統",
    page_icon="🔥",
    layout="centered"
)

st.title("🔥 AI 火焰辨識系統")
st.write("使用 MobileNetV2 進行四種類別辨識")

# 載入模型
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "fire_mobilenet_clean_model.h5",
        compile=False
    )

model = load_model()

# 載入類別名稱
with open("class_names.json", "r", encoding="utf-8") as f:
    class_names = json.load(f)

# 初始化辨識紀錄
if "records" not in st.session_state:
    st.session_state.records = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# 上傳圖片
uploaded_file = st.file_uploader(
    "請上傳圖片",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="上傳的圖片",
        use_container_width=True
    )

    if st.button("開始辨識"):

        # 圖片前處理
        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array
        )

        img_array = np.expand_dims(img_array, axis=0)

        # 模型預測
        predictions = model.predict(
            img_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]

        # 記錄辨識結果
        result = {
            "圖片檔名": uploaded_file.name,
            "預測類別": predicted_class,
            "Artificial Fire (%)": round(float(predictions[0] * 100), 2),
            "Fire (%)": round(float(predictions[1] * 100), 2),
            "Safe Fire (%)": round(float(predictions[2] * 100), 2),
            "Smoke (%)": round(float(predictions[3] * 100), 2),
            "辨識時間": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        st.session_state.records.append(result)
        st.session_state.last_result = result

# 顯示最近一次辨識結果
if st.session_state.last_result is not None:

    result = st.session_state.last_result

    st.subheader("辨識結果")

    st.success(f"預測類別：{result['預測類別']}")

    st.subheader("各類別預測分數")

    for name in class_names:
        score = result[f"{name} (%)"]
        st.write(f"{name}：{score:.2f}%")
        st.progress(score / 100)

# 顯示測試紀錄
st.divider()

st.subheader("📊 自動測試紀錄")

st.write(f"目前累積辨識次數：{len(st.session_state.records)} 次")

if st.session_state.records:

    df = pd.DataFrame(st.session_state.records)

    st.dataframe(
        df,
        use_container_width=True
    )

    # 匯出 Excel
    excel_buffer = BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:
        df.to_excel(
            writer,
            index=False,
            sheet_name="辨識紀錄"
        )

    excel_buffer.seek(0)

    st.download_button(
        label="📥 下載 Excel 測試紀錄",
        data=excel_buffer.getvalue(),
        file_name="AI火焰辨識測試紀錄.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

else:
    st.info("目前尚無辨識紀錄，請先上傳圖片並開始辨識。")

# 清除紀錄
if st.session_state.records:

    if st.button("清除所有測試紀錄"):
        st.session_state.records = []
        st.session_state.last_result = None
        st.rerun()
