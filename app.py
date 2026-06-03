import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort
from transformers import CLIPTokenizer, CLIPProcessor
import glob
import os
from src import init_env

# Инициализация модели
@st.cache_resource
def load_models():
    init_env.setup_strict_cache_paths()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    text_sess = ort.InferenceSession("data/clip_text_int8.onnx")
    vis_sess = ort.InferenceSession("data/clip_vision_int8.onnx")
    text_proj = np.load("data/text_proj.npy")
    vis_proj = np.load("data/vis_proj.npy")
    return tokenizer, processor, text_sess, vis_sess, text_proj, vis_proj

# Инициализация состояния сессии (базы картинок)
if "custom_images" not in st.session_state:
    st.session_state.custom_images = []

def l2_normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

st.title("🍌 NanoBanana Edge Search Pro")
tokenizer, processor, text_sess, vis_sess, text_proj, vis_proj = load_models()

mode = st.radio("Выберите режим:", ("Поиск по тексту", "Загрузить свою картинку"))

if mode == "Поиск по тексту":
    query = st.text_input("Введите запрос:")
    if query:
        inputs = tokenizer([query], return_tensors="np", padding=True)
        out_text = text_sess.run(None, {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]})
        text_emb = l2_normalize(np.dot(out_text[1][0], text_proj))

        # Собираем все картинки (из папки + загруженные)
        all_paths = glob.glob("data/samples/*.*") + [img_data['path'] for img_data in st.session_state.custom_images]
        
        results = []
        for path in all_paths:
            img = Image.open(path).convert('RGB')
            img_in = processor(images=img, return_tensors="np")
            out_vis = vis_sess.run(None, {"pixel_values": img_in["pixel_values"].astype(np.float32)})
            img_emb = l2_normalize(np.dot(out_vis[1][0], vis_proj))
            score = float(np.dot(text_emb, img_emb))
            results.append((path, score))

        results.sort(key=lambda x: x[1], reverse=True)
        for path, score in results[:3]:
            st.image(path, caption=f"Сходство: {score:.4f}")

else:
    uploaded_file = st.file_uploader("Выберите картинку...", type=["jpg", "png"])
    if uploaded_file is not None:
        # Сохраняем во временный файл, чтобы потом его найти
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Добавляем в нашу базу
        st.session_state.custom_images.append({"path": temp_path})
        st.success("Картинка добавлена в индекс поиска!")