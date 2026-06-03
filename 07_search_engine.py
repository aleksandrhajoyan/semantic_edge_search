import os
import glob
import time
import numpy as np
from PIL import Image
import onnxruntime as ort
from transformers import CLIPTokenizer, CLIPProcessor

import init_env
init_env.setup_strict_cache_paths()

def l2_normalize(vector):
    """Нормализация вектора для косинусного сходства"""
    return vector / (np.linalg.norm(vector, axis=-1, keepdims=True) + 1e-12)

def run_semantic_search():
    model_id = "openai/clip-vit-base-patch32"
    
    print("[1] Инициализация процессоров и загрузка матриц проекций...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    
    # Загружаем наши выгруженные матрицы проекций (768 -> 512)
    text_proj = np.load("data/text_proj.npy")
    vis_proj = np.load("data/vis_proj.npy")
    
    # Настройки ONNX (выжимаем максимум из Core i3)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    print("[2] Загрузка квантованных INT8 ONNX моделей в память...")
    start_load = time.time()
    text_session = ort.InferenceSession("data/clip_text_int8.onnx", sess_options, providers=['CPUExecutionProvider'])
    vision_session = ort.InferenceSession("data/clip_vision_int8.onnx", sess_options, providers=['CPUExecutionProvider'])
    print(f" ✅ Модели загружены за {time.time() - start_load:.2f} сек.")

    # Шаг 1: Индексация картинок
    print("\n[3] Индексация изображений из папки data/...")
    image_paths = glob.glob("data/*.jpg")
    image_features_list = []
    
    for path in image_paths:
        img = Image.open(path)
        inputs = processor(images=img, return_tensors="np")
        pixel_values = inputs["pixel_values"].astype(np.float32)
        
        # Инференс: получаем выходы трансформера
        outputs = vision_session.run(None, {"pixel_values": pixel_values})
        # outputs[1] — это pooled_output (уже взятый CLS-токен, размер 768)
        pooled_vis = outputs[1][0] 
        
        # МАГИЯ: Проецируем 768 -> 512 через матрицу и нормализуем
        img_emb = l2_normalize(np.dot(pooled_vis, vis_proj))
        image_features_list.append((path, img_emb))
        print(f"  Processed: {path}")

    # Шаг 2: Запрос
    query_text = "a fast racing vehicle on the track"
    print(f"\n[4] Поисковый запрос: '{query_text}'")
    
    text_inputs = tokenizer([query_text], return_tensors="np", padding=True, truncation=True)
    input_ids = text_inputs["input_ids"].astype(np.int64)
    attention_mask = text_inputs["attention_mask"].astype(np.int64)
    
    start_inf = time.time()
    outputs = text_session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})
    # outputs[1] — это pooled_output (правильный EOT-токен текста, размер 768)
    pooled_text = outputs[1][0]
    
    # МАГИЯ: Проецируем 768 -> 512 и нормализуем
    text_emb = l2_normalize(np.dot(pooled_text, text_proj))
    print(f" ✅ Текстовый эмбеддинг получен за {(time.time() - start_inf)*1000:.2f} мс.")

    # Шаг 3: Поиск совпадений
    print("\n[5] Результаты семантического поиска:")
    results = []
    for path, img_emb in image_features_list:
        score = float(np.dot(text_emb, img_emb))
        results.append((path, score))
        
    results.sort(key=lambda x: x[1], reverse=True)
    for path, score in results:
        # Рисуем красивый бар для наглядности
        bar = "█" * int((score + 1) / 2 * 20) 
        print(f" {bar} Сходство: {score:.4f} -> {path}")

if __name__ == "__main__":
    run_semantic_search()