

import time
import os
# Принудительно импортируем настройки кэша ДО загрузки остальных библиотек
import init_env
init_env.setup_strict_cache_paths()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

def get_ram_usage():
    # Простейший замер для Windows через psutil, если его нет — выведем заглушку
    try:
        import psutil
        return f"{psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024:.2f} MB"
    except ImportError:
        return "Install psutil for exact RAM metrics"

def test_cpu_inference():
    model_id = "openai/clip-vit-base-patch32"
    
    print(f"\n[1] Загрузка модели {model_id} на CPU...")
    start_time = time.time()
    
    # Загружаем процессор и модель строго на CPU
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    
    print(f"✅ Модель загружена за {time.time() - start_time:.2f} сек.")
    print(f"📊 Потребление RAM процессом: {get_ram_usage()}")

    # Создаем фейковую картинку в памяти для быстрого теста, чтобы не искать файлы
    print("\n[2] Прогон тестового инференса...")
    dummy_image = Image.new("RGB", (256, 256), color="yellow")
    text_queries = ["a fruit", "a car"]

    inputs = processor(text=text_queries, images=dummy_image, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=-1)

    print("✅ Инференс успешно выполнен!")
    for q, p in zip(text_queries, probs[0]):
        print(f" - Сходство с '{q}': {p.item():.4f}")
        
    print(f"📊 Потребление RAM после инференса: {get_ram_usage()}")

if __name__ == "__main__":
    test_cpu_inference()