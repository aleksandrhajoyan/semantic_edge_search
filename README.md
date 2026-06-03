# NanoBanana Edge Search — INT8 CPU-Optimized CLIP

Ультра-лёгкий движок семантического поиска по изображениям на базе CLIP, оптимизированный для работы без GPU.

---

## Как это работает

Берём тяжёлую мультимодальную модель `openai/clip-vit-base-patch32` (600 MB+) и агрессивно оптимизируем под CPU-инференс:

- **Раздельные энкодеры** — текстовый и визуальный экспортированы в ONNX независимо
- **Dynamic INT8 Quantization** — вес каждого энкодера уменьшен с ~240 MB до ~60–80 MB
- **NumPy Hybrid Engine** — тяжёлые слои трансформера выполняются через `onnxruntime`, финальное проецирование и косинусное сходство считает `numpy`
- **Обход ShapeInferenceError** — проекционные слои (`text_projection`, `visual_projection`) вынесены из ONNX-графа в `.npy`-матрицы

## Бенчмарк (Core i3, CPU only)

| Метрика | Значение |
|---|---|
| Суммарный размер моделей | ~146 MB (вместо 600+ MB) |
| Потребление RAM | < 200 MB |
| Генерация текстового эмбеддинга | ~10 мс |

## Стек

- **Python** 3.10+, NumPy, Pillow
- **Inference:** ONNX Runtime (CPUExecutionProvider)
- **Preprocessing:** HuggingFace Transformers (только токенайзер и препроцессор изображений)
- **Optimization:** Post-Training Dynamic Quantization (PTQ)

---

## Быстрый старт

### 1. Клонировать и установить зависимости

```bash
git clone https://github.com/yourusername/semantic_edge_search.git
cd semantic_edge_search
pip install -r requirements.txt
```

`requirements.txt` автоматически подтянет лёгкую CPU-версию PyTorch — CUDA не качается.

### 2. Сгенерировать тестовый датасет (опционально)

```bash
python 06_prepare_data.py
```

### 3. Экспортировать и квантовать модели

```bash
python 10_recovery_export.py
```

Скрипт скачает веса, выгрузит `.npy`-матрицы проекций, экспортирует ONNX-графы и пережмёт их в INT8 за один проход.

### 4. Запустить поиск

```bash
python 07_search_engine.py
```

---

## Структура проекта

```
semantic_edge_search/
├── data/
│   ├── clip_text_int8.onnx
│   ├── clip_vision_int8.onnx
│   ├── text_proj.npy
│   ├── vis_proj.npy
│   └── *.jpg                   # тестовые изображения
├── src/
│   └── init_env.py             # конфигурация локального кэша
├── 06_prepare_data.py          # генерация синтетического датасета
├── 07_search_engine.py         # поисковый движок (ONNX + NumPy)
├── 10_recovery_export.py       # экспорт + квантование за один проход
├── requirements.txt
└── README.md
```

---

## Требования

- Python 3.10+
- CPU — GPU и компилятор C++ не нужны
