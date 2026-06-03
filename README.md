# 🍌 NanoBanana Edge Search Pro

**High-performance, edge-optimized multi-modal semantic search engine**
*Search images with words. No cloud. No API keys. Just results.*

---

## What Is This?

**NanoBanana Edge Search Pro** brings semantic image search entirely to your local machine. Powered by OpenAI CLIP and quantized with ONNX Runtime INT8, it understands the **meaning** of your query — not just keywords — and retrieves the most visually and semantically relevant results from your image collection.

No cloud subscriptions. No API rate limits. No data leaving your device.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🖥️ **Edge-First Architecture** | Fully local inference using quantized INT8 ONNX models, optimized for CPU performance |
| 🔍 **Semantic Retrieval** | Vector embeddings for natural language and visual queries |
| ⚡ **Dynamic Indexing** | Real-time integration of user-uploaded content during the session |
| 🎨 **Professional UI** | Intuitive Streamlit dashboard for seamless image exploration |
| 🚀 **Optimized Pipeline** | NumPy-based projection and normalization for sub-millisecond retrieval |

---

## 🛠️ Technical Stack

```
┌─────────────────────────────────────────────┐
│         NanoBanana Edge Search Pro          │
├─────────────────────────────────────────────┤
│  Core Engine    │  OpenAI CLIP (ViT-B/32)   │
│  Optimization   │  ONNX Runtime + INT8       │
│  Web Framework  │  Streamlit                 │
│  Data Layer     │  Pillow · NumPy            │
│  Deployment     │  Local · Zero Dependencies │
└─────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

**1. Clone the repository**

```bash
git clone https://github.com/yourusername/semantic_edge_search.git
cd semantic_edge_search
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch the app**

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` — you're ready to search.

---

## 🧠 How It Works

NanoBanana maps both **images** and **text** into a shared **512-dimensional vector space** using CLIP. When you type a query, it's encoded into the same space as your indexed images. Retrieval is then a matter of computing **cosine similarity** — the closest vectors win.

```
Your Query (text/image)
        │
        ▼
   CLIP Encoder  ──── INT8 ONNX ────▶  512-dim vector
        │
        ▼
  Cosine Similarity against indexed vectors
        │
        ▼
   Top-K Results returned in milliseconds
```

**INT8 quantization** reduces model weight precision from 32-bit floats to 8-bit integers, shrinking memory footprint and accelerating inference — with negligible accuracy loss. This allows CLIP-level semantic understanding to run efficiently on standard consumer hardware.

---

## 📁 Project Structure

```
semantic_edge_search/
├── app.py                  # Streamlit entry point
├── engine/
│   ├── clip_onnx.py        # ONNX Runtime inference wrapper
│   ├── indexer.py          # Dynamic index management
│   └── retrieval.py        # Cosine similarity search
├── models/
│   └── clip_int8.onnx      # Quantized CLIP model
├── requirements.txt
└── README.md
```

---

## 📋 Requirements

- Python 3.9+
- CPU with AVX2 support (recommended)
- ~500 MB disk space for the quantized model

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

*Made with 🍌 NanoBanana and local compute*
