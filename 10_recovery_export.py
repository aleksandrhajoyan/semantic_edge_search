import torch
import numpy as np
from transformers import CLIPModel, CLIPTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType
from src import init_env
init_env.setup_strict_cache_paths()

def unified_export_and_quantize():
    model_id = "openai/clip-vit-base-patch32"
    
    print("\n[1] Подготовка: Выгружаем проекционные матрицы в NumPy...")
    model = CLIPModel.from_pretrained(model_id)
    
    # Извлекаем веса проекций, транспонируем для удобного умножения и сохраняем
    text_proj = model.text_projection.weight.detach().numpy().T
    vis_proj = model.visual_projection.weight.detach().numpy().T
    np.save("data/text_proj.npy", text_proj)
    np.save("data/vis_proj.npy", vis_proj)
    print(" ✅ Матрицы сохранены (data/text_proj.npy, data/vis_proj.npy)")
    
    print("\n[2] Экспорт чистых базовых моделей в ONNX...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    text_input = tokenizer(["test"], return_tensors="pt")
    dummy_image = torch.randn(1, 3, 224, 224)
    
    # Экспорт текста
    torch.onnx.export(
        model.text_model,
        (text_input["input_ids"], text_input["attention_mask"]),
        "data/clip_text_base.onnx",
        input_names=["input_ids", "attention_mask"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
        opset_version=14
    )
    # Экспорт визуала
    torch.onnx.export(
        model.vision_model,
        (dummy_image,),
        "data/clip_vision_base.onnx",
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}},
        opset_version=14
    )
    print(" ✅ Чистые графы экспортированы.")
    
    print("\n[3] Квантование (теперь ONNX Runtime не к чему придраться)...")
    quantize_dynamic("data/clip_text_base.onnx", "data/clip_text_int8.onnx", weight_type=QuantType.QUInt8)
    quantize_dynamic("data/clip_vision_base.onnx", "data/clip_vision_int8.onnx", weight_type=QuantType.QUInt8)
    print(" ✅ Квантование завершено! Система восстановлена.")

if __name__ == "__main__":
    unified_export_and_quantize()