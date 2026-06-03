import torch
from transformers import CLIPModel, CLIPProcessor
import init_env
init_env.setup_strict_cache_paths()

def export_full_clip_onnx():
    model_id = "openai/clip-vit-base-patch32"
    
    print("[1] Загружаем полную модель CLIP...")
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    model.eval()

    # Готовим фейковые входы
    text_inputs = processor(text=["a photo of a banana"], return_tensors="pt")
    image_inputs = processor(images=torch.randn(1, 3, 224, 224), return_tensors="pt")
    
    # Объединяем словари входов
    dummy_inputs = {
        "input_ids": text_inputs["input_ids"],
        "attention_mask": text_inputs["attention_mask"],
        "pixel_values": image_inputs["pixel_values"]
    }

    onnx_path = "data/clip_full_model.onnx"
    print(f"[2] Экспортируем полный CLIP в монолит {onnx_path}...")

    with torch.no_grad():
        torch.onnx.export(
            model,
            args=(dummy_inputs,),
            f=onnx_path,
            input_names=["input_ids", "attention_mask", "pixel_values"],
            output_names=["logits_per_image", "logits_per_text"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "pixel_values": {0: "batch_size"}
            },
            opset_version=14
        )
    print("✅ Полная модель CLIP успешно экспортирована!")

if __name__ == "__main__":
    export_full_clip_onnx()