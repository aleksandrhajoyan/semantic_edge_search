import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer
import init_env
init_env.setup_strict_cache_paths()

def export_text_to_onnx():
    model_id = "openai/clip-vit-base-patch32"
    print("[1] Загружаем текстовую модель с проекцией...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    # Используем специальный класс, который сам проецирует в 512!
    model = CLIPTextModelWithProjection.from_pretrained(model_id)
    model.eval()

    text_input = tokenizer(["a photo of a banana"], return_tensors="pt")

    onnx_path = "data/clip_text_model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            (text_input["input_ids"], text_input["attention_mask"]),
            onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["text_embeds"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "text_embeds": {0: "batch_size"}
            },
            opset_version=14
        )
    print("✅ Текстовый энкодер с проекцией успешно экспортирован!")

if __name__ == "__main__":
    export_text_to_onnx()