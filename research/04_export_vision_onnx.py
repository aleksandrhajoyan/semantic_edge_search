import torch
from transformers import CLIPVisionModelWithProjection
import init_env
init_env.setup_strict_cache_paths()

def export_vision_to_onnx():
    model_id = "openai/clip-vit-base-patch32"
    print("[1] Загружаем визуальную модель с проекцией...")
    # Тот же трюк для картинок — встроенная проекция в 512
    model = CLIPVisionModelWithProjection.from_pretrained(model_id)
    model.eval()

    dummy_image = torch.randn(1, 3, 224, 224)
    onnx_path = "data/clip_vision_model.onnx"

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_image,),
            onnx_path,
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "image_embeds": {0: "batch_size"}
            },
            opset_version=14
        )
    print("✅ Визуальный энкодер с проекцией успешно экспортирован!")

if __name__ == "__main__":
    export_vision_to_onnx()