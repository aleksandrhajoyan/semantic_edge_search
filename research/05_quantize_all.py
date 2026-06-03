import os
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

def scrub_and_quantize(model_name):
    model_fp32 = f"data/{model_name}.onnx"
    model_int8 = f"data/{model_name}_int8.onnx"
    
    print(f"\n⚡ Чистим граф и квантуем {model_fp32}...")
    
    # 🍌 nanobanana pro fix: Загружаем граф и удаляем все зашитые формы тензоров
    model = onnx.load(model_fp32)
    
    # Проходимся по всем выходам и промежуточным слоям, стирая их ожидаемые формы
    for node in list(model.graph.output) + list(model.graph.value_info):
        if node.type.HasField("tensor_type"):
            node.type.tensor_type.shape.Clear()
            
    # Сохраняем "очищенный" от конфликтов граф обратно
    onnx.save(model, model_fp32)
    
    # Теперь ONNX Runtime проглотит его без ошибок
    quantize_dynamic(
        model_input=model_fp32,
        model_output=model_int8,
        weight_type=QuantType.QUInt8
    )
    print(f"✅ Готово: {model_int8}")

if __name__ == "__main__":
    scrub_and_quantize("clip_text_model")
    scrub_and_quantize("clip_vision_model")