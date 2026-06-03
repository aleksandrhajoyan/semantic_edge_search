import os
from onnxruntime.quantization import quantize_dynamic, QuantType

def quantize_text_model():
    model_fp32 = "data/clip_text_model.onnx"
    model_int8 = "data/clip_text_model_quant.onnx"
    
    print(f"[1] Начинаем динамическое INT8 квантование для: {model_fp32}...")
    
    # Запускаем квантование. Для трансформеров на CPU лучше всего квантовать 
    # узлы линейных слоев (MatMul).
    quantize_dynamic(
        model_input=model_fp32,
        model_output=model_int8,
        weight_type=QuantType.QUInt8 # Оптимально для CPU инференса в ONNX Runtime
    )
    
    size_fp32 = os.path.getsize(model_fp32) / (1024 * 1024)
    size_int8 = os.path.getsize(model_int8) / (1024 * 1024)
    
    print("✅ Квантование текстовой модели завершено!")
    print(f"📊 Размер FP32: {size_fp32:.2f} MB")
    print(f"📊 Размер INT8: {size_int8:.2f} MB")
    print(f"📉 Сжатие в {size_fp32 / size_int8:.2f} раз!")

if __name__ == "__main__":
    quantize_text_model()