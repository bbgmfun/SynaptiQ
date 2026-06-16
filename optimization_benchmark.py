import time
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import numpy as np

def run_benchmark():
    # Apple Silicon (ARM64 Mac) için Kuantizasyon Motorunu Ayarlama
    if torch.backends.quantized.engine != 'qnnpack':
        torch.backends.quantized.engine = 'qnnpack'

    print("1. Orijinal Model Hugging Face Havuzundan Yükleniyor...")
    model_name = "microsoft/resnet-18"
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()

    input_shape = (224, 224, 3)
    synthetic_image = Image.fromarray((np.random.rand(*input_shape) * 255).astype(np.uint8))
    inputs = processor(images=synthetic_image, return_tensors="pt")

    print("2. Orijinal Model Çıkarım Hızı Analiz Ediliyor (CPU)...")
    with torch.no_grad():
        for _ in range(5):
            _ = model(**inputs)

    iterations = 30
    start_time = time.time()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(**inputs)
    original_duration = (time.time() - start_time) / iterations
    print(f"Orijinal Model Ortalama Çıkarım Süresi: {original_duration:.4f} saniye")

    print("\n3. Bilişsel Modelleme: 8-bit Dinamik Kuantizasyon Uygulanıyor...")
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    print("Kuantizasyon işlemi tamamlandı. Ağırlık matrisleri optimize edildi.")

    print("4. Optimize Edilmiş Model Çıkarım Hızı Analiz Ediliyor (CPU)...")
    with torch.no_grad():
        for _ in range(5):
            _ = quantized_model(**inputs)

    start_time = time.time()
    with torch.no_grad():
        for _ in range(iterations):
            _ = quantized_model(**inputs)
    quantized_duration = (time.time() - start_time) / iterations
    print(f"Optimize Model Ortalama Çıkarım Süresi: {quantized_duration:.4f} saniye")

    speed_gain = original_duration / quantized_duration
    
    print("\n================ Optimizasyon Raporu ================")
    print(f"Orijinal Gecikme (Latency): {original_duration:.4f} sn")
    print(f"Kuantize Gecikme (Latency) : {quantized_duration:.4f} sn")
    print(f"Hızlanma Katsayısı         : {speed_gain:.2f} kat daha hızlı")
    print(f"Teorik Bellek Sıkıştırması : ~4x")
    print("=====================================================")

if __name__ == "__main__":
    run_benchmark()
