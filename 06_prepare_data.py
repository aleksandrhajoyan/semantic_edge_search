from PIL import Image
import os

def create_test_images():
    os.makedirs("data", exist_ok=True)
    
    # Спецификация картинок: (имя_файла, цвет)
    images_to_create = [
        ("data/cat_in_grass.jpg", "green"),
        ("data/red_sports_car.jpg", "red"),
        ("data/sunflower_field.jpg", "yellow"),
        ("data/deep_blue_ocean.jpg", "blue")
    ]
    
    print("🎨 Создаем тестовые изображения в папке data/...")
    for filename, color in images_to_create:
        img = Image.new("RGB", (224, 224), color=color)
        img.save(filename)
        print(f" ✅ Создан файл: {filename} (цвет: {color})")

if __name__ == "__main__":
    create_test_images()