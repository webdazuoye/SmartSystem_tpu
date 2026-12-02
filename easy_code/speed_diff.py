import time
from PIL import Image
import numpy as np

img = Image.open('image1.png')
img = img.convert('RGB')  # <--- 加上这一行，强制去掉透明度通道
w, h = img.size
print("--- 8) Чистый Python (без NumPy) ---")
start = time.time()
for x in range(w):
    for y in range(h):
        r, g, b = img.getpixel((x, y))
        _ = int((r + g + b) / 3)
python_time = time.time() - start
print(f"Время: {python_time:.4f} сек.")

print("\n--- 9) С использованием NumPy ---")
img_np = np.array(img)
start = time.time()
gray_np = np.mean(img_np, axis=2).astype(np.uint8)
numpy_time = time.time() - start
print(f"Время: {numpy_time:.4f} сек.")

print("\n--- 10) Вывод ---")
print(f"NumPy ускорил программу примерно в {python_time / numpy_time:.1f} раз.")