from PIL import Image
import numpy as np
import time

# 3агрузка изображения (读取图片)
img = Image.open('image.jpg')
print("--- 2) Оригинал ---")
img.show() # 在 PyCharm 中弹窗显示
print("Фрагмент пикселей:\n", np.array(img))

w, h = img.size # Получаем ширину и высоту (获取宽高)

# 3) 提取红色通道。把除了红色（R）以外的绿（G）和蓝（B）通道全部置为 0。（严禁使用 NumPy，必须写双重 for 循环遍历每一个像素）。
print("\n--- 3) Красный канал (вручную) ---")
red_img = Image.new('RGB', (w, h))
for x in range(w):
    for y in range(h):
        r, g, b = img.getpixel((x, y))
        red_img.putpixel((x, y), (r, 0, 0)) # Оставляем только красный (只留红色)
red_img.show()
time.sleep(0.5) # 稍微停顿一下，防止图片弹窗太快

# 4) Оттенки серого (вручную)
print("\n--- 4) Оттенки серого (вручную) ---")
gray_img = Image.new('RGB', (w, h))
for x in range(w):
    for y in range(h):
        r, g, b = img.getpixel((x, y))
        gray = int((r + g + b) / 3)
        gray_img.putpixel((x, y), (gray, gray, gray))
gray_img.show()
time.sleep(0.5)

# 5) 顺时针旋转 90 度。
print("\n--- 5) Поворот на 90 градусов (вручную) ---")
rot_img = Image.new('RGB', (h, w)) # Новый размер (宽高互换)
for x in range(w):
    for y in range(h):
        rot_img.putpixel((h - 1 - y, x), img.getpixel((x, y)))
rot_img.show()
time.sleep(0.5)

# 6) 缩小一半。手写代码把相邻的 4 个像素（2x2 区域）求平均值，合并成 1 个像素。
print("\n--- 6) Уменьшение в 2 раза (вручную) ---")
small_img = Image.new('RGB', (w // 2, h // 2))

# 重点修改：range(0, w-1, 2) 保证了 x 和 x+1 都不会越界
for x in range(0, w - 1, 2):
    for y in range(0, h - 1, 2):
        # 直接读取 4 个相邻像素，不需要再做安全判断
        p1 = img.getpixel((x, y))
        p2 = img.getpixel((x + 1, y))
        p3 = img.getpixel((x, y + 1))
        p4 = img.getpixel((x + 1, y + 1))

        # 求平均值
        r = (p1[0] + p2[0] + p3[0] + p4[0]) // 4
        g = (p1[1] + p2[1] + p3[1] + p4[1]) // 4
        b = (p1[2] + p2[2] + p3[2] + p4[2]) // 4

        small_img.putpixel((x // 2, y // 2), (r, g, b))

small_img.show()
time.sleep(0.5)

# 7) 用图像处理库自带的 resize() 函数完成缩小一半的操作
print("\n--- 7) Уменьшение в 2 раза (библиотека) ---")
img.resize((w // 2, h // 2)).show()