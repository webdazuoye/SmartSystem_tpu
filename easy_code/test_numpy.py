import numpy as np

# 1) Преобразование списка в массив и прибавление 5
# (列表转数组，所有元素加5，不使用循环)
print("--- 1) ---")
A = [5, 10, -5, 15, 25]
print(np.array(A) + 5)

# 2) Вычисление корней уравнения A * X + 5 = 0
# (解方程，X = -5 / A)
print("\n--- 2) ---")
A = [5, 10, -5, 15, 25]
print(-5 / np.array(A))

# 3) Преобразование к типу данных uint8
# (转换为uint8类型，注意负数会溢出，大于255会截断)
print("\n--- 3) ---")
A = [500, 250, -50, 15, 10]
#print(np.array(A, dtype=np.uint8))
print(np.array(A, dtype=np.int32).astype(np.uint8))

# 4) Вычисление по формуле C = (A + B) * 2 - 5
print("\n--- 4) ---")
A = [1, 2, 3, 4, 5]
B = [1, 2, 3, 4, 5]
C = (np.array(A) + np.array(B)) * 2 - 5
print(C)

# 5) Вычисление по формуле C = (A + B) * 3 - 5 (двумерный массив)
# (二维数组的公式计算)
print("\n--- 5) ---")
A = [[1, 2], [3, 4], [5, 6]]
B = [[1, 2], [3, 4], [5, 6]]
C = (np.array(A) + np.array(B)) * 3 - 5
print(C)

# 6) Сумма элементов массива (функция sum)
# (使用 sum 函数求和)
print("\n--- 6) ---")
A = [1, 50, 100, 250, 300]
print("Сумма:", np.sum(A))

# 7) Среднее значение элементов массива (функция mean)
# (使用 mean 函数求平均值)
print("\n--- 7) ---")
A = [1, 50, 100, 200, 300]
print("Среднее:", np.mean(A))

# 8) Приведение к интервалу [-1; 1] (abs и max)
# (绝对值除以最大值，进行归一化)
print("\n--- 8) ---")
A = np.array([1, -5, 8, 7, -10])
print(A / np.max(np.abs(A)))

# 9) Вывод формы массива (функция shape)
# (输出矩阵的维度)
print("\n--- 9) ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
print("Форма массива:", A.shape)

# 10) Преобразование двумерного массива в одномерный (reshape)
# (使用 reshape 展平数组)
print("\n--- 10) ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
print(A.reshape(-1), "Форма:", A.reshape(-1).shape)

# 11) Преобразование одномерного массива в трехмерный (reshape)
# (转换为三维数组 2x2x2)
print("\n--- 11) ---")
A = np.array([1, 2, 3, 4, 5, 6, 7, 8])
print(A.reshape(2, 2, 2))

# 12) Среднее по строкам (axis=1)
# (按行求平均)
print("\n--- 12) ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
print("Среднее по строкам:", np.mean(A, axis=1))

# 13) Среднее по столбцам (axis=0)
# (按列求平均)
print("\n--- 13) ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
print("Среднее по столбцам:", np.mean(A, axis=0))

# 14) Преобразование в список list и добавление среднего значения
# (转成普通列表，并在末尾追加平均值)
print("\n--- 14) ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
avg = np.mean(A)
A_list = A.tolist()
A_list.append(avg)
print(A_list)

# 15) Вычитание 4, фильтрация отрицательных, сортировка пузырьком
# (减去4，过滤掉小于0的，然后手动写冒泡排序)
print("\n--- 15) ---")
A = np.array([6, 4, 3, 2, 5, 1])
A_list = (A - 4).tolist()
A_filtered = [x for x in A_list if x >= 0] # Фильтрация (过滤)

# Сортировка пузырьком (冒泡排序算法)
for i in range(len(A_filtered)):
    for j in range(len(A_filtered) - 1 - i):
        if A_filtered[j] > A_filtered[j+1]:
            A_filtered[j], A_filtered[j+1] = A_filtered[j+1], A_filtered[j]
print(A_filtered)