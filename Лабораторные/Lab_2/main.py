import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Для 3D-графиков


print("--- Задание 1: Генерация данных ---")

# Выбираем диапазоны (студент выбирает сам)
x1_min, x1_max = 1.0, 10.0
x2_min, x2_max = 1.0, 10.0

# Генерируем 500 точек с помощью linspace (> 400 строк)
x1 = np.linspace(x1_min, x1_max, 500)
x2 = np.linspace(x2_min, x2_max, 500)

# Вычисляем y по формуле варианта 6: y = 5 * log(x1) * x2^2
# np.log — натуральный логарифм. Если нужен десятичный, замени на np.log10
y = 5 * np.log(x1) * (x2 ** 2)

# Создаем DataFrame
df = pd.DataFrame({
    'x1': x1,
    'x2': x2,
    'y': y
})

# Сохраняем в CSV
df.to_csv('lab2_data.csv', index=False)
print("Файл 'lab2_data.csv' успешно создан.")
print(df.head())

# ==========================================
# ЗАДАНИЕ 2: Построение графиков 2D
# ==========================================
print("\n--- Задание 2: Построение графиков ---")

# Читаем данные из CSV
df = pd.read_csv('lab2_data.csv')

# Для графика y(x1) зафиксируем x2 (например, x2 = 5.0)
const_x2 = 5.0
# Фильтруем строки, где x2 близко к 5.0 (с допуском)
df_slice_x1 = df[np.isclose(df['x2'], const_x2, atol=0.05)]

# Для графика y(x2) зафиксируем x1 (например, x1 = 5.0)
const_x1 = 5.0
df_slice_x2 = df[np.isclose(df['x1'], const_x1, atol=0.05)]

# Создаем фигуру с двумя графиками
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График 1: y(x1) при x2 = const
axes[0].scatter(df_slice_x1['x1'], df_slice_x1['y'], color='blue', s=10)
axes[0].set_title(f'График y(x1) при x2 = {const_x2}')
axes[0].set_xlabel('x1')
axes[0].set_ylabel('y')
axes[0].grid(True)

# График 2: y(x2) при x1 = const
axes[1].scatter(df_slice_x2['x2'], df_slice_x2['y'], color='red', s=10)
axes[1].set_title(f'График y(x2) при x1 = {const_x1}')
axes[1].set_xlabel('x2')
axes[1].set_ylabel('y')
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ==========================================
# ЗАДАНИЕ 3: Среднее, минимальное и максимальное значения
# ==========================================
print("\n--- Задание 3: Статистика по столбцам ---")

stats = df.agg(['mean', 'min', 'max'])
print(stats)

# ==========================================
# ЗАДАНИЕ 4: Фильтрация и сохранение в новый CSV
# ==========================================
print("\n--- Задание 4: Фильтрация данных ---")

mean_x1 = df['x1'].mean()
mean_x2 = df['x2'].mean()

# Условие: x1 < среднее x1 ИЛИ x2 < среднее x2
filtered_df = df[(df['x1'] < mean_x1) | (df['x2'] < mean_x2)]

filtered_df.to_csv('lab2_filtered.csv', index=False)
print(f"Среднее x1: {mean_x1:.2f}, Среднее x2: {mean_x2:.2f}")
print(f"Сохранено {len(filtered_df)} строк в 'lab2_filtered.csv'")

# ==========================================
# ЗАДАНИЕ 5: 3D график
# ==========================================
print("\n--- Задание 5: Построение 3D графика ---")

# Для 3D-графика нужна сетка (meshgrid)
x1_grid = np.linspace(x1_min, x1_max, 50)
x2_grid = np.linspace(x2_min, x2_max, 50)
X1, X2 = np.meshgrid(x1_grid, x2_grid)

# Вычисляем Y для всей сетки
Y = 5 * np.log(X1) * (X2 ** 2)

# Создаем отдельное окно для 3D
fig_3d = plt.figure(figsize=(10, 7))
ax = fig_3d.add_subplot(111, projection='3d')

# Строим поверхность
surf = ax.plot_surface(X1, X2, Y, cmap='viridis', edgecolor='none')
ax.set_title('3D график функции y = 5 * log(x1) * x2^2')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')

# Добавляем цветовую шкалу
fig_3d.colorbar(surf, shrink=0.5, aspect=5)

plt.show()