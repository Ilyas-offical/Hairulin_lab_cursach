import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
print("--- 1. Загрузка данных ---")
data = pd.read_csv('forestfires.csv')

# Кодируем категориальные признаки (месяц и день недели) в числа
data['month'] = pd.Categorical(data['month']).codes
data['day'] = pd.Categorical(data['day']).codes

# Признаки (X) — все, кроме площади пожара (area)
X = data.drop('area', axis=1).values
# Целевая переменная (y) — площадь пожара
y_raw = data['area'].values

# Логарифмируем целевую переменную, чтобы убрать выбросы
y = np.log1p(y_raw)

print(f"Размер выборки: {X.shape[0]} записей, {X.shape[1]} признаков")
print(f"Медиана area: {np.median(y_raw):.2f}, Максимум: {y_raw.max():.2f}")

# 2. РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ (С НУЛЯ)

print("\n--- 2. Разделение выборки ---")


def my_train_test_split(X, y, test_size=0.3, random_state=42):

    # Устанавливаем seed для генератора случайных чисел
    rng = np.random.default_rng(random_state)
    n_samples = len(X)

    # Создаём массив индексов от 0 до n_samples-1
    indices = np.arange(n_samples)

    # Перемешиваем индексы случайным образом
    rng.shuffle(indices)

    # Определяем, сколько записей пойдёт в тестовую выборку
    split_point = int(test_size * n_samples)

    # Первые split_point индексов — тест, остальные — обучение
    test_indices = indices[:split_point]
    train_indices = indices[split_point:]

    # Возвращаем разделённые данные
    return (X[train_indices], X[test_indices],
            y[train_indices], y[test_indices])


X_train, X_test, y_train, y_test = my_train_test_split(X, y, test_size=0.3, random_state=42)

# НОРМАЛИЗАЦИЯ признаков (вручную, без sklearn)
# Считаем mean и std ТОЛЬКО на обучающей выборке
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1  # защита от деления на ноль

X_train_norm = (X_train - mean) / std
X_test_norm = (X_test - mean) / std

print(f"Обучающая выборка: {X_train_norm.shape[0]} записей")
print(f"Тестовая выборка: {X_test_norm.shape[0]} записей")


# 3. ЛИНЕЙНАЯ РЕГРЕССИЯ

print("\n--- 3. Линейная регрессия ---")
lin_reg = LinearRegression()
lin_reg.fit(X_train_norm, y_train)

y_train_pred = lin_reg.predict(X_train_norm)
y_test_pred = lin_reg.predict(X_test_norm)

mse_train_lin = mean_squared_error(y_train, y_train_pred)
mse_test_lin = mean_squared_error(y_test, y_test_pred)

print(f"MSE на обучении: {mse_train_lin:.4f}")
print(f"MSE на тесте: {mse_test_lin:.4f}")

# 4. ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ

print("\n--- 4. Полиномиальная регрессия ---")
degrees = range(1, 5)
mse_train_poly = []
mse_test_poly = []

for d in degrees:
    poly = PolynomialFeatures(degree=d, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_norm)
    X_test_poly = poly.transform(X_test_norm)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    mse_train_poly.append(mean_squared_error(y_train, model.predict(X_train_poly)))
    mse_test_poly.append(mean_squared_error(y_test, model.predict(X_test_poly)))

    print(f"Степень {d}: MSE_train = {mse_train_poly[-1]:.4f}, "
          f"MSE_test = {mse_test_poly[-1]:.4f}, "
          f"признаков = {X_train_poly.shape[1]}")

plt.figure(figsize=(10, 6))
plt.plot(degrees, mse_train_poly, 'o-', label='Обучающая выборка')
plt.plot(degrees, mse_test_poly, 's-', label='Тестовая выборка')
plt.xlabel('Степень полинома')
plt.ylabel('MSE (log-шкала area)')
plt.title('Зависимость точности от степени полинома')
plt.legend()
plt.grid(True)
plt.show()


# 5. РЕГУЛЯРИЗАЦИЯ (Ridge)

print("\n--- 5. Регуляризация (Ridge) ---")
alphas = np.logspace(-3, 2, 30)
mse_train_ridge = []
mse_test_ridge = []

best_degree = 2
poly = PolynomialFeatures(degree=best_degree, include_bias=False)
X_train_poly = poly.fit_transform(X_train_norm)
X_test_poly = poly.transform(X_test_norm)

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_poly, y_train)

    mse_train_ridge.append(mean_squared_error(y_train, ridge.predict(X_train_poly)))
    mse_test_ridge.append(mean_squared_error(y_test, ridge.predict(X_test_poly)))

plt.figure(figsize=(10, 6))
plt.plot(alphas, mse_train_ridge, 'o-', label='Обучающая выборка')
plt.plot(alphas, mse_test_ridge, 's-', label='Тестовая выборка')
plt.xscale('log')
plt.xlabel('Коэффициент регуляризации alpha')
plt.ylabel('MSE (log-шкала area)')
plt.title(f'Влияние регуляризации Ridge (полином степени {best_degree})')
plt.legend()
plt.grid(True)
plt.show()

best_alpha_idx = np.argmin(mse_test_ridge)
print(f"Лучший alpha: {alphas[best_alpha_idx]:.4f}")
print(f"Минимальный MSE на тесте: {mse_test_ridge[best_alpha_idx]:.4f}")