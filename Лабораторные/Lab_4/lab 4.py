import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# 1.(Banknote Authentication, вариант 7)

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv"
df = pd.read_csv(url, header=None)
df.columns = ["variance", "skewness", "curtosis", "entropy", "class"]

X = df.drop("class", axis=1).values
y = df["class"].values
print(f"Размерность данных: {X.shape}, классы: {np.unique(y)}")


X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)
print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


perceptron = Perceptron(random_state=42, max_iter=1000)
perceptron.fit(X_train_scaled, y_train)

mlp_base = MLPClassifier(
    hidden_layer_sizes=(50,),
    solver="adam",
    alpha=1e-4,
    learning_rate_init=0.001,
    max_iter=1000,
    random_state=42,
)
mlp_base.fit(X_train_scaled, y_train)

print("\n=== Базовые модели ===")
for name, model in [("Perceptron", perceptron), ("MLP (base)", mlp_base)]:
    val_acc = accuracy_score(y_val, model.predict(X_val_scaled))
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))
    print(f"{name}: val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")


learning_rates = [0.0001, 0.001, 0.01, 0.1, 0.5]
val_scores_lr = []
for lr in learning_rates:
    mlp = MLPClassifier(
        hidden_layer_sizes=(50,), solver="adam", alpha=1e-4,
        learning_rate_init=lr, max_iter=1000, random_state=42,
    )
    mlp.fit(X_train_scaled, y_train)
    val_scores_lr.append(accuracy_score(y_val, mlp.predict(X_val_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(learning_rates, val_scores_lr, marker="o")
plt.xscale("log")
plt.xlabel("learning_rate_init")
plt.ylabel("Accuracy (validation)")
plt.title("Влияние скорости обучения на точность MLP (solver='adam')")
plt.grid(True)
plt.show()

best_lr = learning_rates[int(np.argmax(val_scores_lr))]
print(f"\nЛучший learning_rate_init: {best_lr} (val_acc={max(val_scores_lr):.4f})")


alphas = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
val_scores_alpha = []
for alpha in alphas:
    mlp = MLPClassifier(
        hidden_layer_sizes=(50,), solver="adam", alpha=alpha,
        learning_rate_init=0.001, max_iter=1000, random_state=42,
    )
    mlp.fit(X_train_scaled, y_train)
    val_scores_alpha.append(accuracy_score(y_val, mlp.predict(X_val_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(alphas, val_scores_alpha, marker="o")
plt.xscale("log")
plt.xlabel("alpha (регуляризация)")
plt.ylabel("Accuracy (validation)")
plt.title("Влияние регуляризации на точность MLP")
plt.grid(True)
plt.show()

best_alpha = alphas[int(np.argmax(val_scores_alpha))]
print(f"Лучший alpha: {best_alpha} (val_acc={max(val_scores_alpha):.4f})")


solvers = ["lbfgs", "sgd", "adam"]
val_scores_solver = []
for solver in solvers:
    mlp = MLPClassifier(
        hidden_layer_sizes=(50,), solver=solver, alpha=1e-4,
        learning_rate_init=0.001, max_iter=1000, random_state=42,
    )
    mlp.fit(X_train_scaled, y_train)
    val_scores_solver.append(accuracy_score(y_val, mlp.predict(X_val_scaled)))

plt.figure(figsize=(6, 4))
plt.bar(solvers, val_scores_solver)
plt.ylim(0.9, 1.0)
plt.ylabel("Accuracy (validation)")
plt.title("Сравнение solver'ов MLPClassifier")
plt.show()

best_solver = solvers[int(np.argmax(val_scores_solver))]
print(f"Лучший solver: {best_solver} (val_acc={max(val_scores_solver):.4f})")


eta0_values = [0.01, 0.1, 0.5, 1.0]
val_scores_eta = []
for eta in eta0_values:
    per = Perceptron(eta0=eta, alpha=1e-4, max_iter=1000, random_state=42)
    per.fit(X_train_scaled, y_train)
    val_scores_eta.append(accuracy_score(y_val, per.predict(X_val_scaled)))

plt.figure(figsize=(6, 4))
plt.plot(eta0_values, val_scores_eta, marker="o")
plt.xlabel("eta0 (скорость обучения Perceptron)")
plt.ylabel("Accuracy (validation)")
plt.title("Влияние eta0 на точность Perceptron")
plt.grid(True)
plt.show()

best_eta = eta0_values[int(np.argmax(val_scores_eta))]
print(f"Лучший eta0: {best_eta} (val_acc={max(val_scores_eta):.4f})")


print("\n=== Финальная оценка на тесте ===")

best_mlp = MLPClassifier(
    hidden_layer_sizes=(50,),
    solver=best_solver,
    alpha=best_alpha,
    learning_rate_init=best_lr,
    max_iter=1000,
    random_state=42,
)
best_mlp.fit(X_train_scaled, y_train)
mlp_test_acc = accuracy_score(y_test, best_mlp.predict(X_test_scaled))
print(f"MLP (лучшие параметры): test_acc={mlp_test_acc:.4f}")

best_perceptron = Perceptron(eta0=best_eta, alpha=1e-4, max_iter=1000, random_state=42)
best_perceptron.fit(X_train_scaled, y_train)
per_test_acc = accuracy_score(y_test, best_perceptron.predict(X_test_scaled))
print(f"Perceptron (лучший eta0): test_acc={per_test_acc:.4f}")