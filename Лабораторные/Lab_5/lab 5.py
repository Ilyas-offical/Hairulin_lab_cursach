import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, Birch, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

# ============================================================
# 1. ЗАГРУЗКА ДАННЫХ (KEGG Metabolic Relation Network, Directed)
# ============================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
file_name = "Relation Network (Directed).data"
file_path = os.path.join(script_dir, file_name)

if not os.path.exists(file_path):
    if os.path.exists(file_name):
        file_path = file_name
    else:
        raise FileNotFoundError(
            f"Файл '{file_name}' не найден.\n"
            f"Ожидался путь: {file_path}\n"
            "Скачайте архив с UCI, распакуйте и положите файл рядом со скриптом."
        )

print(f"Чтение файла: {file_path}")

# --- Надёжное чтение с автоопределением разделителя ---
X_raw = None
for sep in [None, ",", "\t", ";", r"\s+"]:
    try:
        df_probe = pd.read_csv(
            file_path, sep=sep, engine="python",
            encoding="latin-1", nrows=5
        )
        if df_probe.shape[1] > 1:
            X_raw = pd.read_csv(
                file_path, sep=sep, engine="python",
                encoding="latin-1"
            )
            print(f"Файл прочитан с разделителем: {sep!r}")
            break
    except Exception:
        continue

if X_raw is None:
    raise ValueError("Не удалось определить разделитель файла.")

print("Первые столбцы:", list(X_raw.columns)[:5])
print("Форма после чтения:", X_raw.shape)

# Удаляем явные текстовые/идентификационные столбцы по имени (если они есть)
cols_to_drop = [
    c for c in X_raw.columns
    if ("text" in str(c).lower()) or ("pathwayid" in str(c).lower().replace(" ", ""))
]
if cols_to_drop:
    print("Удалены столбцы:", cols_to_drop)
    X_raw = X_raw.drop(columns=cols_to_drop, errors="ignore")

# Приводим всё к числам; нечисловые значения станут NaN
X_numeric = X_raw.apply(pd.to_numeric, errors="coerce")

# Удаляем столбцы, где все значения NaN (это и есть текстовые столбцы)
X_numeric = X_numeric.dropna(axis=1, how="all")

if X_numeric.shape[1] == 0:
    raise ValueError(
        "После очистки не осталось числовых столбцов. "
        "Проверьте разделитель и наличие заголовка в файле."
    )

# Заполняем оставшиеся пропуски медианой
X_raw = X_numeric.fillna(X_numeric.median(numeric_only=True))

print(f"Размерность признаков после очистки: {X_raw.shape}")
print("Столбцы:", list(X_raw.columns)[:10], "...")

# ============================================================
# 2. МАСШТАБИРОВАНИЕ ПРИЗНАКОВ
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print("Масштабирование выполнено (StandardScaler)")

# ============================================================
# 3. АЛГОРИТМ 1: KMeans — подбор числа кластеров
# ============================================================
k_range = range(2, 11)
inertias = []
sil_scores_kmeans = []

print("\n--- KMeans ---")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=5)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=42)
    sil_scores_kmeans.append(sil)
    print(f"KMeans k={k}: inertia={km.inertia_:.1f}, silhouette={sil:.4f}")

fig, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(list(k_range), inertias, "o-", color="tab:blue", label="Inertia")
ax1.set_xlabel("Число кластеров (k)")
ax1.set_ylabel("Inertia", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax1.twinx()
ax2.plot(list(k_range), sil_scores_kmeans, "s--", color="tab:orange", label="Silhouette")
ax2.set_ylabel("Silhouette score", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")

plt.title("KMeans: метод локтя и silhouette score")
fig.tight_layout()
plt.show()

best_k_kmeans = list(k_range)[int(np.argmax(sil_scores_kmeans))]
print(f"Лучшее k для KMeans по silhouette: {best_k_kmeans}\n")

# ============================================================
# 4. АЛГОРИТМ 2: Birch — подбор числа кластеров
# ============================================================
k_range_birch = range(2, 11)
sil_scores_birch = []

print("--- Birch ---")
for k in k_range_birch:
    birch = Birch(n_clusters=k, threshold=0.5, branching_factor=50)
    labels = birch.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=42)
    sil_scores_birch.append(sil)
    print(f"Birch k={k}: silhouette={sil:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(list(k_range_birch), sil_scores_birch, "o-")
plt.xlabel("Число кластеров (k)")
plt.ylabel("Silhouette score")
plt.title("Birch: зависимость silhouette от числа кластеров")
plt.grid(True)
plt.show()

best_k_birch = list(k_range_birch)[int(np.argmax(sil_scores_birch))]
print(f"Лучшее k для Birch: {best_k_birch} (silhouette={max(sil_scores_birch):.4f})\n")

# ============================================================
# 5. АЛГОРИТМ 3: DBSCAN — подбор eps и min_samples
# ============================================================
rng = np.random.RandomState(42)
sample_idx = rng.choice(
    X_scaled.shape[0],
    size=min(10000, X_scaled.shape[0]),
    replace=False
)
X_sample = X_scaled[sample_idx]

print("--- DBSCAN ---")
min_samples = 10
neighbors = NearestNeighbors(n_neighbors=min_samples).fit(X_sample)
distances, _ = neighbors.kneighbors(X_sample)
k_distances = np.sort(distances[:, -1])

plt.figure(figsize=(8, 4))
plt.plot(k_distances)
plt.xlabel("Точки (отсортированы по расстоянию)")
plt.ylabel(f"{min_samples}-е расстояние до соседа")
plt.title("DBSCAN: k-distance graph для выбора eps")
plt.grid(True)
plt.show()

eps_values = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
sil_scores_dbscan = []
n_clusters_dbscan = []

for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_sample)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_clusters_dbscan.append(n_clusters)

    mask = labels != -1
    if len(set(labels[mask])) > 1:
        sil = silhouette_score(X_sample[mask], labels[mask])
    else:
        sil = -1.0

    sil_scores_dbscan.append(sil)
    noise_pct = 100.0 * (labels == -1).mean()
    print(f"DBSCAN eps={eps}: кластеров={n_clusters}, шум={noise_pct:.1f}%, silhouette={sil:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(eps_values, sil_scores_dbscan, "o-", label="Silhouette")
plt.xlabel("eps")
plt.ylabel("Silhouette score")
plt.title("DBSCAN: влияние eps на качество (подвыборка 10k)")
plt.grid(True)
plt.show()

best_eps = eps_values[int(np.argmax(sil_scores_dbscan))]
print(f"\nЛучший eps для DBSCAN: {best_eps} (silhouette={max(sil_scores_dbscan):.4f})\n")

# ============================================================
# 6. СРАВНЕНИЕ АЛГОРИТМОВ (на одной подвыборке 10k)
# ============================================================
print("=== Сравнение алгоритмов на подвыборке 10 000 точек ===")

km_best = KMeans(n_clusters=best_k_kmeans, random_state=42, n_init=5)
labels_km = km_best.fit_predict(X_sample)

birch_best = Birch(n_clusters=best_k_birch, threshold=0.5, branching_factor=50)
labels_birch = birch_best.fit_predict(X_sample)

db_best = DBSCAN(eps=best_eps, min_samples=min_samples)
labels_db = db_best.fit_predict(X_sample)

results = {}
for name, labels in [("KMeans", labels_km), ("Birch", labels_birch), ("DBSCAN", labels_db)]:
    if name == "DBSCAN":
        mask = labels != -1
        X_eval = X_sample[mask]
        y_eval = labels[mask]
        noise_pct = 100.0 * (~mask).mean()
    else:
        X_eval = X_sample
        y_eval = labels
        noise_pct = 0.0

    n_cl = len(set(y_eval))
    if n_cl > 1:
        sil = silhouette_score(X_eval, y_eval)
        ch = calinski_harabasz_score(X_eval, y_eval)
        db_score = davies_bouldin_score(X_eval, y_eval)
    else:
        sil = ch = db_score = -1.0

    results[name] = {
        "n_clusters": n_cl,
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db_score,
        "noise_pct": noise_pct,
    }
    print(
        f"{name:10s} | кластеров={n_cl:2d} | шум={noise_pct:5.1f}% | "
        f"silhouette={sil:.4f} | CH={ch:.1f} | DB={db_score:.4f}"
    )

# ============================================================
# 7. ВИЗУАЛИЗАЦИЯ ЛУЧШЕГО АЛГОРИТМА (PCA 2D)
# ============================================================
best_name = max(results, key=lambda x: results[x]["silhouette"])
print(f"\nЛучший алгоритм по silhouette: {best_name}")

labels_best = {
    "KMeans": labels_km,
    "Birch": labels_birch,
    "DBSCAN": labels_db,
}[best_name]

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_sample)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_best, cmap="tab10", s=10, alpha=0.6)
plt.title(f"PCA-проекция кластеров ({best_name})")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(scatter, label="Кластер")
plt.grid(True)
plt.show()

print("\nЭксперименты завершены. Для отчёта используйте графики и таблицу сравнения.")