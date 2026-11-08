from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print("=== B1. Wine Dataset Description Preview ===")
print("\n".join(wine.DESCR.split("\n")[:15]))

print("\n=== X.describe() (Summary Statistics) ===")
desc = X.describe()
print(desc)

Path("data").mkdir(parents=True, exist_ok=True)
X.to_csv("data/wine_features.csv", index=False)

pca_raw = PCA()
pca_raw.fit(X)

var_pc1 = pca_raw.explained_variance_ratio_[0]

pc1_loadings = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(
    ascending=False
)

print(f"\n=== B2. PCA on Raw Data ===")
print(f"Explained variance ratio of PC1: {var_pc1:.4f} ({var_pc1 * 100:.2f}%)")
print("\nSorted Loadings for PC1 (Raw Data):")
print(pc1_loadings)

scaler = StandardScaler()
Z = scaler.fit_transform(X)

pca_scaled = PCA()
pca_scaled.fit(Z)

explained_var = pca_scaled.explained_variance_ratio_
cum_var = np.cumsum(explained_var)

print("\n=== B3. Scaled PCA Variance Ratios ===")
for i, (ev, cv) in enumerate(zip(explained_var, cum_var), 1):
  print(f"PC{i}: Individual = {ev*100:.2f}% | Cumulative = {cv*100:.2f}%")

loadings_df = pd.DataFrame(
    pca_scaled.components_[:2].T,
    index=X.columns,
    columns=["PC1_loading", "PC2_loading"],
)
print("\n=== Loadings for PC1 and PC2 ===")
print(loadings_df.sort_values(by="PC1_loading", ascending=False))

Z_pca = pca_scaled.transform(Z)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].bar(
    range(1, len(explained_var) + 1),
    explained_var * 100,
    alpha=0.7,
    align="center",
    label="Individual",
)
axes[0].step(
    range(1, len(cum_var) + 1),
    cum_var * 100,
    where="mid",
    label="Cumulative",
    color="darkorange",
)
axes[0].axhline(
    90, color="red", linestyle="--", label="90% Threshold"
)

axes[0].set_xlabel("Principal Components")
axes[0].set_ylabel("Explained Variance (%)")
axes[0].set_title("Scree Plot")
axes[0].legend(loc="best")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(Z_pca[:, 0], Z_pca[:, 1], alpha=0.8, color="purple", edgecolors="k")
axes[1].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}%)")
axes[1].set_title("Wines projected onto PC1–PC2 plane")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

print("\n=== B4(a). K-Means with n_init=1 and varying random_state ===")
inertias_a = []
for rs in range(8):
  km_a = KMeans(
      n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs
  )
  km_a.fit(Z)
  inertias_a.append(km_a.inertia_)
  print(f"random_state={rs} -> inertia = {km_a.inertia_:.4f}")

inertias_b = []
K_range = range(1, 11)

for k in K_range:
  km_b = KMeans(
      n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0
  )
  km_b.fit(Z)
  inertias_b.append(km_b.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias_b, marker="o", linestyle="-", color="b")
plt.xlabel("Number of clusters ($k$)")
plt.ylabel("Inertia (Sum of squared distances)")
plt.title("Elbow Method for Optimal $k$ (K-Means)")
plt.xticks(K_range)
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

km_final = KMeans(
    n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0
)
km_final.fit(Z)

cluster_sizes = np.bincount(km_final.labels_)
print("\n=== B5. Cluster Sizes ===")
for cid, size in enumerate(cluster_sizes):
  print(f"Cluster {cid}: {size} wines")

centers_real = scaler.inverse_transform(km_final.cluster_centers_)
centers_df = pd.DataFrame(centers_real, columns=X.columns)

print("\n=== Cluster Centers in Real Units ===")
print(centers_df.T)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    Z_pca[:, 0], Z_pca[:, 1], c=km_final.labels_, cmap="viridis", edgecolor="k", alpha=0.8
)

centers_Z = pca_scaled.transform(km_final.cluster_centers_)
plt.scatter(
    centers_Z[:, 0],
    centers_Z[:, 1],
    c="red",
    marker="X",
    s=200,
    label="Cluster Centers",
    edgecolor="k",
)

plt.xlabel(f"PC1 ({explained_var[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({explained_var[1]*100:.1f}%)")
plt.title("Wines projected onto PC1–PC2 plane (Colored by K-Means Clusters)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.colorbar(scatter, label="Cluster ID")
plt.show()

km_scaled = KMeans(
    n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0
)
km_scaled.fit(Z)
table_scaled = pd.crosstab(cultivar, km_scaled.labels_)
agreement_scaled = table_scaled.max(axis=0).sum() / len(cultivar)

km_raw = KMeans(
    n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0
)
km_raw.fit(X)
table_raw = pd.crosstab(cultivar, km_raw.labels_)
agreement_raw = table_raw.max(axis=0).sum() / len(cultivar)

km_pca2 = KMeans(
    n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0
)
km_pca2.fit(Z_pca[:, :2])
table_pca2 = pd.crosstab(cultivar, km_pca2.labels_)
agreement_pca2 = table_pca2.max(axis=0).sum() / len(cultivar)

agreement_df = pd.DataFrame({
    "Method": [
        "Scaled Data (All Features)",
        "Raw Data (Unscaled)",
        "PC1-PC2 Plane Only",
    ],
    "Agreement Score": [agreement_scaled, agreement_raw, agreement_pca2],
})

print("\n=== B6. Agreement Scores Table ===")
print(agreement_df.to_string(index=False))

print("\n--- Crosstab: Scaled Data ---")
print(table_scaled)

print("\n--- Crosstab: Raw Data ---")
print(table_raw)

print("\n--- Crosstab: PC1-PC2 Only ---")
print(table_pca2)

Path("results").mkdir(parents=True, exist_ok=True)
agreement_df.to_csv("results/B_agreement.csv", index=False)
print("\nSaved agreement table to results/B_agreement.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)

pipe1 = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
pipe1.fit(X_train, y_train)
acc1 = pipe1.score(X_test, y_test)

pipe2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5))
pipe2.fit(X_train, y_train)
acc2 = pipe2.score(X_test, y_test)

print("\n=== BONUS: Supervised Classification vs Unsupervised Clustering ===")
print(f"Pipeline 1 (StandardScaler + k-NN(5)) Test Accuracy: {acc1:.4f} ({acc1*100:.2f}%)")
print(f"Pipeline 2 (StandardScaler + PCA(2) + k-NN(5)) Test Accuracy: {acc2:.4f} ({acc2*100:.2f}%)")

