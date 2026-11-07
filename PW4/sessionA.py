import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from pathlib import Path
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/concrete.csv")

print(df.head())
print(df.info())

print("Duplicate rows count:", df.duplicated().sum())
print("Missing values per column:\n", df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Dataset shape after removing duplicates:", df.shape)

X = df.drop(columns=["strength"])
y = df["strength"]

print("\n=== Descriptive Statistics ===")
print(df.describe())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(df["cement"], y, alpha=0.6, color="tab:blue")
axes[0].set_title("Strength vs Cement")
axes[0].set_xlabel("Cement (kg/m^3)")
axes[0].set_ylabel("Strength (MPa)")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(df["age"], y, alpha=0.6, color="tab:orange")
axes[1].set_title("Strength vs Age")
axes[1].set_xlabel("Age (days)")
axes[1].set_ylabel("Strength (MPa)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n=== Data Split Sizes ===")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

lr = LinearRegression(fit_intercept=True)
lr.fit(X_train, y_train)

y_train_pred = lr.predict(X_train)
y_test_pred = lr.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

n = X_train.shape[0]
p = X_train.shape[1]
train_r2_adj = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

print("\n=== A4. Linear Regression Metrics ===")
print(f"Train RMSE:          {train_rmse:.4f} MPa")
print(f"Test RMSE:           {test_rmse:.4f} MPa")
print(f"Test MAE:            {test_mae:.4f} MPa")
print(f"Train R^2:           {train_r2:.4f}")
print(f"Train Adjusted R^2:  {train_r2_adj:.4f}")
print(f"Test R^2:            {test_r2:.4f}")

print("\n=== Fitted Equation Coefficients ===")
print(f"Intercept (beta_0): {lr.intercept_:.4f} MPa")
for col, coef in zip(X.columns, lr.coef_):
    print(f"  coef_{col}: {coef:.4f}")

residuals = y_test - y_test_pred

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_test["age"], residuals, alpha=0.6, color="tab:purple")
ax.axhline(0, color="red", linestyle="--", linewidth=1)
ax.set_xscale("log")
ax.set_title("Test Set Residuals vs Age (Log Scale)")
ax.set_xlabel("Age (days, log scale)")
ax.set_ylabel("Residual (True - Predicted Strength, MPa)")
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

degrees = [1, 2, 3, 4]
results = []

for d in degrees:
  model = make_pipeline(
      PolynomialFeatures(degree=d, include_bias=False),
      StandardScaler(),
      LinearRegression(),
  )

  model.fit(X_train, y_train)

  y_tr_pred = model.predict(X_train)
  y_te_pred = model.predict(X_test)

  p = model[0].n_output_features_

  tr_rmse = np.sqrt(mean_squared_error(y_train, y_tr_pred))
  te_rmse = np.sqrt(mean_squared_error(y_test, y_te_pred))
  tr_r2 = r2_score(y_train, y_tr_pred)
  te_r2 = r2_score(y_test, y_te_pred)

  n_tr = X_train.shape[0]
  tr_adj_r2 = 1 - (1 - tr_r2) * (n_tr - 1) / (n_tr - p - 1)

  results.append({
      "Degree": d,
      "Features (p)": p,
      "Train RMSE": tr_rmse,
      "Test RMSE": te_rmse,
      "Train R^2": tr_r2,
      "Train Adj R^2": tr_adj_r2,
      "Test R^2": te_r2,
  })

df_results = pd.DataFrame(results)
print("\n=== A5. Polynomial Regression Results ===")
print(
    df_results.to_string(
        index=False,
        formatters={
            "Train RMSE": "{:.4f}".format,
            "Test RMSE": "{:.4f}".format,
            "Train R^2": "{:.4f}".format,
            "Train Adj R^2": "{:.4f}".format,
            "Test R^2": "{:.4f}".format,
        },
    )
)

y_class = (df["strength"] >= 40).astype(int)

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

print("\n=== Class Proportions (Train) ===")
print(c_train.value_counts(normalize=True))

k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_results = []

for k in k_values:
  knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
  knn_pipe.fit(Xc_train, c_train)

  tr_acc = knn_pipe.score(Xc_train, c_train)
  te_acc = knn_pipe.score(Xc_test, c_test)

  knn_results.append({"K": k, "Train Accuracy": tr_acc, "Test Accuracy": te_acc})

df_knn = pd.DataFrame(knn_results)
print("\n=== KNN Sweep Results ===")
print(
    df_knn.to_string(
        index=False,
        formatters={
            "Train Accuracy": "{:.4f}".format,
            "Test Accuracy": "{:.4f}".format,
        },
    )
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    df_knn["K"],
    df_knn["Train Accuracy"],
    marker="o",
    label="Train Accuracy",
    color="tab:blue",
)
ax.plot(
    df_knn["K"],
    df_knn["Test Accuracy"],
    marker="s",
    label="Test Accuracy",
    color="tab:orange",
)
ax.set_xscale("log")
ax.set_xlabel("K (log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN Accuracy vs K")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()
plt.show()

chosen_k = 5
knn_scaled = make_pipeline(
    StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)
)
knn_unscaled = KNeighborsClassifier(
    n_neighbors=chosen_k
)

knn_scaled.fit(Xc_train, c_train)
knn_unscaled.fit(Xc_train, c_train)

print(f"\n=== Impact of Scaler (K={chosen_k}) ===")
print(f"Test Accuracy WITH scaler:    {knn_scaled.score(Xc_test, c_test):.4f}")
print(f"Test Accuracy WITHOUT scaler: {knn_unscaled.score(Xc_test, c_test):.4f}")

split_accuracies = []
for seed in range(5):
  X_tr, X_te, y_tr, y_te = train_test_split(
      X, y_class, test_size=0.2, random_state=seed, stratify=y_class
  )
  model = make_pipeline(
      StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)
  )
  model.fit(X_tr, y_tr)
  split_accuracies.append(model.score(X_te, y_te))

print(f"\n=== Stability Across 5 Splits (K={chosen_k}) ===")
for seed, acc in enumerate(split_accuracies):
  print(f"Split random_state={seed}: Test Accuracy = {acc:.4f}")
print(f"Spread (Max - Min): {max(split_accuracies) - min(split_accuracies):.4f}")

depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_results = []

for d in depths:
  dt = DecisionTreeClassifier(
      criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0
  )
  dt.fit(Xc_train, c_train)

  tr_acc = dt.score(Xc_train, c_train)
  te_acc = dt.score(Xc_test, c_test)
  n_leaves = dt.get_n_leaves()

  tree_results.append({
      "Max Depth": str(d),
      "Leaves": n_leaves,
      "Train Accuracy": tr_acc,
      "Test Accuracy": te_acc,
  })

df_tree = pd.DataFrame(tree_results)
print("\n=== Decision Tree Sweep Results ===")
print(
    df_tree.to_string(
        index=False,
        formatters={
            "Train Accuracy": "{:.4f}".format,
            "Test Accuracy": "{:.4f}".format,
        },
    )
)

x_vals = [str(d) for d in depths]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    x_vals,
    df_tree["Train Accuracy"],
    marker="o",
    label="Train Accuracy",
    color="tab:blue",
)
ax.plot(
    x_vals,
    df_tree["Test Accuracy"],
    marker="s",
    label="Test Accuracy",
    color="tab:orange",
)
ax.set_xlabel("Max Depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Accuracy vs Max Depth")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()
plt.show()

chosen_depth = 3
dt_chosen = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=chosen_depth,
    min_samples_leaf=1,
    random_state=0,
)
dt_chosen.fit(Xc_train, c_train)

print(f"\n=== Top Levels of Decision Tree (max_depth={chosen_depth}) ===")
tree_structure = export_text(
    dt_chosen, feature_names=list(X.columns), max_depth=2
)
print(tree_structure)

chosen_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
chosen_knn.fit(Xc_train, c_train)
knn_preds = chosen_knn.predict(Xc_test)

chosen_tree = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=0)
chosen_tree.fit(Xc_train, c_train)
tree_preds = chosen_tree.predict(Xc_test)

models_dict = {"KNN (K=7)": knn_preds, "Decision Tree (Depth=4)": tree_preds}

metrics_list = []
for name, preds in models_dict.items():
    tn, fp, fn, tp = confusion_matrix(c_test, preds).ravel()
    acc = accuracy_score(c_test, preds)
    prec = precision_score(c_test, preds, zero_division=0)
    rec = recall_score(c_test, preds, zero_division=0)
    f1 = f1_score(c_test, preds, zero_division=0)

    metrics_list.append({
        "Model": name,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })

df_metrics = pd.DataFrame(metrics_list)
print("\n=== A7. Comparison of Chosen Models ===")
print(df_metrics.to_string(index=False, formatters={
    "Accuracy": "{:.4f}".format,
    "Precision": "{:.4f}".format,
    "Recall": "{:.4f}".format,
    "F1-Score": "{:.4f}".format,
}))

print("\n=== Threshold Analysis (Decision Tree) ===")
tree_proba = chosen_tree.predict_proba(Xc_test)[:, 1]
thresholds = [0.3, 0.5, 0.7, 0.9]

for t in thresholds:
    t_preds = (tree_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, t_preds).ravel()
    prec = precision_score(c_test, t_preds, zero_division=0)
    rec = recall_score(c_test, t_preds, zero_division=0)
    print(f"Threshold {t}: TP={tp}, FP={fp}, FN={fn}, TN={tn} | Precision={prec:.4f}, Recall={rec:.4f}")

Path("results").mkdir(parents=True, exist_ok=True)
df_metrics.to_csv("results/A_metrics.csv", index=False)
print("\nMetrics successfully saved to results/A_metrics.csv!")

raw_coefs = lr.coef_

lr_scaled_pipe = make_pipeline(StandardScaler(), LinearRegression())
lr_scaled_pipe.fit(X_train, y_train)
std_coefs = lr_scaled_pipe[-1].coef_

tree_imps = chosen_tree.feature_importances_

perm_knn = permutation_importance(chosen_knn, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
perm_tree = permutation_importance(chosen_tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)

knn_perm_imps = perm_knn.importances_mean
tree_perm_imps = perm_tree.importances_mean

df_importance = pd.DataFrame({
    "Feature": X.columns,
    "Raw Coef": raw_coefs,
    "Std Coef": std_coefs,
    "Tree Imp": tree_imps,
    "KNN Perm Imp": knn_perm_imps,
    "Tree Perm Imp": tree_perm_imps
})

print("\n=== A8. Feature Importance Comparison ===")
print(df_importance.to_string(index=False, formatters={
    "Raw Coef": "{:.4f}".format,
    "Std Coef": "{:.4f}".format,
    "Tree Imp": "{:.4f}".format,
    "KNN Perm Imp": "{:.4f}".format,
    "Tree Perm Imp": "{:.4f}".format,
}))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].barh(X.columns, std_coefs, color="tab:blue")
axes[0].set_title("Standardized Coefficients")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].barh(X.columns, tree_imps, color="tab:orange")
axes[1].set_title("Decision Tree Importances")
axes[1].grid(True, linestyle="--", alpha=0.5)

axes[2].barh(X.columns, knn_perm_imps, color="tab:green")
axes[2].set_title("KNN Permutation Importances (F1)")
axes[2].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

X_train_physics = X_train.copy()
X_test_physics = X_test.copy()

X_train_physics["age"] = np.log(X_train_physics["age"])
X_test_physics["age"] = np.log(X_test_physics["age"])

for df_p in [X_train_physics, X_test_physics]:
  binder = df_p["cement"] + df_p["slag"] + df_p["ash"]
  df_p["water"] = df_p["water"] / binder  # перезаписываем столбец water как w/b

lr_physics = LinearRegression()
lr_physics.fit(X_train_physics, y_train)

y_phys_pred = lr_physics.predict(X_test_physics)
phys_test_r2 = r2_score(y_test, y_phys_pred)
phys_features_count = X_train_physics.shape[1]

print("\n=== Bonus: Physics-Informed Linear Regression ===")
print(f"Number of features (p): {phys_features_count}")
print(f"Test R^2 (Physics features): {phys_test_r2:.4f}")

