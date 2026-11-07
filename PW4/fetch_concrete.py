import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)

X = concrete.data.features.copy()
y = concrete.data.targets

print("=== METADATA ===")
print(concrete.metadata)
print("\n=== VARIABLES ===")
print(concrete.variables)

X.columns = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]

y = y.iloc[:, 0].rename("strength")

os.makedirs("data", exist_ok=True)
df_combined = X.assign(strength=y)
df_combined.to_csv("data/concrete.csv", index=False)

print("\nDataset successfully fetched, processed, and saved to data/concrete.csv!")