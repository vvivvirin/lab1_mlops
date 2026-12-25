import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(42)
n = 300
f1, f2, f3, f4 = rng.random(n), rng.random(n), rng.random(n), rng.random(n)
score = f1 + 0.8 * f2 - 0.6 * f3 + 0.4 * f4 + rng.normal(0, 0.5, n)
target = (score > 0.5).astype(int)
df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "f4": f4, "target": target})
df.to_csv("data/dataset.csv", index=False)
print("v1.0 shape:", df.shape, "| positives:", int(target.sum()))