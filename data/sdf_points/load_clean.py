import numpy as np

data = np.load("clean_dataset.npz", allow_pickle=True)

sample0 = data["9"].item()   # ← because values are dicts
print(sample0)
# pts = sample0["pts"][0]
# sdf = sample0["sdf"][0]
# print(pts)
# print(sdf)