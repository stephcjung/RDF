import csv
import numpy as np
import pandas as pd

df = pd.read_csv('output/all_frames_metadata.csv')
# print(df.head())
print(df.columns)
# print(df.to_string(index=False))

print(df[['active_points_count']])