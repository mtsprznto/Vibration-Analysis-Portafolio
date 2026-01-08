# Vibration-Analysis-Portafolio\python_ml\features\extract_features.py
import pandas as pd
import numpy as np
from scipy.stats import kurtosis, skew
import glob, os

def compute_features(acc):
    rms = np.sqrt(np.mean(acc**2))
    cf = np.max(np.abs(acc)) / rms
    kurt = kurtosis(acc)
    sk = skew(acc)
    return rms, cf, kurt, sk

rows = []
for file in glob.glob("data/proc/*.csv"):
    df = pd.read_csv(file)
    acc = df['acc'].values
    rms, cf, kurt, sk = compute_features(acc)
    rows.append({
        'File': os.path.basename(file),
        'RMS': rms,
        'CrestFactor': cf,
        'Curtosis': kurt,
        'Skewness': sk
    })

features_df = pd.DataFrame(rows)
features_df.to_csv("data/features/features.csv", index=False)
print(features_df.head())