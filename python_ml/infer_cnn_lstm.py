# Vibration-Analysis-Portafolio/python_ml/infer_cnn_lstm.py
import os
import numpy as np
import h5py
import pandas as pd
from tensorflow.keras.models import load_model
from collections import Counter

# 1. Configuración
model_path = "../models/cnn_lstm.h5"
classes_path = "../models/cnn_lstm_classes.npy"
data_dir = "../data/proc"

window_size = 1024
step_size = 512
normalize_windows = True

# 2. Cargar modelo y clases
model = load_model(model_path)
classes = np.load(classes_path)

# 3. Función para preparar ventanas desde un archivo .mat
def prepare_windows(file_path):
    with h5py.File(file_path, "r") as mat:
        acc = np.array(mat["proc"]["acc"]).flatten()
    segments = []
    for start in range(0, len(acc) - window_size + 1, step_size):
        segment = acc[start:start+window_size].astype(np.float32)
        if normalize_windows:
            m = segment.mean()
            s = segment.std() + 1e-8
            segment = (segment - m) / s
        segments.append(segment)
    X = np.array(segments)
    X = X.reshape((X.shape[0], X.shape[1], 1))  # [samples, timesteps, channels]
    return X

# 4. Iterar sobre todos los archivos en la carpeta
files = [f for f in os.listdir(data_dir) if f.endswith("_proc.mat")]
assert len(files) > 0, "No se encontraron archivos *_proc.mat en la carpeta ../data/proc"

results = []

for fname in files:
    file_path = os.path.join(data_dir, fname)
    X_new = prepare_windows(file_path)
    y_pred_prob = model.predict(X_new, verbose=0)
    y_pred_int = np.argmax(y_pred_prob, axis=1)
    counts = Counter(y_pred_int)
    pred_class = classes[counts.most_common(1)[0][0]]

    results.append({
        "File": fname,
        "PredictedClass": str(pred_class),
        "Distribution": {str(classes[i]): c for i, c in counts.items()}
    })

df = pd.DataFrame(results)
df.to_csv("../reports/inference_results.csv", index=False)
print("Resultados guardados en ../reports/inference_results.csv")
