# Vibration-Analysis-Portafolio/python_ml/train_cnn_lstm.py
import os
import numpy as np
import h5py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# 1. Configuración y reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

data_dir = "../data/proc"
window_size = 1024    # tamaño de ventana
step_size = 512       # solapamiento
normalize_windows = True  # z-score por ventana
epochs = 30
batch_size = 64

X = []
y = []

# 2. Mapeo de etiquetas desde el nombre de archivo
def map_label(fname: str) -> str:
    f = fname.lower()
    if "healthy" in f:
        return "Healthy"
    elif "innerrace" in f:
        return "InnerRace"
    elif "outerrace" in f:
        return "OuterRace"
    return "Unknown"

# 3. Cargar señales y crear ventanas
files = [f for f in os.listdir(data_dir) if f.endswith("_proc.mat")]
assert len(files) > 0, "No se encontraron archivos *_proc.mat en ../data/proc"

for fname in files:
    with h5py.File(os.path.join(data_dir, fname), "r") as mat:
        acc = np.array(mat["proc"]["acc"]).flatten()
        label = map_label(fname)
        # Ventaneo con solapamiento
        for start in range(0, len(acc) - window_size + 1, step_size):
            segment = acc[start:start + window_size].astype(np.float32)
            if normalize_windows:
                m = segment.mean()
                s = segment.std() + 1e-8
                segment = (segment - m) / s
            X.append(segment)
            y.append(label)

X = np.array(X)
y = np.array(y)

# 4. Codificar etiquetas y preparar tensores
le = LabelEncoder()
y_int = le.fit_transform(y)
num_classes = len(le.classes_)

# Stratify requiere etiquetas enteras
X_train, X_test, y_train_int, y_test_int = train_test_split(
    X, y_int, test_size=0.3, random_state=42, stratify=y_int
)

# One-hot para entrenamiento con categorical_crossentropy
y_train = to_categorical(y_train_int, num_classes=num_classes)
y_test = to_categorical(y_test_int, num_classes=num_classes)

# Añadir canal para Conv1D/LSTM: [samples, timesteps, channels]
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test  = X_test.reshape((X_test.shape[0],  X_test.shape[1],  1))

# 5. Definir modelo CNN-LSTM
model = Sequential([
    Conv1D(64, kernel_size=7, activation="relu", padding="same", input_shape=(window_size, 1)),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(128, kernel_size=5, activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),

    Conv1D(128, kernel_size=3, activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    LSTM(64, return_sequences=False),
    Dropout(0.5),

    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 6. Entrenamiento
history = model.fit(
    X_train, y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(X_test, y_test),
    verbose=1
)

# 7. Evaluación y métricas
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Precisión en conjunto de prueba (CNN-LSTM): {acc*100:.2f}%")

# Predicciones y reporte
y_pred_prob = model.predict(X_test)
y_pred_int = np.argmax(y_pred_prob, axis=1)

print("\nReporte de clasificación (CNN-LSTM):")
print(classification_report(y_test_int, y_pred_int, target_names=le.classes_))

# Matriz de confusión
cm = confusion_matrix(y_test_int, y_pred_int)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - CNN-LSTM")
plt.tight_layout()
plt.show()

# 8. Curvas de entrenamiento
plt.figure(figsize=(6,4))
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("CNN-LSTM Accuracy (Train vs Val)")
plt.tight_layout()
plt.show()

# 9. Guardar modelo y clases
os.makedirs("../models", exist_ok=True)
model.save("../models/cnn_lstm.h5")
np.save("../models/cnn_lstm_classes.npy", le.classes_)
print("Modelo guardado en ../models/cnn_lstm.h5")