# Vibration-Analysis-Portafolio\python_ml\train_lstm.py
# Vibration-Analysis-Portafolio/python_ml/train_lstm.py
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import h5py


# 1. Configuración
data_dir = "../data/proc"
window_size = 1024   # tamaño de ventana de muestras
step_size = 512      # solapamiento

X = []
y = []

# 2. Función para mapear etiquetas desde el nombre de archivo
def map_label(fname):
    fname = fname.lower()
    if "healthy" in fname:
        return "Healthy"
    elif "innerrace" in fname:
        return "InnerRace"
    elif "outerrace" in fname:
        return "OuterRace"
    else:
        return "Unknown"


for fname in os.listdir(data_dir):
    if fname.endswith("_proc.mat"):
        with h5py.File(os.path.join(data_dir, fname), "r") as mat:
            # Extraer señal de aceleración
            acc = np.array(mat["proc"]["acc"]).flatten()
            # Extraer tiempo si lo necesitas
            t = np.array(mat["proc"]["t"]).flatten()
            # Frecuencia de muestreo
            fs = np.array(mat["proc"]["fs"]).item()

            label = map_label(fname)

            # Dividir en ventanas
            for start in range(0, len(acc)-window_size, step_size):
                segment = acc[start:start+window_size]
                X.append(segment)
                y.append(label)


# Convertir a arrays
X = np.array(X)
y = np.array(y)

# 4. Codificar etiquetas
le = LabelEncoder()
y_enc = le.fit_transform(y)
y_cat = to_categorical(y_enc)

# 5. Redimensionar X para LSTM [samples, timesteps, features]
X = X.reshape((X.shape[0], X.shape[1], 1))

# 6. Dividir en train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.3, random_state=42, stratify=y_cat)

# 7. Definir modelo LSTM
model = Sequential()
model.add(LSTM(64, input_shape=(window_size,1)))
model.add(Dropout(0.5))
model.add(Dense(32, activation="relu"))
model.add(Dense(y_cat.shape[1], activation="softmax"))

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# 8. Entrenar
history = model.fit(X_train, y_train, epochs=20, batch_size=32,
                    validation_data=(X_test, y_test))

# 9. Evaluar
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Precisión en conjunto de prueba (LSTM): {acc*100:.2f}%")

# 10. Graficar curvas de entrenamiento
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("LSTM Training vs Validation Accuracy")
plt.show()