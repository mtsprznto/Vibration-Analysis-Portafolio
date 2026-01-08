# python_ml/train_svm.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Cargar el CSV generado en MATLAB
df = pd.read_csv("../data/features/featuresTable.csv")

# 2. Mapear etiquetas desde la columna File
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

df["Label"] = df["File"].apply(map_label)

# 3. Seleccionar features numéricos
X = df[["RMS","CrestFactor","StandardDeviation","Kurtosis"]]
y = df["Label"]

# 4. Dividir en train/test (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# 5. Entrenar SVM
clf = SVC(kernel="rbf", C=10, gamma="scale")
clf.fit(X_train, y_train)

# 6. Validar
y_pred = clf.predict(X_test)

print("Reporte de clasificación:\n", classification_report(y_test, y_pred))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - SVM (Python)")
plt.show()