# python_ml/train_svm_optimized.py
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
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

# 4. Dividir en Train/Test (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# 5. Optimizar hiperparámetros con GridSearchCV
param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", 0.01, 0.1, 1],
    "kernel": ["rbf"]
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring="accuracy")
grid.fit(X_train, y_train)

print("Mejores parámetros encontrados:", grid.best_params_)

# 6. Entrenar modelo final con los mejores parámetros
best_clf = grid.best_estimator_

# 7. Validar en conjunto de prueba
y_pred = best_clf.predict(X_test)
print("\nReporte de clasificación en Test:\n", classification_report(y_test, y_pred))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred, labels=best_clf.classes_)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_clf.classes_, yticklabels=best_clf.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Optimized SVM (Python)")
plt.show()

# 8. Validación cruzada en todo el dataset
scores = cross_val_score(best_clf, X, y, cv=5)
print("Precisión promedio en validación cruzada (5-fold):", scores.mean())



"""
Qué aporta este script
- GridSearchCV: busca automáticamente los mejores hiperparámetros C y gamma.
- Validación cruzada (5-fold): evalúa el modelo en diferentes particiones, mostrando una métrica más robusta que un único split.
- Reporte de clasificación + matriz de confusión: resultados claros para tu portafolio.

"""