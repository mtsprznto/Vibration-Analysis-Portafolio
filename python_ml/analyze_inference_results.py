# Vibration-Analysis-Portafolio/python_ml/analyze_inference_results.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# 1. Cargar resultados de inferencia
df = pd.read_csv("../reports/inference_results.csv")

# 2. Expandir la columna Distribution (que está como string de diccionario)
df["Distribution"] = df["Distribution"].apply(ast.literal_eval)

# 3. Crear una columna con el conteo de ventanas por clase
expanded_rows = []
for _, row in df.iterrows():
    for cls, count in row["Distribution"].items():
        expanded_rows.append({"File": row["File"], "PredictedClass": row["PredictedClass"], "Class": cls, "Count": count})

expanded_df = pd.DataFrame(expanded_rows)

# 4. Gráfico: número de archivos por clase predicha
plt.figure(figsize=(6,4))
sns.countplot(x="PredictedClass", data=df, hue="PredictedClass", palette="Set2", legend=False)
plt.title("Número de archivos por clase predicha")
plt.xlabel("Clase")
plt.ylabel("Cantidad de archivos")
plt.tight_layout()
plt.show()

# 5. Gráfico: distribución de ventanas por clase (acumulado)
plt.figure(figsize=(6,4))
sns.barplot(x="Class", y="Count", data=expanded_df, estimator=sum, hue="Class", palette="Set1", legend=False)
plt.title("Distribución total de ventanas por clase")
plt.xlabel("Clase")
plt.ylabel("Número de ventanas")
plt.tight_layout()
plt.show()

# 6. Gráfico: heatmap de distribución por archivo
pivot_df = expanded_df.pivot(index="File", columns="Class", values="Count").fillna(0)
plt.figure(figsize=(10,8))
sns.heatmap(pivot_df, annot=False, cmap="Blues")
plt.title("Distribución de ventanas por archivo")
plt.xlabel("Clase")
plt.ylabel("Archivo")
plt.tight_layout()
plt.show()