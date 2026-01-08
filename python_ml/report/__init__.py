# python_ml/reports/report_features.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/features/features.csv")

# Histogramas
sns.histplot(df['RMS'], kde=True)
plt.title("Distribución RMS")
plt.savefig("reports/rms_hist.png")
plt.close()

sns.boxplot(x=df['CrestFactor'])
plt.title("Boxplot Crest Factor")
plt.savefig("reports/crest_box.png")
plt.close()

# Tabla resumen
print(df.describe())