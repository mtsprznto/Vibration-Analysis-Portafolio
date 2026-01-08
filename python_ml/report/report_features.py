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

sns.pairplot(df[['RMS','CrestFactor','Curtosis','Skewness']])
plt.suptitle("Matriz de dispersión de features", y=1.02)
plt.savefig("reports/features_pairplot.png")
plt.close()

# Correlación entre features
corr = df[['RMS','CrestFactor','Curtosis','Skewness']].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Matriz de correlación de features")
plt.savefig("reports/features_corr.png")
plt.close()


df.describe().to_csv("reports/features_summary.csv")



# Tabla resumen
print(df.describe())