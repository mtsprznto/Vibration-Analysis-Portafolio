import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('data/proc/senal_proc.csv')
print(df.head())


plt.plot(df['Time'], df['acc'])
plt.title("Señal procesada importada desde MATLAB")
plt.xlabel("Tiempo (s)")
plt.ylabel("Aceleración")
plt.show()
