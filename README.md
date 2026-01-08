# Vibration Analysis Portafolio

## Descripción General

Este portafolio demuestra un flujo completo de diagnóstico de fallas en rodamientos utilizando tanto Machine Learning clásico como Deep Learning moderno. El proyecto integra MATLAB y Python en un pipeline reproducible que va desde el preprocesamiento de señales hasta la inferencia masiva y análisis visual de resultados.

## Estructura del Proyecto

~~~
Vibration-Analysis-Portafolio/
│
├── matlab_scripts/          # Scripts de preprocesamiento y extracción de features
├── data/
│   ├── raw/                 # Señales originales del dataset CWRU
│   ├── proc/                # Señales procesadas en formato .mat (v7.3)
│   └── features/            # Features extraídos en CSV
├── python_ml/
│   ├── train_svm_optimized.py   # Entrenamiento SVM con GridSearchCV
│   ├── train_lstm.py            # Modelo LSTM sobre señales crudas
│   ├── train_cnn_lstm.py        # Modelo CNN-LSTM híbrido
│   ├── infer_cnn_lstm.py        # Inferencia masiva sobre proc/*.mat
│   └── analyze_inference_results.py # Visualización de resultados
├── models/                 # Modelos entrenados (.h5 / .keras) y clases
├── reports/                # Resultados de inferencia en CSV y gráficos
└── README.md               # Documentación del proyecto
~~~

## Flujo de Trabajo

### 1. Preprocesamiento en MATLAB

- Se cargan las señales crudas del dataset CWRU.
- Se aplican filtros y normalización.
- Se exportan archivos .mat en formato v7.3 (*_proc.mat).
- Se generan features clásicos (RMS, Kurtosis, Crest Factor, Std) en CSV (featuresTable.csv).

### 2. Machine Learning Clásico (SVM)

- Script: train_svm_optimized.py.
- Se entrenan modelos SVM con features extraídos.
- Optimización de hiperparámetros con GridSearchCV.
- Precisión alcanzada: ~91 %.
- Evidencia: matriz de confusión y reporte de clasificación

### 3. Deep Learning (LSTM)

- Script: train_lstm.py.
- Entrenamiento sobre ventanas de señal cruda.
- Modelo LSTM simple con capas recurrentes.
- Precisión alcanzada: ~44 % (limitaciones del LSTM puro).
- Evidencia: curva de entrenamiento y validación.

### 4. Deep Learning Avanzado (CNN-LSTM)
- Script: `train_cnn_lstm.py`.
- Arquitectura híbrida: Conv1D + LSTM.
- Conv1D extrae patrones locales, LSTM captura dependencias temporales.
- Precisión alcanzada: ~99.7 %.
- Evidencia: matriz de confusión, reporte de clasificación y curvas de entrenamiento.

### 5. Inferencia Masiva
- Script: infer_cnn_lstm.py.
- Clasificación automática de todos los archivos proc/*.mat.
- Exportación de resultados a reports/inference_results.csv.
- Cada archivo incluye clase mayoritaria y distribución de ventanas.

### 6. Análisis de Resultados
- Script: analyze_inference_results.py.
- Lectura del CSV y generación de gráficos:
    - Conteo de archivos por clase predicha.
    - Distribución total de ventanas por clase.
    - Heatmap de distribución por archivo.
- Evidencia visual clara para el portafolio.

![imagen1](./assets/image1.png)

![imagen2](./assets/image2.png)

![imagen3](./assets/image3.png)



## Comparativa de Modelos

![alt text](./assets/comparativa_modelos.png)

## Conclusiones

- El pipeline demuestra dominio en preprocesamiento de señales, ML clásico y DL moderno.
- La CNN-LSTM híbrida es la arquitectura más robusta para diagnóstico de vibraciones.
- El proyecto incluye inferencias masivas y análisis visual, mostrando capacidad de despliegue y documentación profesional.
- Este portafolio es evidencia clara de experiencia en automatización, reproducibilidad y profesionalización de flujos de trabajo

