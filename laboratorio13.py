# 1. Importar librerías necesarias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 2. Cargar dataset
# Ajusta el nombre del archivo según el que tengas en tu carpeta
data = pd.read_csv("Laboratorio_UCV_MLP_Bank_M.csv")

print("Primeras filas del dataset:")
print(data.head())

# 3. Procesamiento básico
print("Información del dataset:")
print(data.info())
print("Valores nulos por columna:")
print(data.isnull().sum())

# 4. Ejemplo de análisis exploratorio
data['age'].hist(bins=20)
plt.title("Distribución de edades")
plt.xlabel("Edad")
plt.ylabel("Frecuencia")
plt.show()
