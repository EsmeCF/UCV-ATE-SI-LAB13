# 1. Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# 2. Cargar dataset
# Crear dataset ficticio con 1000 registros
np.random.seed(42)
X = np.random.rand(1000, 10)   # 10 variables de entrada
y = np.random.randint(0, 2, 1000)  # variable objetivo binaria (0 o 1)

# Convertir a DataFrame
data = pd.DataFrame(X, columns=[f"var{i}" for i in range(1, 11)])
data["y"] = y

print(data.head())

# 3. Preprocesamiento
# Convertir variables categóricas en numéricas
data = pd.get_dummies(data, drop_first=True)

# Separar variables predictoras y objetivo
X = data.drop("y", axis=1)   # 'y' es la columna objetivo
y = data["y"]

# Normalizar datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convertir la variable objetivo a categórica (si es clasificación)
y_cat = to_categorical(y)

# 4. Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_cat, test_size=0.3, random_state=42)

# 5. Definir modelo de red neuronal
model = Sequential()
model.add(Dense(16, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(y_cat.shape[1], activation='softmax'))  # salida según clases

# 6. Compilar modelo
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 7. Entrenar modelo
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# 8. Evaluar modelo
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Exactitud del modelo: {accuracy:.2f}")

# 9. Graficar curva de aprendizaje
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Curva de aprendizaje')
plt.xlabel('Épocas')
plt.ylabel('Exactitud')
plt.legend()
plt.show()

