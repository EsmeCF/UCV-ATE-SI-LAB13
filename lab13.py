import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ==========================
# Dataset XOR
# ==========================
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

# ==========================
# Crear modelo MLP
# ==========================
modelo = MLPClassifier(
    hidden_layer_sizes=(8,),
    max_iter=2000,
    random_state=1
)

# Entrenar el modelo
modelo.fit(X, y)

# Realizar predicciones
pred = modelo.predict(X)

# Mostrar resultados
print("Predicciones:", pred)
print("Exactitud:", accuracy_score(y, pred))