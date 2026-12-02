import numpy as np

# ---------------------------------------------------------
# 1. Inicialização e ativações
# ---------------------------------------------------------
def inicializar_pesos(n_entrada, n_oculta, n_saida, seed=42):
    rng = np.random.default_rng(seed)
    # He initialization para ReLU
    W1 = rng.normal(0, np.sqrt(2 / n_entrada), (n_entrada, n_oculta))
    b1 = np.zeros((1, n_oculta))
    W2 = rng.normal(0, np.sqrt(2 / n_oculta), (n_oculta, n_saida))
    b2 = np.zeros((1, n_saida))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    # subtrai o máximo por linha para estabilidade numérica
    z_estavel = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(z_estavel)
    return exp / np.sum(exp, axis=1, keepdims=True)

# ---------------------------------------------------------
# 2. Forward pass
# ---------------------------------------------------------
def forward(X, params):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = relu(Z1)
    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = softmax(Z2)
    cache = {"X": X, "Z1": Z1, "A1": A1, "A2": A2}
    return A2, cache

# ---------------------------------------------------------
# 3. Função de perda (entropia cruzada categórica)
# ---------------------------------------------------------
def cross_entropy(y_true_onehot, y_pred):
    eps = 1e-12
    return -np.mean(np.sum(y_true_onehot * np.log(y_pred + eps), axis=1))

# ---------------------------------------------------------
# 4. Backpropagation
# ---------------------------------------------------------
def backward(y_true_onehot, cache, params):
    X, A1, A2 = cache["X"], cache["A1"], cache["A2"]
    m = X.shape[0]

    # Gradiente na saída (softmax + cross-entropy simplifica para isso)
    dZ2 = (A2 - y_true_onehot) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Gradiente na camada oculta
    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * (cache["Z1"] > 0)          # derivada da ReLU
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

# ---------------------------------------------------------
# 5. Loop de treino com early stopping
# ---------------------------------------------------------
def treinar(X_treino, y_treino, X_val, y_val,
            n_oculta=16, epocas=500, lr=0.01, paciencia=30, seed=42):
    n_entrada = X_treino.shape[1]
    n_saida = 3
    params = inicializar_pesos(n_entrada, n_oculta, n_saida, seed)

    # one-hot dos rótulos
    y_treino_oh = np.eye(n_saida)[y_treino]
    y_val_oh    = np.eye(n_saida)[y_val]

    melhor_perda_val = np.inf
    sem_melhora = 0
    historico = {"perda_treino": [], "perda_val": []}

    for epoca in range(epocas):
        # forward
        y_pred, cache = forward(X_treino, params)
        perda = cross_entropy(y_treino_oh, y_pred)

        # backward + atualização (gradiente descendente simples)
        grads = backward(y_treino_oh, cache, params)
        for k in params:
            params[k] -= lr * grads[k]

        # validação
        y_val_pred, _ = forward(X_val, params)
        perda_val = cross_entropy(y_val_oh, y_val_pred)

        historico["perda_treino"].append(perda)
        historico["perda_val"].append(perda_val)

        # early stopping
        if perda_val < melhor_perda_val - 1e-4:
            melhor_perda_val = perda_val
            sem_melhora = 0
            melhores_params = {k: v.copy() for k, v in params.items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break

    return melhores_params, historico

# ---------------------------------------------------------
# 6. Predição
# ---------------------------------------------------------
def prever(X, params):
    y_pred, _ = forward(X, params)
    return np.argmax(y_pred, axis=1)

# ---------------------------------------------------------
# 7. Mapeamento código → nome do perfil
# ---------------------------------------------------------
