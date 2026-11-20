"""Ciclo de entrenamiento en PyTorch, adaptado del notebook de referencia.

Cambio principal: en lugar de separar el último 10% de las ventanas como
validación, se usa el conjunto de validación temporal explícito (ene-jun 2014).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def entrenar_modelo(modelo, X_tr, Y_tr, X_val, Y_val, epochs=100, batch_size=128,
                    lr=1e-3, patience=10, nombre="modelo"):
    """Entrena con Adam + MSE y early stopping sobre la pérdida de validación."""
    fijar_semilla()

    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
                        batch_size=batch_size, shuffle=True)
    Y_v = torch.from_numpy(Y_val).to(DEVICE)

    modelo = modelo.to(DEVICE)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    criterio = nn.MSELoss()

    mejor_val, mejores_pesos, sin_mejora = np.inf, None, 0
    historia = {"train": [], "val": []}
    t0 = time.time()

    for epoch in range(epochs):
        # Fase de entrenamiento
        modelo.train()
        perdida_acum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizador.zero_grad()
            perdida = criterio(modelo(xb), yb)
            perdida.backward()
            optimizador.step()
            perdida_acum += perdida.item() * len(xb)
        historia["train"].append(perdida_acum / len(X_tr))

        # Fase de validación (sin gradientes y sin dropout), por lotes para limitar memoria
        pred_val = torch.from_numpy(predecir(modelo, X_val)).to(DEVICE)
        perdida_val = criterio(pred_val, Y_v).item()
        historia["val"].append(perdida_val)

        # Early stopping con recuperación de los mejores pesos
        if perdida_val < mejor_val:
            mejor_val, sin_mejora = perdida_val, 0
            mejores_pesos = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
            if sin_mejora >= patience:
                break

    modelo.load_state_dict(mejores_pesos)
    historia["segundos"] = time.time() - t0
    print(f"{nombre}: {epoch + 1} épocas en {historia['segundos']:.0f} s | "
          f"mejor val_loss = {mejor_val:.5f}")
    return modelo, historia


def predecir(modelo, X, batch_size=1024) -> np.ndarray:
    """Predicciones en escala del modelo (la inversión se hace con el Escalador)."""
    modelo.eval()
    salidas = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
            salidas.append(modelo(xb).cpu().numpy())
    return np.concatenate(salidas)
