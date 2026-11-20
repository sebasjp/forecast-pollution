"""Ventanas deslizantes multivariadas con salida multi-paso directa.

Generaliza `crear_ventanas` del notebook de referencia:
- cada paso de la ventana es un vector de variables (no un escalar), y
- la salida son los `horizon` valores siguientes del objetivo (no solo 1).

Para un origen t (la última hora observada):
    X = features[t-input_len+1 : t+1]   -> (input_len, n_features)  solo pasado
    Y = objetivo[t+1 : t+horizon+1]     -> (horizon,)               futuro
"""
import numpy as np
import pandas as pd

from src.config import HORIZON, INPUT_LEN


def crear_ventanas(features: np.ndarray, objetivo: np.ndarray, index: pd.DatetimeIndex,
                   inicio, fin, input_len: int = INPUT_LEN, horizon: int = HORIZON,
                   paso: int = 1):
    """Construye las ventanas cuyo horizonte completo cae dentro de [inicio, fin].

    Asignar cada ventana al conjunto donde caen sus OBJETIVOS evita fugas: ningún
    valor de validación/prueba se usa como objetivo de entrenamiento. La entrada sí
    puede venir del periodo anterior (es pasado observado, legítimo al pronosticar).

    Se descartan las ventanas con algún NaN (huecos largos no imputados).

    Devuelve X (N, input_len, F), Y (N, horizon) y los orígenes (N,) como fechas.
    """
    inicio, fin = pd.Timestamp(inicio), pd.Timestamp(fin)
    pos_ini = index.searchsorted(inicio)
    pos_fin = index.searchsorted(fin, side="right") - 1

    # Origen t válido si t+1 >= pos_ini, t+horizon <= pos_fin y t-input_len+1 >= 0
    origenes = np.arange(max(pos_ini - 1, input_len - 1), pos_fin - horizon + 1, paso)

    idx_x = origenes[:, None] + np.arange(-input_len + 1, 1)[None, :]
    idx_y = origenes[:, None] + np.arange(1, horizon + 1)[None, :]
    X = features[idx_x]
    Y = objetivo[idx_y]

    validas = ~(np.isnan(X).any(axis=(1, 2)) | np.isnan(Y).any(axis=1))
    return X[validas], Y[validas], index[origenes[validas]]
