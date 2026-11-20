"""Transformación y escalado de variables.

El escalador se ajusta SOLO con el periodo de entrenamiento (igual que en el
notebook de referencia) para no filtrar información de validación/prueba.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import CFG, TARGET


def columnas_entrada(con_covariables: bool = True) -> list[str]:
    """Columnas que entran a la red. El objetivo siempre va primero."""
    cols = [TARGET]
    if con_covariables:
        cols += CFG["features"]["past_covariates"]
    cols += CFG["features"]["calendar"]
    return cols


class Escalador:
    """log1p en columnas de cola pesada + MinMax por columna.

    Se guarda el MinMax del objetivo por separado para poder invertir las
    predicciones a µg/m³.
    """

    def __init__(self, columnas: list[str], log_cols=None):
        self.columnas = columnas
        self.log_cols = [c for c in (log_cols or CFG["features"]["log_cols"]) if c in columnas]
        self.scaler = MinMaxScaler()

    def _log(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.columnas].copy()
        for c in self.log_cols:
            out[c] = np.log1p(out[c])
        return out

    def fit(self, df_train: pd.DataFrame):
        # MinMaxScaler ignora los NaN al ajustar
        self.scaler.fit(self._log(df_train))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._log(df)).astype(np.float32)

    def invertir_objetivo(self, y_sc: np.ndarray) -> np.ndarray:
        """Escala [0,1] (y log) -> µg/m³. Acepta arreglos de cualquier forma."""
        i = self.columnas.index(TARGET)
        y = y_sc * self.scaler.data_range_[i] + self.scaler.data_min_[i]
        return np.expm1(y) if TARGET in self.log_cols else y
