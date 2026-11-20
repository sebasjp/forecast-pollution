"""Baselines, métricas y gráficas de evaluación.

Todas las métricas se calculan en la escala original (µg/m³).

Métricas elegidas:
- MAE: error medio en µg/m³, fácil de interpretar; métrica principal.
- RMSE: penaliza más los errores grandes, que ocurren en los episodios de
  contaminación alta (los más relevantes para salud pública).
- MASE: MAE relativo al naive estacional de 24 h en entrenamiento; < 1 indica
  que el modelo supera esa referencia. Es adimensional y robusto a ceros.
Se descarta el MAPE: hay horas con PM2.5 = 0 (división por cero) y cientos
de valores <= 5 µg/m³ que harían explotar el porcentaje.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estilo: cada entidad conserva su color en todas las gráficas.
# ---------------------------------------------------------------------------
COLORES = {
    "Real": "#0b0b0b",
    "LSTM": "#2a78d6",
    "Transformer": "#eb6834",
    "LSTM solo PM2.5": "#1baf7a",
    "Persistencia": "#898781",
    "Naive estacional 24h": "#c3c2b7",
}
ESTILO_LINEA = {"Persistencia": "--", "Naive estacional 24h": ":"}


def configurar_estilo():
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#0b0b0b",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "xtick.color": "#898781",
        "ytick.color": "#898781",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.5,
    })


# ---------------------------------------------------------------------------
# Valores reales y baselines
# ---------------------------------------------------------------------------
def objetivo_real(serie: pd.Series, origenes: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    """Matriz (N, horizon) con los valores reales y_{t+1..t+horizon} en µg/m³."""
    pos = serie.index.get_indexer(origenes)
    return serie.to_numpy()[pos[:, None] + np.arange(1, horizon + 1)[None, :]]



def baselines(serie: pd.Series, origenes: pd.DatetimeIndex, horizon: int) -> dict:
    """Pronósticos de referencia para cada origen t (última hora observada).

    - Persistencia: repite y_t en las `horizon` horas.
    - Naive estacional 24h: y_{t+h} = y_{t+h-24} (el mismo horario del día anterior).
    """
    pos = serie.index.get_indexer(origenes)
    y = serie.to_numpy()
    persist = np.repeat(y[pos][:, None], horizon, axis=1)
    idx_est = pos[:, None] + np.arange(1, horizon + 1)[None, :] - 24
    return {"Persistencia": persist, "Naive estacional 24h": y[idx_est]}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def escala_mase(serie_train: pd.Series, m: int = 24) -> float:
    """Denominador del MASE: MAE del naive estacional (m=24) dentro de train."""
    return float(np.nanmean(np.abs(serie_train - serie_train.shift(m))))


def metricas(y_true: np.ndarray, y_pred: np.ndarray, escala: float) -> dict:
    err = y_pred - y_true
    mae = np.mean(np.abs(err))
    return {"MAE": mae, "RMSE": np.sqrt(np.mean(err ** 2)), "MASE": mae / escala}


def tabla_metricas(y_true: np.ndarray, preds: dict, escala: float) -> pd.DataFrame:
    filas = [{"Modelo": n, **metricas(y_true, p, escala)} for n, p in preds.items()]
    return pd.DataFrame(filas).set_index("Modelo").sort_values("MAE").round(3)


def mae_por_horizonte(y_true: np.ndarray, preds: dict) -> pd.DataFrame:
    """MAE para cada paso h = 1..horizon (columnas = modelos)."""
    datos = {n: np.mean(np.abs(p - y_true), axis=0) for n, p in preds.items()}
    return pd.DataFrame(datos, index=pd.RangeIndex(1, y_true.shape[1] + 1, name="h"))


# Categorías del índice de calidad del aire de China para PM2.5 (µg/m³, 24 h)
NIVELES = [0, 35, 75, 115, 150, 250, np.inf]
ETIQUETAS = ["Excelente\n0-35", "Bueno\n35-75", "Leve\n75-115",
             "Moderado\n115-150", "Severo\n150-250", "Muy severo\n>250"]


def mae_por_nivel(y_true: np.ndarray, preds: dict) -> pd.DataFrame:
    """MAE según el nivel real de contaminación (todas las horas del horizonte)."""
    nivel = pd.cut(y_true.ravel(), NIVELES, labels=ETIQUETAS, right=False)
    datos = {n: pd.Series(np.abs(p - y_true).ravel()).groupby(nivel, observed=False).mean()
             for n, p in preds.items()}
    out = pd.DataFrame(datos)
    out.insert(0, "n_horas", pd.Series(nivel).value_counts().reindex(ETIQUETAS).to_numpy())
    return out


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def _linea(ax, x, y, nombre, **kw):
    ax.plot(x, y, color=COLORES.get(nombre, None), linestyle=ESTILO_LINEA.get(nombre, "-"),
            label=nombre, **kw)


def grafico_horizonte_fijo(origenes, y_true, preds: dict, h: int, inicio, fin, ax=None):
    """Serie real vs. pronóstico hecho h horas antes, en un tramo de fechas."""
    ax = ax or plt.subplots(figsize=(13, 3.5))[1]
    fechas = origenes + pd.Timedelta(hours=h)
    m = (fechas >= pd.Timestamp(inicio)) & (fechas <= pd.Timestamp(fin))
    _linea(ax, fechas[m], y_true[m, h - 1], "Real", linewidth=2)
    for nombre, p in preds.items():
        _linea(ax, fechas[m], p[m, h - 1], nombre)
    ax.set_title(f"Real vs. pronóstico a {h} h")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.legend(ncol=len(preds) + 1, loc="upper left")
    return ax


def grafico_ejemplo(serie: pd.Series, origenes, preds: dict, origen, input_len: int, ax=None):
    """Una ventana concreta: historia de entrada + 24 h reales + pronósticos."""
    ax = ax or plt.subplots(figsize=(10, 3.5))[1]
    i = origenes.get_loc(pd.Timestamp(origen))
    horizon = next(iter(preds.values())).shape[1]
    t0 = pd.Timestamp(origen)
    hist = serie.loc[t0 - pd.Timedelta(hours=input_len - 1):t0]
    fut = serie.loc[t0 + pd.Timedelta(hours=1):t0 + pd.Timedelta(hours=horizon)]
    ax.plot(hist.index, hist.values, color="#898781", linewidth=1.2, label="Entrada (72 h)")
    _linea(ax, fut.index, fut.values, "Real", linewidth=2)
    for nombre, p in preds.items():
        _linea(ax, fut.index, p[i], nombre)
    ax.axvline(t0, color="#c3c2b7", linewidth=1)
    ax.set_title(f"Pronóstico desde {t0:%Y-%m-%d %H:%M}")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b\n%Hh"))
    ax.legend(loc="upper left")
    return ax


def grafico_por_horizonte(df_h: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    for nombre in df_h.columns:
        _linea(ax, df_h.index, df_h[nombre], nombre, marker="o", markersize=3)
    ax.set_title("MAE según el paso del horizonte")
    ax.set_xlabel("Horas hacia adelante (h)")
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.legend()
    return ax


def grafico_perdidas(historias: dict, ax=None):
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    for nombre, h in historias.items():
        ax.plot(h["train"], color=COLORES[nombre], label=f"{nombre} train")
        ax.plot(h["val"], color=COLORES[nombre], linestyle="--", label=f"{nombre} val")
    ax.set_yscale("log")
    ax.set_title("Curvas de pérdida (MSE escalado)")
    ax.set_xlabel("Época")
    ax.legend(ncol=2)
    return ax
