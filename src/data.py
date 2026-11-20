"""Carga, limpieza, imputación y partición temporal del dataset Beijing PM2.5.

Uso como script (genera los parquet en data/processed/):
    uv run python -m src.data
"""
import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR, RAW_PATH, TARGET
from src.utils import fix_colnames


def cargar_crudo(path=RAW_PATH) -> pd.DataFrame:
    """Lee el CSV original y construye un índice horario `date`.

    El dataset trae 43.824 filas = 5 años completos de horas (2012 es bisiesto),
    así que el índice resultante es regular y sin horas faltantes; los faltantes
    están solo en los valores de PM2.5.
    """
    df = pd.read_csv(path)
    df.columns = fix_colnames(df.columns)
    df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.drop(columns=["no", "year", "month", "day"]).set_index("date")
    return df.asfreq("h")


def longitud_huecos(s: pd.Series) -> pd.Series:
    """Para cada posición faltante, la longitud del hueco al que pertenece (0 si no falta)."""
    falta = s.isna()
    grupo = (falta != falta.shift()).cumsum()
    largo = falta.groupby(grupo).transform("sum")
    return largo.where(falta, 0).astype(int)


def imputar_objetivo(df: pd.DataFrame, max_gap: int = CFG["data"]["max_gap_interp"]) -> pd.DataFrame:
    """Interpola linealmente solo los huecos de PM2.5 de hasta `max_gap` horas.

    No se usa `dropna` porque rompería la regularidad horaria: una ventana de 72
    posiciones dejaría de equivaler a 72 horas reales. Los huecos largos se dejan
    como NaN y las ventanas que los tocan se descartan en `windows.py`.

    Agrega la columna `imputado` (1 si el valor fue interpolado).
    """
    out = df.copy()
    largo = longitud_huecos(out[TARGET])
    corto = (largo > 0) & (largo <= max_gap)
    interpolado = out[TARGET].interpolate(method="time", limit_area="inside")
    out[TARGET] = out[TARGET].where(~corto, interpolado)
    out["imputado"] = (corto & out[TARGET].notna()).astype(int)
    return out


def agregar_dummies_viento(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot de la dirección del viento combinada (cbwd).

    Categorías: NE, NW, SE y cv. `cv` significa 'calm and variable' (viento en
    calma o variable), no una dirección SW.
    """
    out = df.copy()
    dummies = pd.get_dummies(out["cbwd"], prefix="cbwd", dtype=float)
    for cat in ["NE", "NW", "SE", "cv"]:
        out[f"cbwd_{cat}"] = dummies.get(f"cbwd_{cat}", 0.0)
    return out


def agregar_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """Codificación cíclica de la hora del día (periodo 24)."""
    out = df.copy()
    h = out.index.hour
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    return out


def preparar_datos(path=RAW_PATH) -> pd.DataFrame:
    """Pipeline completo de datos: carga -> imputación -> covariables."""
    df = cargar_crudo(path)
    df = imputar_objetivo(df)
    df = agregar_dummies_viento(df)
    df = agregar_calendario(df)
    return df


def particion_temporal(df: pd.DataFrame):
    """Divide por fechas: train <= train_end < val <= val_end < test."""
    train_end = pd.Timestamp(CFG["split"]["train_end"])
    val_end = pd.Timestamp(CFG["split"]["val_end"])
    train = df.loc[:train_end]
    val = df.loc[train_end + pd.Timedelta(hours=1):val_end]
    test = df.loc[val_end + pd.Timedelta(hours=1):]
    return train, val, test


if __name__ == "__main__":
    df = preparar_datos()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "pm25_procesado.parquet")
    for nombre, parte in zip(["train", "val", "test"], particion_temporal(df)):
        print(f"{nombre:5s}: {parte.index.min()} -> {parte.index.max()} | "
              f"{len(parte):6d} h | NaN objetivo: {parte[TARGET].isna().sum()}")
    print(f"Interpolados: {df['imputado'].sum()} | NaN restantes: {df[TARGET].isna().sum()}")
