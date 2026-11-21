# Forecast Pollution: PM2.5 en Beijing

Pronóstico horario de la concentración de PM2.5 en Beijing con deep learning
(**LSTM** y **Transformer**), desarrollado como el Proyecto 2 del curso de Procesamiento de Datos Secuenciales.

![](https://github.com/sebasjp/forecast-pollution/blob/master/img.jpg)

## Problema

Con las **últimas 72 horas** de PM2.5 y meteorología (punto de rocío, temperatura,
presión, viento), pronosticar el PM2.5 de las **próximas 24 horas**, hora a hora.

- **Datos:** [Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) (UCI), horario, 2010–2014.
- **Partición temporal:** train 2010–2013 · validación ene–jun 2014 · prueba jul–dic 2014.
- **Métricas:** MAE, RMSE y MASE (el MAPE no se usa porque la serie tiene valores en cero).
- **Baselines:** persistencia y naive estacional de 24 h.

## Resultados

Prueba jul–dic 2014 (4.393 ventanas), en µg/m³. Entrenamiento en CPU, hasta 100 épocas con early stopping.

| Modelo | MAE | RMSE | MASE | Entrenamiento |
|---|---|---|---|---|
| Transformer | **44,5** | 69,8 | **0,641** | 58 épocas · 51 min |
| LSTM | 44,6 | **69,1** | 0,642 | 57 épocas · 10 min |
| LSTM solo PM2.5 (control) | 46,3 | 71,4 | 0,666 | 79 épocas · 16 min |
| Persistencia | 48,2 | 76,7 | 0,694 | — |
| Naive estacional 24 h | 66,3 | 97,6 | 0,955 | — |

- Ambos modelos superan a la persistencia (≈ 7,5 % menos MAE, ≈ 10 % menos RMSE); la ventaja crece con el horizonte (≈ 13 % en h = 24), pero en h = 1 la persistencia sigue siendo mejor.
- LSTM y Transformer quedan empatados en precisión; se recomienda la **LSTM** por menor RMSE, mejor desempeño entre 6 y 18 h y 5 veces menos tiempo de entrenamiento.
- Limitación principal: ambos modelos subestiman los episodios severos (> 150 µg/m³), donde la persistencia los supera.

El análisis completo está en la sección 5 del notebook.

## Estructura

```
data/raw/                 CSV original
data/processed/           generado por src.data (ignorado en git)
src/
  config.yaml             todas las decisiones: ventanas, split, hiperparámetros
  config.py               carga de configuración y rutas
  data.py                 carga, imputación de huecos cortos, covariables, split
  features.py             log1p + MinMax ajustado solo en train
  windows.py              ventanas multivariadas (N, 72, F) -> (N, 24)
  models.py               LSTMSerie y TransformerSerie
  training.py             ciclo de entrenamiento con early stopping
  evaluation.py           baselines, métricas y gráficas
notebooks/
  proyecto2-pronostico-pm25.ipynb   entrega del proyecto
  referencia/                       notebook de referencia del curso
```

## Cómo ejecutar

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # crea .venv con las dependencias
uv run python -m src.data                 # (opcional) genera data/processed/
# abrir el notebook en VS Code y elegir el kernel de .venv
# (para Jupyter Lab: uv add --dev jupyterlab && uv run jupyter lab)
```

En el notebook, `EPOCAS = 3` sirve para una prueba rápida del flujo completo.
Para los resultados finales usa `EPOCAS = CFG["train"]["epochs"]`.
