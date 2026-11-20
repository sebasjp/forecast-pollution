"""Arquitecturas de deep learning, tomadas del notebook de referencia.

Cambios respecto al original (marcados con # CAMBIO):
- `n_features` > 1: cada paso de la ventana trae PM2.5 + covariables.
- `horizon` salidas en lugar de 1: pronóstico directo de las próximas 24 h.
"""
import math

import torch
import torch.nn as nn


class LSTMSerie(nn.Module):
    """Dos capas LSTM apiladas; el último estado oculto resume la ventana."""

    def __init__(self, n_features: int, horizon: int, hidden1: int = 64,
                 hidden2: int = 32, dropout: float = 0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=n_features, hidden_size=hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.salida = nn.Linear(hidden2, horizon)  # CAMBIO: antes Linear(32, 1)

    def forward(self, x):
        # x: (batch, input_len, n_features) -> solo pasado
        out, _ = self.lstm1(x)          # secuencia completa (return_sequences=True)
        out = self.drop1(out)
        _, (h_n, _) = self.lstm2(out)   # solo el último estado oculto h_T
        h = self.drop2(h_n[-1])
        return self.salida(h)           # (batch, horizon)


class CodificacionPosicional(nn.Module):
    """Codificación posicional sinusoidal (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        posicion = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(posicion * div)
        pe[:, 1::2] = torch.cos(posicion * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerSerie(nn.Module):
    """Encoder Transformer; la representación del último paso genera el pronóstico."""

    def __init__(self, n_features: int, horizon: int, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, dim_ff: int = 64, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Linear(n_features, d_model)
        self.pos = CodificacionPosicional(d_model)
        capa = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                          dim_feedforward=dim_ff, dropout=dropout,
                                          batch_first=True)
        self.encoder = nn.TransformerEncoder(capa, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.salida = nn.Linear(d_model, horizon)  # CAMBIO: antes Linear(d_model, 1)

    def forward(self, x):
        z = self.pos(self.embedding(x))  # (batch, input_len, d_model)
        h = self.encoder(z)
        return self.salida(h[:, -1, :])  # (batch, horizon)


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
