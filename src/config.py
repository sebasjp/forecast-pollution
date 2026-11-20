"""Carga de la configuración del proyecto con rutas absolutas.

Las rutas se resuelven respecto a la raíz del repositorio, así que funcionan
igual desde `notebooks/`, desde `src/` o desde la raíz.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(Path(__file__).with_name("config.yaml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

RAW_PATH = ROOT / CFG["data"]["raw_path"]
PROCESSED_DIR = ROOT / CFG["data"]["processed_dir"]
TARGET = CFG["data"]["target"]
SEED = CFG["train"]["seed"]
INPUT_LEN = CFG["windows"]["input_len"]
HORIZON = CFG["windows"]["horizon"]
