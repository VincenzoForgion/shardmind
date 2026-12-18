"""Configurazioni della rete: quale modello, come sono divisi i layer, su quale
dispositivo gira ogni nodo. Si sceglie con la variabile SHARDMIND_PROFILE."""
import os
from pathlib import Path

MODELS = Path(__file__).parent.parent / "models"

PROFILES = {
    # Modello piccolo su CPU, quattro nodi avviati dal coordinatore.
    "small": {
        "label": "Qwen2.5-0.5B-Instruct",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_dir": MODELS / "qwen2.5-0.5b-instruct",
        "split": [("A", 0, 6), ("B", 6, 12), ("C", 12, 18), ("D", 18, 24)],
        "device": "cpu", "dtype": "float32", "memory_cap_gb": None,
    },
    # Modello tre volte piu' grande su scheda grafica, due nodi con un tetto di
    # memoria ciascuno: nessuno dei due potrebbe caricarlo da solo.
    "big": {
        "label": "Qwen2.5-1.5B-Instruct",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_dir": MODELS / "qwen2.5-1.5b-instruct",
        "split": [("A", 0, 12), ("B", 12, 28)],
        "device": "cuda", "dtype": "float16", "memory_cap_gb": 2.0,
    },
}

PROFILE_NAME = os.environ.get("SHARDMIND_PROFILE", "small")
PROFILE = PROFILES[PROFILE_NAME]
MODEL_DIR = PROFILE["model_dir"]
SPLIT = PROFILE["split"]
DEVICE = PROFILE["device"]
DTYPE = PROFILE["dtype"]
MEMORY_CAP_GB = PROFILE["memory_cap_gb"]


def load_stages():
    from .model import Stage
    last = len(SPLIT) - 1
    return [Stage(MODEL_DIR, start, end, first=(i == 0), last=(i == last), device=DEVICE, dtype=DTYPE)
            for i, (_, start, end) in enumerate(SPLIT)]
