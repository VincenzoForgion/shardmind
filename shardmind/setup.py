"""Configurazioni della rete: quale modello, come sono divisi i layer, su quale
dispositivo gira ogni nodo. Si sceglie con la variabile SHARDMIND_PROFILE."""
import os
from pathlib import Path

MODELS = Path(__file__).parent.parent / "models"

PROFILES = {
    # Modello piccolo su processore, quattro nodi avviati dal coordinatore.
    "small": {
        "label": "Qwen2.5-0.5B-Instruct",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_dir": MODELS / "qwen2.5-0.5b-instruct",
        "split": [("A", 0, 6), ("B", 6, 12), ("C", 12, 18), ("D", 18, 24)],
        "device": "cpu", "devices": ["cpu"], "dtype": "float32", "memory_cap_gb": None,
    },
    # Modello tre volte piu' grande, solo schede grafiche a meta' precisione.
    # Il tetto di 2 GB per nodo simula computer piccoli: nessuno potrebbe
    # caricarlo da solo.
    "big": {
        "label": "Qwen2.5-1.5B-Instruct",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_dir": MODELS / "qwen2.5-1.5b-instruct",
        "split": [("A", 0, 12), ("B", 12, 28)],
        "device": "cuda", "devices": ["cuda"], "dtype": "float16", "memory_cap_gb": 2.0,
    },
    # Lo stesso modello a precisione piena, aperto a nodi su scheda grafica e
    # su processore. La precisione e' una sola per tutta la rete, cosi' i
    # controlli a tolleranza restano affidabili fra hardware diversi.
    "mixed": {
        "label": "Qwen2.5-1.5B-Instruct",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_dir": MODELS / "qwen2.5-1.5b-instruct",
        "split": None,  # decisa dal coordinatore in base ai nodi che si presentano
        "device": "auto", "devices": ["cuda", "cpu"], "dtype": "float32", "memory_cap_gb": None,
    },
}

# Tolleranza dei controlli: scarto relativo massimo ammesso fra il lavoro di
# un nodo e il ricalcolo del revisore. Hardware diversi non danno risultati
# identici, quindi il confronto esatto accuserebbe i nodi onesti.
# Misure su questo computer (drift_test.py, test_tolerance.py): a parita' di
# precisione un nodo onesto resta sotto 0,001, mentre chi bara parte da 0,064.
# REGOLA: il revisore usa la stessa precisione dei nodi (quella del profilo).
# Con precisioni diverse lo scarto onesto arriva a 0,0075, troppo vicino al
# limite. Il valore va rivisto quando ci saranno misure su altre schede grafiche.
AUDIT_TOLERANCE = 0.01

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
