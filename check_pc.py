"""Controlla se questo computer puo' fare da nodo Shardmind.

Va eseguito dopo aver installato PyTorch e prima di scaricare il modello:
dice subito se la scheda grafica e' utilizzabile e quale parte del modello
puo' ospitare. Uso: python check_pc.py
"""
import ctypes
import os
import platform
import sys

from shardmind.setup import PROFILES

# Qwen2.5-1.5B a precisione piena: memoria di un layer e del vocabolario, e margine per nodo.
LAYER_GB, EMBED_GB, OVERHEAD_GB, LAYERS = 0.174, 0.869, 0.25, 28


def ram_gb():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                    ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
    try:
        s = Status()
        s.length = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total / 1024 ** 3, s.free / 1024 ** 3
    except Exception:
        return None, None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("Controllo del computer per Shardmind\n")
    total, free = ram_gb()
    print(f"Sistema: {platform.system()} {platform.release()}, {os.cpu_count()} processori logici")
    if total:
        print(f"Memoria: {total:.0f} GB in tutto, {free:.1f} GB liberi")
    try:
        import torch
    except ImportError:
        print("\nPyTorch non è installato: avvia prima Installa.bat.")
        return 1
    print(f"PyTorch {torch.__version__}")
    profile = PROFILES["mixed"]
    if not torch.cuda.is_available():
        print("\nNessuna scheda grafica NVIDIA utilizzabile: il nodo userà il processore.")
        print("Se il computer ha una scheda NVIDIA, servono driver dalla versione 560 in su.")
        ram_layers = max(0, int(((free or 0) - 1.5 - OVERHEAD_GB) / LAYER_GB))
        print(f"\nModello della rete: {profile['label']}, {LAYERS} layer")
        print(f"Nella memoria libera entrano circa {min(ram_layers, LAYERS)} layer su {LAYERS}.")
        if ram_layers < 1:
            print("Memoria libera insufficiente: chiudi qualche programma e riprova.")
            return 1
        print("\nEsito: questo computer può fare da nodo, sul processore (più lento di una scheda grafica).")
        return 0
    name = torch.cuda.get_device_name(0)
    capability = ".".join(map(str, torch.cuda.get_device_capability(0)))
    free_vram, total_vram = (x / 1024 ** 3 for x in torch.cuda.mem_get_info(0))
    print(f"Scheda grafica: {name}, {total_vram:.1f} GB ({free_vram:.1f} GB liberi), generazione {capability}")
    try:  # una prova vera: gli stessi tipi di calcolo che fa un nodo, a meta' precisione
        x = torch.randn(1, 16, 1536, device="cuda", dtype=torch.float16)
        w = torch.randn(1536, 1536, device="cuda", dtype=torch.float16)
        y = torch.nn.functional.linear(x, w)
        q = y.view(1, 16, 12, 128).transpose(1, 2)
        torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
    except Exception as e:
        print("\nLA SCHEDA NON È SUPPORTATA DA QUESTA VERSIONE DI PYTORCH.")
        print(f"Errore: {type(e).__name__}: {str(e)[:300]}")
        print("Copia questo messaggio: serve per scegliere una versione compatibile.")
        return 1
    print("Calcolo di prova sulla scheda: riuscito\n")
    offer = free_vram - 0.3
    layers = max(0, int((offer - OVERHEAD_GB) / LAYER_GB))
    print(f"Modello della rete: {profile['label']}, {LAYERS} layer")
    print(f"Sulla scheda grafica entrano circa {min(layers, LAYERS)} layer su {LAYERS}.")
    if layers < 1:
        print("\nLa memoria libera della scheda non basta nemmeno per un layer. Chiudi i programmi che usano")
        print("la scheda grafica (browser, giochi, video) e riprova, oppure avvia il nodo sul processore.")
        return 1
    if offer - OVERHEAD_GB < EMBED_GB + LAYER_GB:
        print("Non c'è spazio per il vocabolario: questo computer ospiterà layer intermedi o finali.")
    if free:
        ram_layers = max(0, int((free - 1.5 - OVERHEAD_GB) / LAYER_GB))
        print(f"In alternativa, sul processore entrerebbero circa {min(ram_layers, LAYERS)} layer, ma molto più lenti.")
    print("\nEsito: questo computer può fare da nodo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
