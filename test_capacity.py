"""Un modello che non entra in un nodo solo, ma gira diviso in due.

Ogni nodo ha un tetto di memoria sulla scheda grafica (profilo "big": 2 GB).
1. Un programma solo, con quel tetto, prova a caricare tutto il modello.
2. Due programmi, ciascuno con lo stesso tetto, se lo dividono.
3. Il risultato viene confrontato con il modello intero caricato senza tetto.

Uso: python test_capacity.py
"""
import os
import subprocess
import sys

os.environ["SHARDMIND_PROFILE"] = "big"

import torch
from eth_account import Account

from shardmind.model import ModelConfig, Stage, apply_memory_cap
from shardmind.setup import DEVICE, DTYPE, MEMORY_CAP_GB, MODEL_DIR, PROFILE, SPLIT

MAX_NEW = 64
PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Scrivi una frase sulla città di Roma.",
    "Write a Python function that reverses a string.",
    "What is the capital of Japan? Answer in one word.",
]


def try_whole_model():
    """Eseguito in un programma a parte: tutto il modello sotto il tetto."""
    cfg = ModelConfig(MODEL_DIR)
    apply_memory_cap(DEVICE, MEMORY_CAP_GB)
    try:
        Stage(MODEL_DIR, 0, cfg.layers, first=True, last=True, device=DEVICE, dtype=DTYPE)
    except torch.OutOfMemoryError:
        print(f"MEMORIA INSUFFICIENTE dopo {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return 3
    print(f"caricato: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return 0


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from shardmind.cluster import RemoteNode, audit_remote, close_everywhere, generate

    cfg = ModelConfig(MODEL_DIR)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    weights_gb = (MODEL_DIR / "model.safetensors").stat().st_size / 1e9
    print(f"Modello: {PROFILE['label']}, {cfg.layers} layer, pesi {weights_gb:.2f} GB in FP16")
    print(f"Scheda grafica: {torch.cuda.get_device_name(0)}. Tetto per ogni nodo: {MEMORY_CAP_GB} GB\n")

    print("1. Un nodo solo prova a caricare tutto il modello")
    solo = subprocess.run([sys.executable, __file__, "--whole"], capture_output=True, text=True, encoding="utf-8")
    print("   " + (solo.stdout.strip().splitlines() or ["nessun output"])[-1])
    solo_failed = solo.returncode == 3
    print(f"   -> {'NON CI STA, come previsto' if solo_failed else 'INATTESO: ci sta'}\n")

    print("2. Riferimento: modello intero senza tetto, su questa scheda")
    ids_list = []
    for p in PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids_list.append(tok.encode(text, add_special_tokens=False))
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("cuda").eval()
    reference = []
    with torch.no_grad():
        for ids in ids_list:
            out = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=MAX_NEW, do_sample=False,
                                 repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
            cut = next((i for i, t in enumerate(out) if t in eos), len(out))
            reference.append(out[:cut])
    print(f"   memoria usata: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB\n")
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("3. Due nodi, ciascuno con lo stesso tetto, si dividono il modello")
    last = len(SPLIT) - 1
    nodes = [RemoteNode(name, Account.create(), 9301 + i, s, e, first=(i == 0), last=(i == last))
             for i, (name, s, e) in enumerate(SPLIT)]
    ok = solo_failed
    try:
        for n in nodes:
            n.launch()
        for n in nodes:
            st = n.wait_ready(timeout=180)
            print(f"   nodo {n.name}: layer {n.start}-{n.end - 1}, {st['gpu_peak_mb'] / 1000:.2f} GB"
                  f" su {st['memory_cap_gb']} GB consentiti")
        matches, speeds, audits = 0, [], []
        for i, ids in enumerate(ids_list):
            res = generate(tok, eos, nodes, ids, MAX_NEW)
            try:
                audits.append(audit_remote(res, i % len(nodes), cfg.hidden) is None)
            finally:
                close_everywhere(nodes, res.session)
            same = res.tokens == reference[i]
            matches += same
            speeds.append(res.decode_tps)
            common = next((k for k, (a, b) in enumerate(zip(res.tokens, reference[i])) if a != b),
                          min(len(res.tokens), len(reference[i])))
            print(f"   [{'UGUALE' if same else f'diverge al token {common}'}] {len(res.tokens)} token,"
                  f" {res.decode_tps:.1f} token/s | {PROMPTS[i][:44]}")
            if i == 0:
                print(f"      Risposta: {res.text[:160]}")
        peaks = [n.stats()["gpu_peak_mb"] / 1000 for n in nodes]
        print(f"\n   Picco di memoria per nodo: {', '.join(f'{p:.2f} GB' for p in peaks)} (tetto {MEMORY_CAP_GB} GB)")
        print(f"   Risposte identiche al modello intero: {matches}/{len(PROMPTS)}")
        print(f"   Ricalcoli a campione che combaciano: {sum(audits)}/{len(audits)}")
        print(f"   Velocità mediana: {sorted(speeds)[len(speeds) // 2]:.1f} token/s")
        ok = ok and all(p <= MEMORY_CAP_GB for p in peaks) and all(audits)
    finally:
        for n in nodes:
            n.stop()
    print(f"\nEsito: {'RIUSCITO' if ok else 'DA RIVEDERE'}"
          f" (un nodo solo non regge il modello, due sì{'' if ok else ': controllare i punti sopra'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(try_whole_model() if "--whole" in sys.argv else main())
