"""Hardware diversi danno risultati diversi? E si distinguono da chi bara?

Lo stesso gruppo di layer (6-11 del modello piccolo) viene eseguito sugli
stessi ingressi in modi diversi:
- onesti: processore, scheda grafica, precisioni e impostazioni diverse;
- disonesti: layer saltati o pesi degradati per risparmiare calcolo.
Ogni risultato e' confrontato con il riferimento (processore, FP32).
La misura e' l'errore relativo: quanto dista il risultato dal riferimento,
in proporzione alla sua grandezza. Zero = identico bit per bit.

Uso: python drift_test.py
"""
import json
import statistics
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from shardmind.model import Stage, tensor_hash
from shardmind.setup import PROFILES

MODEL_DIR = PROFILES["small"]["model_dir"]
START, END, LAYERS = 6, 12, 24
STEPS = 24
PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Scrivi una frase sulla città di Roma.",
    "Write a Python function that reverses a string.",
    "List three prime numbers greater than 10.",
    "What is a hash function? Answer briefly.",
    "Traduci in inglese: il gatto dorme sul divano.",
    "Give me a JSON object with keys name and age for Ada, 36.",
    "Describe the sea in one sentence.",
]


def quantize(stage, bits):
    """Simula pesi compressi a pochi bit: meno memoria e calcolo, risultati degradati."""
    levels = 2 ** (bits - 1) - 1
    for block in stage.blocks:
        for name, w in block.items():
            if w.dim() == 2:
                scale = w.abs().max() / levels
                block[name] = (w / scale).round().clamp(-levels, levels) * scale
    return stage


def make(device="cpu", dtype="float32", skip=None, bits=None):
    stage = Stage(MODEL_DIR, START, END, device=device, dtype=dtype)
    if skip is not None:
        for i in sorted(skip, reverse=True):
            stage.blocks.pop(i)
    if bits:
        quantize(stage, bits)
    return stage


def rel_error(out, ref):
    """Errore relativo massimo fra le posizioni di un risultato."""
    out, ref = out.detach().float().cpu(), ref.float()
    return float(((out - ref).norm(dim=-1) / ref.norm(dim=-1)).max())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    gpu = torch.cuda.is_available()
    print(f"Layer {START}-{END - 1} di Qwen2.5-0.5B, {len(PROMPTS)} domande, fino a {STEPS + 1} passi ciascuna.")
    print(f"Scheda grafica: {torch.cuda.get_device_name(0) if gpu else 'assente'}\n")

    # Riferimento su processore in FP32: registra, per ogni passo, l'ingresso
    # e l'uscita dello stadio sotto esame.
    head = Stage(MODEL_DIR, 0, START, first=True)
    target = make()
    tail = Stage(MODEL_DIR, END, LAYERS, last=True)
    sessions = []  # per domanda: lista di (ingresso, uscita di riferimento)
    ref_tokens = []
    for p, prompt in enumerate(PROMPTS):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        ids, steps, tokens = tok.encode(text, add_special_tokens=False), [], []
        for _ in range(STEPS + 1):
            h_in = head.forward(p, head.embed_tokens(ids))
            h_out = target.forward(p, h_in)
            steps.append((h_in, h_out))
            token, _ = head.pick_token(tail.forward(p, h_out))
            if token in eos:
                break
            tokens.append(token)
            ids = [token]
        sessions.append(steps)
        ref_tokens.append(tokens)
        for s in (head, target, tail):
            s.close(p)
    total_steps = sum(len(s) for s in sessions)

    def measure(stage):
        errors, identical = [], 0
        for p, steps in enumerate(sessions):
            for h_in, h_ref in steps:
                out = stage.forward(p, h_in.to(stage.device, stage.dtype))
                errors.append(rel_error(out, h_ref))
                identical += tensor_hash(out.float().cpu()) == tensor_hash(h_ref)
            stage.close(p)
        return {"max": max(errors), "median": statistics.median(errors), "min": min(errors),
                "identical": identical, "steps": len(errors)}

    honest = [("Processore, stessa configurazione (ripetizione)", lambda: make())]
    if gpu:
        honest += [("Scheda grafica, FP32", lambda: make("cuda")),
                   ("Scheda grafica, FP32 con calcolo accelerato TF32", "tf32"),
                   ("Scheda grafica, FP16 (metà precisione)", lambda: make("cuda", "float16"))]
    honest += [("Processore, un solo thread", "one-thread")]
    cheats = [("Salta tutti i layer", lambda: make(skip=range(END - START))),
              ("Salta un layer su sei", lambda: make(skip=[3])),
              ("Salta l'ultimo layer", lambda: make(skip=[END - START - 1])),
              ("Pesi compressi a 8 bit", lambda: make(bits=8)),
              ("Pesi compressi a 4 bit", lambda: make(bits=4))]

    results = {"honest": {}, "cheat": {}}
    print(f"{'Nodo onesto':<52}{'errore massimo':>15}{'tipico':>10}{'identici':>11}")
    for label, build in honest:
        if build == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            r = measure(make("cuda"))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        elif build == "one-thread":
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            r = measure(make())
            torch.set_num_threads(threads)
        else:
            r = measure(build())
        results["honest"][label] = r
        print(f"{label:<52}{r['max']:>15.2e}{r['median']:>10.1e}{r['identical']:>6}/{r['steps']}")

    print(f"\n{'Nodo che bara':<52}{'errore minimo':>15}{'tipico':>10}")
    for label, build in cheats:
        r = measure(build())
        results["cheat"][label] = r
        print(f"{label:<52}{r['min']:>15.2e}{r['median']:>10.1e}")

    worst_honest = max(r["max"] for r in results["honest"].values())
    same_precision = max(r["max"] for k, r in results["honest"].items() if "FP16" not in k)
    best_cheat = min(r["min"] for r in results["cheat"].values())
    print(f"\nErrore massimo di un nodo onesto, stessa precisione: {same_precision:.2e}")
    print(f"Errore massimo di un nodo onesto, anche a metà precisione: {worst_honest:.2e}")
    print(f"Errore minimo di un nodo che bara: {best_cheat:.2e}")
    print(f"Distanza fra i due gruppi: {best_cheat / same_precision:,.0f} volte (stessa precisione),"
          f" {best_cheat / worst_honest:,.1f} volte (precisioni miste)")

    # La differenza fra hardware cambia anche le parole generate?
    flips = None
    if gpu:
        whole = Stage(MODEL_DIR, 0, LAYERS, first=True, last=True, device="cuda")
        flips, compared = 0, 0
        for p, prompt in enumerate(PROMPTS):
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
            ids, tokens = tok.encode(text, add_special_tokens=False), []
            for _ in range(STEPS + 1):
                token, _ = whole.pick_token(whole.forward(p, whole.embed_tokens(ids)))
                if token in eos:
                    break
                tokens.append(token)
                ids = [token]
            whole.close(p)
            compared += 1
            flips += tokens != ref_tokens[p]
        print(f"\nRisposte intere generate su scheda grafica diverse da quelle su processore: {flips}/{compared}")

    results.update(total_steps=total_steps, same_precision_max=same_precision, honest_max=worst_honest,
                   cheat_min=best_cheat, answers_changed_gpu_vs_cpu=flips)
    Path("results").mkdir(exist_ok=True)
    Path("results/drift.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
