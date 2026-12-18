"""Test di correttezza: il modello diviso in quattro nodi deve produrre gli
stessi token del modello intero (generazione greedy, FP32, stessa macchina)."""
import gc
import json
import sys
import time
from pathlib import Path

import torch
from eth_account import Account
from transformers import AutoModelForCausalLM, AutoTokenizer

from shardmind.network import Network, Node
from shardmind.setup import MODEL_DIR, SPLIT, load_stages

MAX_NEW = 32
PROMPTS = [
    [{"role": "user", "content": "Spiega in due frasi che cos'è una blockchain."}],
    [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    [{"role": "user", "content": "Write a Python function that returns the factorial of n."}],
    [{"role": "user", "content": "Traduci in inglese: «Il gatto dorme sul divano, perché è stanco.»"}],
    [{"role": "user", "content": "List three prime numbers greater than 10."}],
    [{"role": "user", "content": "日本の首都はどこですか？ Rispondi con emoji 🚀 e una parola."}],
    [{"role": "user", "content": "Mi chiamo Luca."},
     {"role": "assistant", "content": "Piacere di conoscerti, Luca!"},
     {"role": "user", "content": "Come mi chiamo?"}],
    [{"role": "user", "content": "Explain what a hash function is, for a ten-year-old."}],
    [{"role": "user", "content": "Completa: uno, due, tre, quattro,"}],
    [{"role": "user", "content": "Give me a JSON object with keys name and age for Ada, 36."}],
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    encoded = []
    for messages in PROMPTS:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded.append(tok.encode(text, add_special_tokens=False))

    print("1/2 Modello intero (riferimento)...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    reference, ref_logits, t0 = [], [], time.perf_counter()
    with torch.no_grad():
        for ids in encoded:
            x = torch.tensor([ids])
            ref_logits.append(model(x).logits[0, -1].clone())
            out = model.generate(x, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0,
                                 temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
            cut = next((i for i, t in enumerate(out) if t in eos), len(out))
            reference.append(out[:cut])
    ref_time = time.perf_counter() - t0
    del model
    gc.collect()

    print("2/2 Modello diviso in quattro nodi...")
    stages = load_stages()
    nodes = [Node(name, Account.create(), st) for (name, _, _), st in zip(SPLIT, stages)]
    net = Network(tok, nodes)
    rows, matches, t0 = [], 0, time.perf_counter()
    for i, ids in enumerate(encoded):
        # Logits del primo passo, per misurare la distanza numerica dal riferimento.
        h = stages[0].embed_tokens(ids)
        for st in stages:
            h = st.forward("probe", h)
        for st in stages:
            st.close("probe")
        _, logits = stages[0].pick_token(h)
        diff = float((logits - ref_logits[i]).abs().max())
        res = net.generate(ids, max_new_tokens=MAX_NEW)
        ok = res.tokens == reference[i]
        matches += ok
        rows.append({"prompt": PROMPTS[i][-1]["content"], "prompt_tokens": len(ids),
                     "generated": len(res.tokens), "identical": ok, "max_logit_diff": diff,
                     "text": res.text})
        print(f"  [{'OK' if ok else 'DIVERSO'}] {len(res.tokens):2d} token, "
              f"distanza logits {diff:.1e} | {PROMPTS[i][-1]['content'][:50]}")
    split_time = time.perf_counter() - t0
    leftover = sum(st.open_sessions() for st in stages)

    print(f"\nSequenze identiche al modello intero: {matches}/{len(PROMPTS)}")
    print(f"Distanza massima dei logits: {max(r['max_logit_diff'] for r in rows):.1e}")
    print(f"Cache rimaste aperte dopo le sessioni: {leftover}")
    print(f"Tempo: intero {ref_time:.1f}s, diviso {split_time:.1f}s (include firme e doppio calcolo dei logits)")
    Path("results").mkdir(exist_ok=True)
    Path("results/verify.json").write_text(json.dumps(
        {"matches": matches, "total": len(PROMPTS), "leftover_caches": leftover, "cases": rows},
        indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if matches == len(PROMPTS) and leftover == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
