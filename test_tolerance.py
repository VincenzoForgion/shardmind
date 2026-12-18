"""Controlli con tolleranza: i nodi onesti passano anche se il revisore usa un
hardware diverso, i bari vengono scoperti anche quando barano poco.

I quattro nodi girano su processore in FP32. Il revisore ricalcola su
processore, su scheda grafica e su scheda grafica a meta' precisione.

Uso: python test_tolerance.py
"""
import sys

import torch
from eth_account import Account
from transformers import AutoTokenizer

from shardmind.cluster import RemoteNode, audit_remote, close_everywhere, generate
from shardmind.model import ModelConfig
from shardmind.setup import AUDIT_TOLERANCE, MODEL_DIR, SPLIT

MAX_NEW = 20
PROMPT = "Explain in two sentences why the sky is blue."
checks = []


def check(label, ok):
    checks.append(bool(ok))
    print(f"  [{'OK' if ok else 'FALLITO'}] {label}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    cfg = ModelConfig(MODEL_DIR)
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    auditors = [("processore FP32", "cpu", "float32")]
    if torch.cuda.is_available():
        auditors += [("scheda grafica FP32", "cuda", "float32"), ("scheda grafica FP16", "cuda", "float16")]
    last = len(SPLIT) - 1
    nodes = [RemoteNode(name, Account.create(), 9501 + i, s, e, first=(i == 0), last=(i == last))
             for i, (name, s, e) in enumerate(SPLIT)]
    print(f"Tolleranza: scarto massimo {AUDIT_TOLERANCE:.0%}. Nodi su processore in FP32.\n")
    try:
        for n in nodes:
            n.launch()
        for n in nodes:
            n.wait_ready()

        print("1. Tutti onesti: nessuno deve essere accusato, qualunque hardware usi il revisore")
        res = generate(tok, eos, nodes, ids, MAX_NEW)
        worst_honest = worst_mixed = 0.0
        for label, device, dtype in auditors:
            errors = []
            for stage in range(len(nodes)):
                bad = audit_remote(res, stage, cfg.hidden, device=device, dtype=dtype)
                errors.append(res.audit_error)
                if bad is not None:
                    break
            if dtype == "float32":  # stessa precisione dei nodi: e' la regola della rete
                worst_honest = max(worst_honest, max(errors))
            else:
                worst_mixed = max(worst_mixed, max(errors))
            check(f"revisore su {label}: i quattro nodi passano (scarto massimo {max(errors):.1e})",
                  bad is None and len(errors) == len(nodes))
        close_everywhere(nodes, res.session)

        print("2. Il nodo C bara in tre modi: il revisore usa un hardware diverso dal suo")
        device, dtype = auditors[min(1, len(auditors) - 1)][1:]  # altro hardware, stessa precisione
        best_cheat = 1.0
        for mode, label in [("lazy", "salta tutti i propri layer"), ("skip-layer", "salta un layer su sei"),
                            ("quant8", "usa pesi compressi a 8 bit")]:
            nodes[2].stop()
            nodes[2].launch(cheat=mode).wait_ready()
            res = generate(tok, eos, nodes, ids, MAX_NEW)
            bad = audit_remote(res, 2, cfg.hidden, device=device, dtype=dtype)
            caught_error = res.audit_error
            best_cheat = min(best_cheat, caught_error)
            check(f"C {label}: scoperto al passo {bad} (scarto {caught_error:.1e})", bad is not None)
            # D riceve dati sbagliati da C ma li elabora onestamente: non deve pagare lui.
            bad_d = audit_remote(res, 3, cfg.hidden, device=device, dtype=dtype)
            check(f"   D, che lavora onestamente sui dati sbagliati di C, non viene accusato"
                  f" (scarto {res.audit_error:.1e})", bad_d is None)
            close_everywhere(nodes, res.session)

        print(f"\nScarto massimo di un nodo onesto, revisore alla stessa precisione: {worst_honest:.1e}")
        print(f"Scarto minimo di un nodo che bara: {best_cheat:.1e}")
        print(f"La tolleranza ({AUDIT_TOLERANCE:.0e}) sta {AUDIT_TOLERANCE / max(worst_honest, 1e-12):,.0f} volte sopra"
              f" il primo e {best_cheat / AUDIT_TOLERANCE:.0f} volte sotto il secondo.")
        if worst_mixed:
            print(f"Attenzione: con un revisore a precisione diversa lo scarto onesto sale a {worst_mixed:.1e},"
                  f" solo {AUDIT_TOLERANCE / worst_mixed:.1f} volte sotto il limite.")
            print("Per questo la regola è che il revisore usi la stessa precisione dei nodi.")
    finally:
        for n in nodes:
            n.stop()
    print(f"Controlli superati: {sum(checks)}/{len(checks)}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
