"""Demo Shardmind in rete: ogni nodo e' un programma separato e i nodi si
parlano via TCP (per ora tutti su questo computer).

Uso: python demo_net.py [--seed N] [--runs N]
"""
import argparse
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shardmind.cluster import RemoteNode, audit_remote, close_everywhere, generate
from shardmind.ledger import Ledger
from shardmind.model import WEIGHTS_FILE, ModelConfig, file_hash
from shardmind.network import check_receipts
from shardmind.setup import MODEL_DIR, SPLIT

MAX_NEW = 48
BASE_PORT = 9101
MAX_CHEAT_SESSIONS = 12
BENCH_PROMPT = "Write a short story about a robot who learns to paint."
SHORT_PROMPTS = [
    "What is 2 + 2? Answer briefly.",
    "Name one planet of the solar system.",
    "Qual è la capitale d'Italia? Rispondi in breve.",
    "Say hello in three languages.",
]


def title(text):
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}", flush=True)


def encode(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def whole_model(ids, eos, runs):
    """Riferimento: il modello intero in un solo programma, stesso computer."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    ttft, tps, tokens = [], [], []
    with torch.no_grad():
        for run in range(runs + 1):  # la prima esecuzione serve solo a scaldare
            tokens, past = [], None
            t0 = time.perf_counter()
            for step in range(MAX_NEW):
                x = torch.tensor([ids if step == 0 else [tokens[-1]]])
                out = model(x, past_key_values=past, use_cache=True)
                past = out.past_key_values
                token = int(out.logits[0, -1].argmax())
                if step == 0:
                    t_first = time.perf_counter()
                if token in eos:
                    break
                tokens.append(token)
            if run > 0:
                ttft.append(t_first - t0)
                tps.append((len(tokens) - 1) / (time.perf_counter() - t_first))
    del model
    gc.collect()
    return tokens, statistics.median(ttft), statistics.median(tps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    cfg = ModelConfig(MODEL_DIR)
    bench_ids = encode(tok, BENCH_PROMPT)
    started = []

    title("0. RIFERIMENTO: IL MODELLO INTERO IN UN SOLO PROGRAMMA")
    ref_tokens, ref_ttft, ref_tps = whole_model(bench_ids, eos, args.runs)
    print(f"Primo token dopo {ref_ttft * 1000:.0f} ms | poi {ref_tps:.1f} token/s (mediana di {args.runs} prove)")

    try:
        title("1. QUATTRO PROGRAMMI SEPARATI, UNO PER NODO")
        ledger = Ledger(file_hash(MODEL_DIR / WEIGHTS_FILE), cfg.layers)
        accounts = ledger.accounts[1:]
        last = len(SPLIT) - 1
        nodes = [RemoteNode(name, accounts[i], BASE_PORT + i, s, e, first=(i == 0), last=(i == last))
                 for i, (name, s, e) in enumerate(SPLIT)]
        validator = accounts[len(SPLIT)]       # revisore: ricalcola a campione con una copia dei pesi
        spare_account = accounts[len(SPLIT) + 1]
        names = {n.address: n.name for n in nodes}
        for n in nodes:
            started.append(n.launch())
        print(f"Smart contract: {ledger.contract.address}\n")
        print(f"{'Nodo':<5}{'Indirizzo di rete':<19}{'PID':>7}  {'Layer':<8}{'Memoria del programma':>22}")
        total_mem = 0
        for n in nodes:
            st = n.wait_ready()
            ledger.register_node(n.name, n.address, n.start, n.end)
            total_mem += st["rss"]
            print(f"{n.name:<5}{'127.0.0.1:' + str(n.port):<19}{st['pid']:>7}  {f'{n.start}-{n.end - 1}':<8}"
                  f"{st['rss'] / 1e6:>19.0f} MB")
        ledger.register_node("V", validator.address, 0, cfg.layers)
        print(f"\nMemoria totale dei quattro programmi: {total_mem / 1e6:.0f} MB")

        burned = []

        def session(route, prompt_ids, prompt=None, stream=True, audit=True):
            show = bool(prompt) and stream
            if show:
                print(f"Domanda: {prompt}")
                print("Risposta: ", end="", flush=True)
            res = generate(tok, eos, route, prompt_ids, MAX_NEW,
                           on_text=(lambda s: print(s, end="", flush=True)) if show else None)
            if show:
                print()
            stage = bad_step = None
            try:
                problem = check_receipts(res)
                ledger.add_session(res)
                tx = ledger.flush()
                if audit:
                    stage = rng.randrange(len(route))
                    bad_step = audit_remote(res, stage, cfg.hidden)
                    verdict = "TUTTO OK"
                    if bad_step is not None:
                        accusation = ledger.accuse(res.session, stage, validator.address)
                        ledger.mine(ledger.challenge_blocks + 1)  # il baro non contesta
                        burned.append(ledger.node_state(route[stage].address)["credits"])
                        ledger.finalize(accusation)
                        verdict = f"NON COMBACIA dal passo {bad_step}: accusa {accusation} confermata"
                    print(f"  {len(res.receipts)} ricevute firmate ({'valide' if problem is None else problem}),"
                          f" impronta nel blocco {tx.blockNumber} | il revisore ricalcola {route[stage].name}"
                          f" -> {verdict}")
            finally:
                close_everywhere(route, res.session)
            return res, stage, bad_step

        title("2. UNA DOMANDA ATTRAVERSO LA RETE")
        honest, _, honest_bad = session(nodes, bench_ids, BENCH_PROMPT)
        same_as_whole = honest.tokens == ref_tokens
        print(f"  Stessi token del modello intero: {'sì' if same_as_whole else 'NO'}")

        title("3. QUANTO COSTA LA RETE")
        runs = [session(nodes, bench_ids, audit=False)[0] for _ in range(args.runs)]
        decode = [s for r in runs for s in r.steps[1:]]
        ms = lambda xs: statistics.median(xs) * 1000
        total = ms([s["total"] for s in decode])
        compute = ms([sum(t["compute"] for t in s["nodes"]) for s in decode])
        signing = ms([sum(t["receipt"] for t in s["nodes"]) for s in decode])
        net_ttft = statistics.median([r.ttft for r in runs])
        net_tps = statistics.median([r.decode_tps for r in runs])
        step_bytes = statistics.median([sum(t["sent"] for t in s["nodes"]) for s in decode])
        prefill_bytes = sum(t["sent"] for t in runs[0].steps[0]["nodes"])
        print(f"{'':<34}{'Modello intero':>16}{'Quattro nodi':>16}")
        print(f"{'Primo token (ms)':<34}{ref_ttft * 1000:>16.0f}{net_ttft * 1000:>16.0f}")
        print(f"{'Velocità dopo il primo (token/s)':<34}{ref_tps:>16.1f}{net_tps:>16.1f}")
        print(f"\nTempo per ogni token generato dai quattro nodi: {total:.1f} ms, di cui")
        print(f"  calcolo dei layer:            {compute:6.1f} ms ({compute / total:.0%})")
        print(f"  impronte e firme (ricevute):  {signing:6.1f} ms ({signing / total:.0%})")
        print(f"  rete e passaggi fra programmi:{total - compute - signing:6.1f} ms ({(total - compute - signing) / total:.0%})")
        print(f"Dati scambiati: {prefill_bytes / 1024:.0f} KiB per leggere la domanda ({len(bench_ids)} token),"
              f" poi {step_bytes / 1024:.1f} KiB per ogni token.")

        title("4. IL NODO C INSTALLA UNA VERSIONE TRUCCATA")
        print("C viene riavviato con un programma che salta i propri layer ma continua a firmare.\n")
        nodes[2].stop()
        nodes[2].launch(cheat="lazy").wait_ready()
        caught_at = None
        for i in range(MAX_CHEAT_SESSIONS):
            print(f"- Sessione truccata {i + 1}")
            prompt = SHORT_PROMPTS[i % len(SHORT_PROMPTS)]
            res, stage, bad_step = session(nodes, encode(tok, prompt), prompt)
            if bad_step is not None:
                caught_at = i + 1
                break
        c_state = ledger.node_state(nodes[2].address)
        if caught_at:
            print(f"\nC scoperto alla sessione {caught_at}: crediti {burned[-1]} -> {c_state['credits']},"
                  f" escluso dalla rete: {'sì' if c_state['jailed'] else 'no'}.")
        else:
            print(f"\nC non è stato scoperto in {MAX_CHEAT_SESSIONS} sessioni.")

        title("5. LA RETE SI RIPARA")
        nodes[2].stop()
        c2 = RemoteNode("C2", spare_account, BASE_PORT + len(SPLIT), nodes[2].start, nodes[2].end)
        started.append(c2.launch())
        c2.wait_ready()
        ledger.register_node(c2.name, c2.address, c2.start, c2.end)
        route = [nodes[0], nodes[1], c2, nodes[3]]
        print("Un nuovo nodo C2 prende il posto di C.\n")
        repaired, _, _ = session(route, bench_ids, BENCH_PROMPT)
        repaired_ok = repaired.tokens == ref_tokens
        print(f"  Stessi token del modello intero: {'sì' if repaired_ok else 'NO'}")

        title("6. UN NODO SI SPEGNE A METÀ RISPOSTA")
        seen = []

        def kill_d_after_five(piece):
            seen.append(piece)
            print(piece, end="", flush=True)
            if len(seen) == 5:
                nodes[3].stop()

        print("Risposta: ", end="", flush=True)
        t0 = time.perf_counter()
        try:
            generate(tok, eos, route, bench_ids, MAX_NEW, on_text=kill_d_after_five)
            crash_error = None
        except (OSError, RuntimeError) as e:
            crash_error = str(e)
        print(f"\n  D spento dopo 5 token. Errore esplicito dopo {time.perf_counter() - t0:.1f} s: {crash_error}")
        leftovers = sum(n.stats()["open_caches"] for n in route[:3])
        print(f"  Cache rimaste aperte sugli altri nodi: {leftovers}")
        nodes[3].launch().wait_ready()
        print("  D riavviato. Nuova richiesta:")
        recovered, _, _ = session(route, bench_ids, BENCH_PROMPT, stream=False)
        recovered_ok = recovered.tokens == ref_tokens
        print(f"  Risposta completa e identica al modello intero: {'sì' if recovered_ok else 'NO'}")

        title("7. STATO FINALE SULLA BLOCKCHAIN")
        print(f"{'Nodo':<6}{'Crediti':>9}  Stato")
        credits = {}
        for name, address in [(n.name, n.address) for n in nodes] + [("C2", c2.address), ("V", validator.address)]:
            s = ledger.node_state(address)
            credits[name] = s["credits"]
            print(f"{name:<6}{s['credits']:>9}  {'ESCLUSO' if s['jailed'] else 'attivo'}")
        open_caches = sum(n.stats()["open_caches"] for n in route)
        print(f"\nBlocchi: {ledger.block_number()} | gas totale: {sum(e['gas'] for e in ledger.log):,}"
              f" | cache ancora aperte sui nodi: {open_caches}")

        ok = (same_as_whole and honest_bad is None and caught_at is not None and repaired_ok
              and crash_error is not None and leftovers == 0 and recovered_ok and open_caches == 0)
        Path("results").mkdir(exist_ok=True)
        Path("results/demo_net.json").write_text(json.dumps({
            "seed": args.seed, "runs": args.runs, "prompt": BENCH_PROMPT, "prompt_tokens": len(bench_ids),
            "max_new_tokens": MAX_NEW,
            "whole": {"ttft_ms": ref_ttft * 1000, "decode_tokens_per_s": ref_tps},
            "four_processes": {"ttft_ms": net_ttft * 1000, "decode_tokens_per_s": net_tps,
                               "per_token_ms": {"total": total, "compute": compute, "receipts": signing,
                                                "network_and_other": total - compute - signing},
                               "bytes_prefill": prefill_bytes, "bytes_per_token": step_bytes,
                               "memory_bytes": total_mem},
            "same_tokens_as_whole": same_as_whole, "cheater_caught_at_session": caught_at,
            "repaired_matches_whole": repaired_ok, "crash_error": crash_error,
            "caches_left_after_crash": leftovers, "recovered_matches_whole": recovered_ok,
            "credits": credits, "chain": ledger.log,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nRisultati salvati in results/demo_net.json. Esito complessivo: {'RIUSCITO' if ok else 'DA RIVEDERE'}")
        return 0 if ok else 1
    finally:
        for n in started:
            n.stop()


if __name__ == "__main__":
    sys.exit(main())
