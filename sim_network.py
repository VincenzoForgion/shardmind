"""Quanto rallenta la rete quando i nodi sono lontani?

Tutti i nodi girano su questo computer, ma ogni collegamento passa da un
intermediario che trattiene i dati per un certo tempo, come farebbe una rete
vera. Il traffico resta cifrato: l'intermediario ritarda byte che non puo'
leggere. Si misura la velocita' di generazione per diversi ritardi.

Uso: python sim_network.py                    (modello piccolo, 4 nodi su processore)
     set SHARDMIND_PROFILE=big & python sim_network.py   (2 nodi su scheda grafica)
"""
import json
import queue
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

from eth_account import Account
from transformers import AutoTokenizer

from shardmind.cluster import RemoteNode, close_everywhere, generate
from shardmind.setup import MODEL_DIR, PROFILE, PROFILE_NAME, SPLIT

MAX_NEW = 40
PROMPT = "Write a short story about a robot who learns to paint."
# Ritardo di sola andata per ogni collegamento, in millisecondi.
SCENARIOS = [(0, "stesso computer"), (2, "Wi-Fi di casa"), (10, "stessa città"),
             (25, "stesso paese"), (50, "Europa"), (100, "altro continente")]


class DelayLink:
    """Inoltra una connessione TCP trattenendo ogni pacchetto per `delay` secondi."""

    def __init__(self, target):
        self.target, self.delay = target, 0.0
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(16)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            try:
                up = socket.create_connection(self.target, timeout=30)
            except OSError:
                conn.close()
                continue
            for s in (conn, up):
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for src, dst in ((conn, up), (up, conn)):
                self._pipe(src, dst)

    def _pipe(self, src, dst):
        pending = queue.Queue()

        def read():
            try:
                while data := src.recv(65536):
                    pending.put((time.monotonic() + self.delay, data))
            except OSError:
                pass
            pending.put(None)

        def write():
            while (item := pending.get()) is not None:
                due, data = item
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                try:
                    dst.sendall(data)
                except OSError:
                    break
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=write, daemon=True).start()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    last = len(SPLIT) - 1
    real = [RemoteNode(name, Account.create(), 9601 + i, s, e, first=(i == 0), last=(i == last))
            for i, (name, s, e) in enumerate(SPLIT)]
    k = len(real)
    hops = 2 * (k - 1)  # per ogni parola: andata lungo la catena e ritorno
    print(f"{PROFILE['label']}, {k} nodi su {PROFILE['device']}. Ogni parola fa {hops} passaggi fra nodi.\n")
    rows = []
    try:
        for n in real:
            n.launch()
        for n in real:
            n.wait_ready(timeout=180)
        links = [DelayLink(("127.0.0.1", n.port)) for n in real]
        # Gli stessi nodi, raggiunti passando dai collegamenti ritardati.
        via = [RemoteNode(n.name, n.account, link.port, n.start, n.end, first=n.first, last=n.last)
               for n, link in zip(real, links)]
        res = generate(tok, eos, via, ids, 8)  # riscaldamento
        close_everywhere(via, res.session)
        # Il tempo di ogni parola e' diviso in lavoro dei nodi (calcolo e firme) e
        # attesa della rete, perche' la velocita' del computer puo' cambiare
        # da una prova all'altra e falserebbe il confronto.
        print(f"{'Collegamento':<18}{'ritardo':>9}{'rete per parola':>17}{'attesa':>8}{'lavoro nodi':>13}"
              f"{'parole/s':>10}{'prima parola':>14}")
        for ms, label in SCENARIOS:
            for link in links:
                link.delay = ms / 1000
            res = generate(tok, eos, via, ids, MAX_NEW)
            close_everywhere(via, res.session)
            steps = res.steps[1:]
            work = statistics.median(sum(n["compute"] + n["receipt"] for n in s["nodes"]) for s in steps) * 1000
            net = statistics.median(s["total"] - sum(n["compute"] + n["receipt"] for n in s["nodes"])
                                    for s in steps) * 1000
            rows.append({"link": label, "delay_ms": ms, "network_ms_per_token": net,
                         "expected_network_ms": hops * ms, "work_ms_per_token": work,
                         "tokens_per_s": res.decode_tps, "ttft_ms": res.ttft * 1000, "tokens": len(res.tokens)})
            print(f"{label:<18}{ms:>6} ms{net:>14.0f} ms{hops * ms:>5} ms{work:>10.0f} ms"
                  f"{res.decode_tps:>10.1f}{res.ttft * 1000:>11.0f} ms")
        for n in via:
            n.stop()
    finally:
        for n in real:
            n.stop()
    print(f"\n'Attesa' = {hops} passaggi x ritardo: quanto dovrebbe costare la rete per ogni parola.")
    Path("results").mkdir(exist_ok=True)
    Path(f"results/sim_network_{PROFILE_NAME}.json").write_text(
        json.dumps({"profile": PROFILE_NAME, "nodes": k, "hops_per_token": hops, "rows": rows}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
