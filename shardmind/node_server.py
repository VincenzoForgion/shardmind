"""Programma di un nodo: carica i propri layer e risponde alle richieste di rete.

Avvio dal coordinatore: python -m shardmind.node_server --name B --port 9102 --start 6 --end 12
La chiave del nodo arriva dalla variabile d'ambiente SHARDMIND_NODE_KEY,
l'indirizzo del coordinatore da SHARDMIND_HUB_ADDRESS.

Ogni connessione e' cifrata e chi chiama deve dimostrare la propria identita'
(vedi secure.py). Il nodo esegue un'operazione solo se chi la chiede ne ha
diritto: il coordinatore per i comandi, il nodo precedente del percorso
firmato per i dati da elaborare.
"""
import argparse
import os
import re
import socket
import socketserver
import threading
import time

import psutil
from eth_account import Account
from eth_utils import keccak

from . import secure, wire
from .model import Stage, apply_memory_cap, best_device, degrade, gpu_peak_mb, tensor_bytes
from .network import Node, receipt_digest
from .setup import DEVICE, DTYPE, MEMORY_CAP_GB, MODEL_DIR

SESSION_TTL = 600  # secondi: le sessioni abbandonate vengono liberate da sole
SESSION_RE = re.compile(r"^[0-9a-f]{64}$")
CONTEST_SELECTOR = "0x" + keccak(text="contest(uint256)")[:4].hex()


class NodeService:
    def __init__(self, name, key, start, end, first=False, last=False, cheat=None, hub_address=None,
                 device=None, memory_cap_gb=None):
        device = device or (best_device() if DEVICE == "auto" else DEVICE)
        self.memory_cap_gb = memory_cap_gb or MEMORY_CAP_GB
        apply_memory_cap(device, self.memory_cap_gb)
        stage = Stage(MODEL_DIR, start, end, first=first, last=last, device=device, dtype=DTYPE)
        if cheat in ("skip-layer", "quant8"):  # bari discreti, per le prove
            degrade(stage, cheat)
        self.node = Node(name, Account.from_key(key), stage, cheat=cheat)
        self.identity = secure.Identity(self.node.account)
        self.hub_address = hub_address  # l'unico che puo' dare comandi a questo nodo
        self.stage = stage
        self.lock = threading.Lock()
        self.sessions = {}  # sessione -> {"step", "inputs", "seen", "next", "upstream"}
        self.contract = None  # indirizzo del contratto, per i nodi che si registrano da soli
        self.contests_signed = 0
        self.refused = 0  # richieste rifiutate perche' non autorizzate

    def sign_contest(self, tx):
        """Un nodo onesto contesta sempre un'accusa. Firma soltanto una
        contestazione diretta al contratto della rete, nient'altro."""
        if (self.contract is None or tx.get("to") != self.contract or tx.get("value", 0) != 0
                or not str(tx.get("data", "")).startswith(CONTEST_SELECTOR)):
            raise wire.ProtocolError("transazione non ammessa: firmo solo contestazioni")
        self.contests_signed += 1
        signed = Account.sign_transaction(tx, self.node.account.key)
        return "0x" + signed.raw_transaction.hex().removeprefix("0x")

    # --- gestione sessioni -------------------------------------------------
    def _drop(self, session):
        state = self.sessions.pop(session, None)
        self.stage.close(session)
        if state and state["next"] is not None:
            try:
                state["next"].close()
            except OSError:
                pass

    def _sweep(self):
        now = time.monotonic()
        for session in [s for s, st in self.sessions.items() if now - st["seen"] > SESSION_TTL]:
            self._drop(session)

    # --- calcolo -----------------------------------------------------------
    def forward(self, session, step, prev, h, route, ticket, upstream):
        """Esegue i propri layer, firma la ricevuta e passa il risultato al
        nodo successivo. Restituisce lo stato finale e le ricevute a valle.
        `upstream` e' chi ha inviato i dati: deve restare lo stesso per tutta
        la sessione."""
        if not SESSION_RE.match(session):
            raise wire.ProtocolError("identificativo di sessione non valido")
        state = self.sessions.get(session)
        if state is None:
            state = self.sessions[session] = {"step": 0, "inputs": [], "outputs": [], "seen": time.monotonic(),
                                              "next": None, "upstream": upstream, "ticket": ticket}
        elif state["upstream"] != upstream:
            raise secure.AuthError("questa sessione appartiene a un altro mittente")
        if step != state["step"]:
            raise wire.ProtocolError(f"passo {step} fuori ordine (atteso {state['step']})")
        out, receipt = self.node.process(session, step, h, prev)
        compute, signing = self.node.last_timing
        state["inputs"].append(h)
        state["outputs"].append(out)  # il revisore puo' chiedere di mostrare cio' che e' stato firmato
        state["step"] += 1
        state["seen"] = time.monotonic()
        timing = {"node": self.node.name, "compute": compute, "receipt": signing, "sent": 0}
        payload = tensor_bytes(out)
        header = wire.tensor_header(out)
        if not route:
            timing["sent"] = len(payload)
            return header, payload, [receipt], [timing]
        if state["next"] is None:
            host, port, address = route[0]
            # Il nodo successivo deve dimostrare di essere proprio quello scelto dal coordinatore.
            state["next"], _ = secure.connect(self.identity, (host, port), expected=address)
        message = {"op": "forward", "session": session, "step": step, "route": route[1:],
                   "prev": receipt_digest(receipt).hex(), **header}
        if step == 0:
            message["ticket"] = state["ticket"]
        wire.send(state["next"], message, payload)
        hdr, final = wire.recv(state["next"])
        if not hdr.get("ok"):
            raise wire.ProtocolError(f"errore a valle: {hdr.get('error')}")
        # Byte inviati da questo nodo: i dati in avanti, piu' il risultato che
        # rimanda indietro al nodo precedente (il primo nodo non lo rimanda).
        timing["sent"] = len(payload) + (0 if self.stage.first else len(final))
        return ({"shape": hdr["shape"], "dtype": hdr["dtype"]}, final,
                [receipt] + hdr["receipts"], [timing] + hdr["timings"])

    def _receive(self, header, payload):
        return wire.to_tensor(header, payload, self.stage.cfg.hidden, self.stage.dtype).to(self.stage.device)

    def generate(self, sock, hdr, peer):
        """Solo primo nodo: trasforma i token in vettori, fa girare la catena
        dei nodi e sceglie il token successivo, inviandolo subito al client."""
        if not self.stage.first:
            raise wire.ProtocolError("questo nodo non e' un punto d'ingresso")
        ids, session = hdr["prompt_ids"], hdr["session"]
        if (not isinstance(ids, list) or not 1 <= len(ids) <= wire.MAX_CONTEXT
                or not all(isinstance(t, int) and 0 <= t < self.stage.cfg.vocab for t in ids)):
            raise wire.ProtocolError("prompt non valido")
        max_new = min(int(hdr["max_new"]), wire.MAX_CONTEXT - len(ids))
        eos, route, ticket = set(hdr["eos"]), hdr["route"], hdr.get("ticket")
        receipts, steps, prev, step_ids = [], [], "0" * 64, ids
        for step in range(max_new):
            t0 = time.perf_counter()
            h = self.stage.embed_tokens(step_ids)
            t1 = time.perf_counter()
            header, final, rs, timings = self.forward(session, step, prev, h, route, ticket, peer)
            t2 = time.perf_counter()
            token, _ = self.stage.pick_token(self._receive(header, final))
            t3 = time.perf_counter()
            timings[0]["compute"] += (t1 - t0) + (t3 - t2)
            receipts += rs
            prev = receipt_digest(rs[-1]).hex()
            steps.append({"total": t3 - t0, "nodes": timings})
            if token in eos:
                break
            wire.send(sock, {"type": "token", "id": token})
            step_ids = [token]
        wire.send(sock, {"type": "done", "receipts": receipts, "steps": steps})

    # --- smistamento delle richieste ----------------------------------------
    def stats(self):
        mem = psutil.Process().memory_info()
        return {"ok": True, "name": self.node.name, "address": self.node.address, "pid": os.getpid(),
                "layers": [self.stage.start, self.stage.end], "params": self.stage.n_params(),
                "rss": mem.rss, "peak": getattr(mem, "peak_wset", mem.rss),
                "device": self.stage.device.type,
                "gpu_peak_mb": gpu_peak_mb() if self.stage.device.type == "cuda" else None,
                "memory_cap_gb": self.memory_cap_gb, "refused": self.refused,
                "open_sessions": len(self.sessions), "open_caches": self.stage.open_sessions()}

    def _only_hub(self, peer):
        if peer != self.hub_address:
            raise secure.AuthError("solo il coordinatore può dare questo comando")

    def dispatch(self, sock, hdr, payload, peer):
        op = hdr.get("op")
        if op == "forward":
            # Dati da elaborare: ammessi solo dal nodo precedente di un percorso
            # firmato dal coordinatore. Nei passi dopo il primo vale il mittente
            # gia' registrato per la sessione.
            known = self.sessions.get(hdr.get("session"))
            if known is None:
                secure.check_ticket(hdr.get("ticket"), self.hub_address, hdr.get("session"),
                                    self.node.address, peer)
            with self.lock:
                self._sweep()
                header, final, receipts, timings = self.forward(
                    hdr["session"], hdr["step"], hdr["prev"], self._receive(hdr, payload), hdr["route"],
                    hdr.get("ticket"), peer)
                wire.send(sock, {"ok": True, **header, "receipts": receipts, "timings": timings}, final)
            return
        self._only_hub(peer)
        if op == "stats":  # sola lettura: risponde anche mentre il nodo sta calcolando
            wire.send(sock, self.stats())
        elif op == "accused":  # qualcuno ha accusato questo nodo: contesta con la propria firma
            wire.send(sock, {"ok": True, "raw_tx": self.sign_contest(hdr["tx"])})
        else:
            with self.lock:
                self._sweep()
                if op == "generate":
                    self.generate(sock, hdr, peer)
                elif op in ("inputs", "outputs"):  # per chi controlla: i dati ricevuti e prodotti in una sessione
                    tensors = self.sessions.get(hdr["session"], {}).get(op, [])
                    for t in tensors:
                        wire.send(sock, {"type": "tensor", **wire.tensor_header(t)}, tensor_bytes(t))
                    wire.send(sock, {"type": "end", "count": len(tensors)})
                elif op == "close":
                    self._drop(hdr["session"])
                    wire.send(sock, {"ok": True})
                else:
                    raise wire.ProtocolError(f"operazione sconosciuta: {op}")


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        service = self.server.service
        try:
            sock, peer = secure.accept(service.identity, self.request)
        except Exception:  # connessione non cifrata, firma sbagliata, tempo scaduto
            service.refused += 1
            return
        while True:
            try:
                hdr, payload = wire.recv(sock)
            except (ConnectionError, OSError, wire.ProtocolError, ValueError):
                return
            try:
                service.dispatch(sock, hdr, payload, peer)
            except Exception as e:  # l'errore torna al chiamante, il nodo resta in piedi
                if isinstance(e, secure.AuthError):
                    service.refused += 1
                else:  # una richiesta non autorizzata non deve poter chiudere sessioni altrui
                    session = hdr.get("session")
                    if isinstance(session, str):
                        with service.lock:
                            service._drop(session)
                try:
                    wire.send(sock, {"ok": False, "type": "error", "error": f"{type(e).__name__}: {e}"})
                except OSError:
                    return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_server(service, port, host="127.0.0.1"):
    """Apre la porta del nodo (0 = una porta libera qualsiasi)."""
    server = Server((host, port), Handler)
    server.service = service
    return server


def _exit_with_parent(parent_pid):
    """Se il programma che ha avviato il nodo sparisce, il nodo si spegne."""
    while psutil.pid_exists(parent_pid):
        time.sleep(2)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--cheat", choices=["lazy", "skip-layer", "quant8"], default=None)
    args = ap.parse_args()
    service = NodeService(args.name, os.environ["SHARDMIND_NODE_KEY"], args.start, args.end,
                          first=args.first, last=args.last, cheat=args.cheat,
                          hub_address=os.environ["SHARDMIND_HUB_ADDRESS"])
    parent = os.environ.get("SHARDMIND_PARENT_PID")
    if parent:
        threading.Thread(target=_exit_with_parent, args=(int(parent),), daemon=True).start()
    with make_server(service, args.port) as server:
        print(f"nodo {args.name} pronto su 127.0.0.1:{args.port}, layer {args.start}-{args.end - 1}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
