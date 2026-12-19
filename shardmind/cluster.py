"""Avvio dei nodi come programmi separati e funzioni del client:
generazione attraverso la rete e controllo a campione del lavoro di un nodo.
Tutte le connessioni passano dal canale sicuro (secure.py)."""
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from eth_account import Account

from . import secure, wire
from .model import Stage, best_device, rel_error, tensor_hash
from .network import SessionResult
from .setup import AUDIT_TOLERANCE, DEVICE, DTYPE, MODEL_DIR

ROOT = Path(__file__).parent.parent
LOG_DIR = ROOT / "results" / "logs"

_identity = None


def set_identity(account):
    """Chi parla con i nodi: il coordinatore, con la sua chiave."""
    global _identity
    _identity = secure.Identity(account)
    return _identity


def identity():
    """Se nessuno l'ha impostata (script di prova), si usa una chiave nuova:
    i nodi avviati da qui la riconoscono come loro coordinatore."""
    return _identity or set_identity(Account.create())


class RemoteNode:
    """Un nodo che gira in un programma a parte, raggiungibile via rete."""

    def __init__(self, name, account, port, start, end, first=False, last=False, host="127.0.0.1"):
        self.name, self.account, self.port = name, account, port
        self.address = account.address
        self.start, self.end, self.first, self.last = start, end, first, last
        self.addr = [host, port, self.address]  # dove trovarlo e chi deve rispondere
        self.proc = None
        self.external = False  # True per un nodo avviato da qualcun altro e unitosi alla rete
        self._ctl = None
        self._ctl_lock = threading.Lock()

    def is_up(self):
        if not self.external:
            return self.proc is not None and self.proc.poll() is None
        try:
            return self.stats(timeout=2)["address"] == self.address
        except (OSError, wire.ProtocolError, KeyError):
            return False

    def launch(self, cheat=None):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "shardmind.node_server", "--name", self.name, "--port", str(self.port),
               "--start", str(self.start), "--end", str(self.end)]
        cmd += ["--first"] if self.first else []
        cmd += ["--last"] if self.last else []
        cmd += ["--cheat", cheat] if cheat else []
        env = dict(os.environ, SHARDMIND_NODE_KEY=self.account.key.hex(), PYTHONUTF8="1",
                   SHARDMIND_PARENT_PID=str(os.getpid()), SHARDMIND_HUB_ADDRESS=identity().address)
        self._log = open(LOG_DIR / f"{self.name}.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        return self

    def wait_ready(self, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"il nodo {self.name} si e' fermato: vedi results/logs/{self.name}.log")
            try:
                return self.stats()
            except secure.AuthError:
                raise
            except OSError:
                time.sleep(0.3)
        raise TimeoutError(f"il nodo {self.name} non risponde")

    def connect(self, timeout=wire.TIMEOUT):
        """Nuovo canale cifrato verso il nodo: deve rispondere proprio lui."""
        return secure.connect(identity(), self.addr, expected=self.address, timeout=timeout)[0]

    def _drop_control(self):
        if self._ctl is not None:
            try:
                self._ctl.close()
            except OSError:
                pass
            self._ctl = None

    def request(self, header, payload=b"", timeout=wire.TIMEOUT):
        """Comandi brevi su un canale che resta aperto, per non rifare ogni
        volta la verifica d'identita'."""
        with self._ctl_lock:
            for attempt in (0, 1):
                try:
                    if self._ctl is None:
                        self._ctl = self.connect(timeout)
                    self._ctl.settimeout(timeout)
                    wire.send(self._ctl, header, payload)
                    return wire.recv(self._ctl)
                except secure.AuthError:
                    self._drop_control()
                    raise
                except (OSError, wire.ProtocolError):
                    self._drop_control()
                    if attempt:
                        raise

    def stats(self, timeout=wire.TIMEOUT):
        return self.request({"op": "stats"}, timeout=timeout)[0]

    def close_session(self, session):
        self.request({"op": "close", "session": session})

    def _tensors(self, op, session, hidden):
        tensors = []
        with self.connect() as sock:
            wire.send(sock, {"op": op, "session": session})
            while True:
                hdr, payload = wire.recv(sock)
                if hdr.get("type") != "tensor":
                    return tensors
                tensors.append(wire.to_tensor(hdr, payload, hidden))

    def inputs(self, session, hidden):
        return self._tensors("inputs", session, hidden)

    def outputs(self, session, hidden):
        return self._tensors("outputs", session, hidden)

    def stop(self):
        with self._ctl_lock:
            self._drop_control()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=20)
        if getattr(self, "_log", None):
            self._log.close()


def close_everywhere(route, session):
    for node in route:
        try:
            node.close_session(session)
        except OSError:
            pass  # nodo spento: non ha piu' nulla da liberare


def generate(tok, eos, route, prompt_ids, max_new_tokens, on_text=None):
    """Chiede al primo nodo di generare una risposta attraverso tutta la catena.
    Le cache restano aperte finche' non si chiama close_everywhere, cosi' un
    revisore puo' ancora chiedere gli ingressi di uno stadio."""
    res = SessionResult(secrets.token_hex(32), list(route), len(prompt_ids))
    ticket = secure.make_ticket(identity(), res.session, [n.address for n in route])
    t_start, t_first = time.perf_counter(), None
    try:
        with route[0].connect() as sock:
            wire.send(sock, {"op": "generate", "session": res.session, "prompt_ids": prompt_ids,
                             "max_new": max_new_tokens, "eos": sorted(eos), "ticket": ticket,
                             "route": [n.addr for n in route[1:]]})
            while True:
                hdr, _ = wire.recv(sock)
                if hdr.get("type") == "token":
                    t_first = t_first or time.perf_counter()
                    res.tokens.append(hdr["id"])
                    text = tok.decode(res.tokens, skip_special_tokens=True)
                    if on_text and not text.endswith("\ufffd"):
                        on_text(text[len(res.text):])
                        res.text = text
                elif hdr.get("type") == "done":
                    break
                else:
                    raise RuntimeError(hdr.get("error", "risposta inattesa dal nodo"))
    except (OSError, RuntimeError):
        close_everywhere(route, res.session)
        raise
    t_end = time.perf_counter()
    res.text = tok.decode(res.tokens, skip_special_tokens=True)
    res.receipts, res.steps = hdr["receipts"], hdr["steps"]
    positions = len(prompt_ids) + len(res.steps) - 1
    res.work = [(n.end - n.start) * positions for n in route]
    res.wire_bytes = sum(t["sent"] for s in res.steps for t in s["nodes"])
    res.ttft = (t_first or t_end) - t_start
    if len(res.tokens) > 1:
        res.decode_tps = (len(res.tokens) - 1) / (t_end - t_first)
    return res


def audit_remote(res, stage_idx, hidden, device=None, dtype=None, tolerance=AUDIT_TOLERANCE):
    """Controllo a campione del lavoro di un nodo.

    Il revisore chiede al nodo i dati che ha ricevuto e quelli che ha prodotto.
    1. Devono essere esattamente quelli firmati nelle ricevute: qui il
       confronto e' esatto, perche' sono byte gia' scritti.
    2. Poi ricalcola con la propria copia dei pesi e confronta il risultato
       con quello del nodo entro una tolleranza: hardware diversi non danno
       numeri identici, ma chi bara si allontana molto di piu'.

    Restituisce il primo passo che non supera il controllo, oppure None.
    Lo scarto massimo osservato resta in res.audit_error.
    """
    node, n = res.route[stage_idx], len(res.route)
    inputs = node.inputs(res.session, hidden)
    outputs = node.outputs(res.session, hidden)
    res.audit_error = None
    if len(inputs) != len(res.receipts) // n or len(outputs) != len(inputs):
        return 0
    device = device or (best_device() if DEVICE == "auto" else DEVICE)
    stage = Stage(MODEL_DIR, node.start, node.end, last=node.last, device=device, dtype=dtype or DTYPE)
    worst = 0.0
    try:
        for step, (h_in, h_out) in enumerate(zip(inputs, outputs)):
            receipt = res.receipts[step * n + stage_idx]
            if tensor_hash(h_in) != receipt["in"] or tensor_hash(h_out) != receipt["out"]:
                return step  # il nodo non mostra quello che aveva firmato
            mine = stage.forward("audit", h_in.to(stage.device, stage.dtype))
            worst = max(worst, rel_error(mine, h_out))
            res.audit_error = worst
            if worst > tolerance:
                return step
        return None
    finally:
        del stage
        if device == "cuda":
            import torch
            torch.cuda.empty_cache()
