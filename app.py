"""Interfaccia web locale di Shardmind.

Avvia i quattro nodi come programmi separati, la blockchain locale e una
pagina su http://127.0.0.1:8800 da cui fare domande al modello e vedere
nodi, crediti e blocchi. Uso: python app.py
"""
import os
import sys

# Il profilo va scelto prima di caricare il resto: python app.py --profile big --wait-for-nodes
if "--profile" in sys.argv:
    os.environ["SHARDMIND_PROFILE"] = sys.argv[sys.argv.index("--profile") + 1]
WAIT_FOR_NODES = "--wait-for-nodes" in sys.argv
LAN = "--lan" in sys.argv  # accetta nodi da altri computer della rete locale

import json
import random
import socket
import socketserver
import statistics
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

from shardmind import cluster, secure, wire
from shardmind.cluster import RemoteNode, audit_remote, close_everywhere, generate
from shardmind.ledger import Ledger
from shardmind.model import WEIGHTS_FILE, ModelConfig, file_hash
from shardmind.network import check_receipts
from shardmind.setup import AUDIT_TOLERANCE, MEMORY_CAP_GB, MODEL_DIR, PROFILE, PROFILE_NAME, SPLIT

HOST, PORT = "127.0.0.1", 8800  # la pagina resta visibile solo da questo computer
CONTROL_PORT = 8801             # porta, cifrata, da cui entrano i nodi esterni


def lan_address():
    """L'indirizzo di questo computer sulla rete locale."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # nessun dato viene inviato
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"
NODE_BASE_PORT = 9201
MAX_NEW = 160
MAX_PROMPT_TOKENS = 1200
BATCH_SIZE = 5
UI_FILE = Path(__file__).parent / "ui" / "index.html"


class Busy(Exception):
    pass


class Incomplete(Exception):
    pass


class Hub:
    """Il coordinatore: conosce i nodi, instrada le domande, controlla a
    campione e scrive sulla blockchain."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.eos = {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.cfg = ModelConfig(MODEL_DIR)
        self.model_hash = file_hash(MODEL_DIR / WEIGHTS_FILE)
        self.ledger = Ledger(self.model_hash, self.cfg.layers)
        # Il coordinatore parla con i nodi usando la chiave con cui ha pubblicato il contratto.
        self.identity = cluster.set_identity(self.ledger.accounts[0])
        self.invite = f"{self.identity.address}@{lan_address() if LAN else '127.0.0.1'}:{CONTROL_PORT}"
        self.join_lock = threading.Lock()
        self.reserved = {}  # indirizzo -> (posto, quando): nodi esterni che stanno entrando
        self.feed = deque(maxlen=80)
        self.busy = threading.Lock()
        self.names = {}       # indirizzo -> nome
        self.cheating = set()  # nomi dei nodi con il programma truccato
        self.all_nodes = []
        self._accounts = iter(self.ledger.accounts[1:])
        self._next_port = NODE_BASE_PORT
        self._generation = {}  # lettera -> quante volte e' stato sostituito
        self._liars = 0
        self.sessions = 0
        self.last = None
        self.say("Contratto pubblicato", receipt_log=self.ledger.log[-1])
        self.validator = next(self._accounts)
        self.names[self.validator.address] = "il revisore"
        self.note(self.ledger.register_node("revisore", self.validator.address, 0, self.cfg.layers),
                  "Il revisore si registra")
        last = len(SPLIT) - 1
        if WAIT_FOR_NODES:
            # Nessun nodo avviato da qui: i posti si riempiono quando qualcuno
            # avvia il programma del nodo e chiede di entrare.
            self.route = [None] * len(SPLIT)
            self.say(f"La rete è vuota: servono {len(SPLIT)} nodi per far girare {PROFILE['label']}", "net")
            return
        self.route = [self._make_node(name, s, e, i == 0, i == last) for i, (name, s, e) in enumerate(SPLIT)]
        for node in self.route:
            node.launch()
        for node in self.route:
            self._enroll(node)

    # --- registro degli eventi ----------------------------------------------
    def say(self, text, kind="chain", receipt_log=None):
        entry = {"text": text, "kind": kind, "block": None, "gas": None}
        if receipt_log:
            entry.update(block=receipt_log["block"], gas=receipt_log["gas"])
        self.feed.appendleft(entry)

    def note(self, receipt, text, kind="chain"):
        self.say(text, kind, {"block": receipt.blockNumber, "gas": receipt.gasUsed})

    # --- nodi --------------------------------------------------------------
    def _make_node(self, name, start, end, first, last):
        node = RemoteNode(name, next(self._accounts), self._next_port, start, end, first=first, last=last)
        self._next_port += 1
        self.names[node.address] = name
        self.all_nodes.append(node)
        return node

    def _enroll(self, node):
        node.wait_ready()
        self.note(self.ledger.register_node(node.name, node.address, node.start, node.end),
                  f"Il nodo {node.name} si registra con i layer {node.start}–{node.end - 1}")

    def _find(self, name):
        for node in self.route:
            if node is not None and node.name == name:
                if node.external:
                    raise ValueError("Questo nodo è gestito da chi lo ha avviato, non da qui.")
                return node
        raise KeyError(name)

    def _require_complete(self):
        missing = [f"{s}–{e - 1}" for (_, s, e), node in zip(SPLIT, self.route) if node is None]
        if missing:
            raise Incomplete(f"La rete è incompleta: nessun nodo ospita i layer {', '.join(missing)}."
                             f" Avvia un altro nodo con \"Avvia nodo.bat\".")

    # --- nodi esterni che chiedono di entrare ---------------------------------
    def join(self, address):
        with self.join_lock:
            chain = self.ledger.node_state(address)
            if chain["jailed"]:
                raise ValueError("Questo nodo è stato escluso dalla rete.")
            now = time.monotonic()
            self.reserved = {a: r for a, r in self.reserved.items() if now - r[1] < 300}
            for i, node in enumerate(self.route):  # un nodo esterno spento lascia libero il posto
                if node is not None and node.external and not node.is_up():
                    self.say(f"{node.name} non risponde più: il suo posto è libero", "net")
                    self.route[i] = None
            taken = {r[0] for a, r in self.reserved.items() if a != address}
            free = [i for i, node in enumerate(self.route) if node is None and i not in taken]
            if chain["registered"]:  # torna un nodo già noto: può riprendere solo i suoi layer
                free = [i for i in free if tuple(SPLIT[i][1:]) == tuple(chain["layers"])]
            if not free:
                raise ValueError("La rete è già completa: per ora non servono altri nodi.")
            slot = free[0]
            self.reserved[address] = (slot, now)
            name, start, end = SPLIT[slot]
            tx = None if chain["registered"] else self.ledger.prepare_registration(address, start, end)
            return {"name": name, "start": start, "end": end, "first": slot == 0,
                    "last": slot == len(SPLIT) - 1, "profile": PROFILE_NAME, "model": PROFILE["label"],
                    "model_hash": self.model_hash, "contract": self.ledger.contract.address, "tx": tx}

    def ready(self, address, host, port, raw_tx):
        with self.join_lock:
            if address not in self.reserved:
                raise ValueError("Richiesta scaduta: riavvia il programma del nodo.")
            slot = self.reserved[address][0]
            name, start, end = SPLIT[slot]
            if raw_tx:
                self.ledger.relay(raw_tx, f"registrazione di {name}")
                self.say(f"Un nuovo nodo si registra con la propria chiave: {name}, layer {start}–{end - 1}",
                         "chain", self.ledger.log[-1])
            chain = self.ledger.node_state(address)
            if not chain["registered"] or tuple(chain["layers"]) != (start, end) or chain["jailed"]:
                raise ValueError("La registrazione sulla blockchain non corrisponde ai layer assegnati.")
            node = RemoteNode(name, SimpleNamespace(address=address), int(port), start, end,
                              first=slot == 0, last=slot == len(SPLIT) - 1, host=host)
            node.external = True
            stats = node.stats(timeout=10)
            if stats["address"] != address or stats["layers"] != [start, end]:
                raise ValueError("Il nodo in ascolto non corrisponde a quello registrato.")
            del self.reserved[address]
            self.names[address] = name
            self.route[slot] = node
            missing = sum(n is None for n in self.route)
            self.say(f"{name} è entrato nella rete. " + (f"Mancano ancora {missing} nodi" if missing > 1 else
                     "Manca ancora un nodo" if missing else "La rete è completa: il modello può rispondere"), "net")

    def node_action(self, name, action):
        if not self.busy.acquire(blocking=False):
            raise Busy()
        try:
            node = self._find(name)
            if action in ("cheat", "honest"):
                node.stop()
                node.launch(cheat="lazy" if action == "cheat" else None).wait_ready()
                (self.cheating.add if action == "cheat" else self.cheating.discard)(name)
                self.say(f"{name} ha installato un programma truccato: salta i propri layer ma continua a firmare"
                         if action == "cheat" else f"{name} è tornato al programma onesto", "net")
            elif action == "stop":
                node.stop()
                self.say(f"{name} si è spento", "net")
            elif action == "start":
                if node.proc is None or node.proc.poll() is not None:
                    node.launch(cheat="lazy" if name in self.cheating else None).wait_ready()
                    self.say(f"{name} è di nuovo acceso", "net")
            else:
                raise ValueError(action)
        finally:
            self.busy.release()

    def _replace(self, stage):
        old = self.route[stage]
        if old.external:
            self.route[stage] = None
            self.say(f"Il posto di {old.name} è libero: serve un nuovo nodo", "net")
            return
        old.stop()
        letter = SPLIT[stage][0]
        self._generation[letter] = self._generation.get(letter, 1) + 1
        new = self._make_node(f"{letter}{self._generation[letter]}", old.start, old.end, old.first, old.last)
        new.launch()
        self._enroll(new)
        self.cheating.discard(old.name)
        self.route[stage] = new
        self.say(f"{new.name} prende il posto di {old.name}", "net")

    # --- blockchain ----------------------------------------------------------
    def flush(self):
        with self.ledger.lock:
            count = len(self.ledger.pending)
            receipt = self.ledger.flush()
        if receipt:
            self.note(receipt, f"Lotto registrato: {count} {'domanda' if count == 1 else 'domande'}"
                               f" con una sola transazione")
        return receipt

    def _punish(self, res, stage):
        cheater = res.route[stage]
        self.flush()
        acc_id = self.ledger.accuse(res.session, stage, self.validator.address)
        self.say(f"Il revisore accusa {cheater.name}: il lavoro ricalcolato si discosta oltre la tolleranza",
                 "alert", self.ledger.log[-1])
        self.ledger.mine(self.ledger.challenge_blocks + 1)
        burned = self.ledger.node_state(cheater.address)["credits"]
        self.note(self.ledger.finalize(acc_id),
                  f"{cheater.name} non contesta entro {self.ledger.challenge_blocks} blocchi:"
                  f" escluso, {burned} crediti azzerati", "alert")
        self._replace(stage)

    # --- domande -------------------------------------------------------------
    def encode(self, messages):
        clean = []
        for m in messages[-12:]:
            if m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str):
                raise ValueError("messaggio non valido")
            clean.append({"role": m["role"], "content": m["content"][:4000]})
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("manca la domanda")
        text = self.tok.apply_chat_template(clean, tokenize=False, add_generation_prompt=True)
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError("conversazione troppo lunga: ricaricala per ricominciare")
        return ids

    def _run(self, ids, max_new, on_text=None):
        """Genera, controlla le ricevute, mette la sessione nel lotto e fa
        ricalcolare uno stadio a caso. Lascia aperta la sessione sui nodi."""
        res = generate(self.tok, self.eos, list(self.route), ids, max_new, on_text=on_text)
        problem = check_receipts(res)
        pending = self.ledger.add_session(res)
        self.sessions += 1
        return res, problem, pending

    def chat(self, messages, emit):
        if not self.busy.acquire(blocking=False):
            raise Busy()
        try:
            self._require_complete()
            ids = self.encode(messages)
            res, problem, pending = self._run(ids, MAX_NEW, lambda piece: emit({"t": "token", "text": piece}))
            try:
                stage = random.randrange(len(res.route))
                bad_step = audit_remote(res, stage, self.cfg.hidden)
            finally:
                close_everywhere(res.route, res.session)
            decode = res.steps[1:] or res.steps
            ms = lambda xs: statistics.median(xs) * 1000
            total = ms([s["total"] for s in decode])
            compute = ms([sum(t["compute"] for t in s["nodes"]) for s in decode])
            signing = ms([sum(t["receipt"] for t in s["nodes"]) for s in decode])
            stats = {
                "tokens": len(res.tokens), "ttft_ms": res.ttft * 1000, "tps": res.decode_tps,
                "receipts": len(res.receipts), "receipts_ok": problem is None,
                "audited": res.route[stage].name, "audit_ok": bad_step is None,
                "audit_error": getattr(res, "audit_error", None), "audit_tolerance": AUDIT_TOLERANCE,
                "per_token": {"total": total, "compute": compute, "signing": signing,
                              "network": max(total - compute - signing, 0)},
                "wire_kib": res.wire_bytes / 1024,
            }
            if problem:
                self.say(f"Ricevute non valide: {problem}", "alert")
            if bad_step is not None:
                self._punish(res, stage)
            elif pending >= BATCH_SIZE:
                self.flush()
            self.last = stats
            emit({"t": "done", "stats": stats})
        finally:
            self.busy.release()

    def false_accusation(self):
        """Simula un revisore disonesto che accusa un nodo onesto."""
        if not self.busy.acquire(blocking=False):
            raise Busy()
        try:
            self._require_complete()
            ids = self.encode([{"role": "user", "content": "Say hello."}])
            res, _, _ = self._run(ids, 12)
            try:
                self.flush()
                self._liars += 1
                liar = next(self._accounts)
                liar_name = f"il revisore disonesto {self._liars}"
                self.names[liar.address] = liar_name
                self.note(self.ledger.register_node("revisore disonesto", liar.address, 0, self.cfg.layers),
                          f"Si registra un nuovo revisore ({liar_name})")
                honest = [i for i, n in enumerate(res.route) if n.name not in self.cheating]
                stage = random.choice(honest or list(range(len(res.route))))
                victim = res.route[stage]
                acc_id = self.ledger.accuse(res.session, stage, liar.address)
                self.say(f"{liar_name.capitalize()} accusa {victim.name} di aver barato e blocca 50 crediti di cauzione",
                         "alert", self.ledger.log[-1])
                if victim.external:  # il coordinatore non ha la sua chiave: firma il nodo stesso
                    reply, _ = victim.request({"op": "accused", "tx": self.ledger.prepare_contest(victim.address, acc_id)})
                    if not reply.get("ok"):
                        raise RuntimeError(reply.get("error", "il nodo non ha contestato"))
                    arbiter = self.ledger.relay_contest(reply["raw_tx"], acc_id)
                else:
                    arbiter = self.ledger.contest(acc_id, victim.address)
                arbiter_name = self.names.get(arbiter, "un nodo")
                self.say(f"{victim.name} contesta. Il contratto estrae come arbitro {arbiter_name}",
                         "chain", self.ledger.log[-1])
                fraud = audit_remote(res, stage, self.cfg.hidden) is not None
                self.note(self.ledger.resolve(acc_id, fraud, arbiter),
                          f"L'arbitro ricalcola: {victim.name} aveva barato davvero, escluso" if fraud else
                          f"L'arbitro ricalcola: {victim.name} era onesto. {liar_name.capitalize()} perde tutti"
                          f" i crediti ed è escluso, {victim.name} riceve 50 crediti di risarcimento", "alert")
                if fraud:
                    self._replace(stage)
            finally:
                close_everywhere(res.route, res.session)
        finally:
            self.busy.release()

    # --- stato per la pagina ---------------------------------------------------
    def state(self):
        nodes = []
        for (slot_name, start, end), node in zip(SPLIT, self.route):
            if node is None:
                nodes.append({"empty": True, "name": slot_name, "layers": [start, end]})
                continue
            up, mem = node.is_up(), None
            if up:
                try:
                    stats = node.stats(timeout=3)
                    mem = stats["gpu_peak_mb"] or round(stats["rss"] / 1e6)
                except OSError:
                    up = False
            chain = self.ledger.node_state(node.address)
            nodes.append({"name": node.name, "layers": [node.start, node.end], "up": up,
                          "cheating": node.name in self.cheating, "credits": chain["credits"],
                          "memory_mb": mem, "address": node.address, "external": node.external})
        return {
            "model": PROFILE["label"], "total_layers": self.cfg.layers,
            "memory_cap_gb": MEMORY_CAP_GB, "complete": all(n is not None for n in self.route),
            "contract": self.ledger.contract.address, "block": self.ledger.block_number(),
            "pending": len(self.ledger.pending), "batch_size": BATCH_SIZE, "sessions": self.sessions,
            "busy": self.busy.locked(), "nodes": nodes,
            "validator_credits": self.ledger.node_state(self.validator.address)["credits"],
            "feed": list(self.feed), "last": self.last,
            "invite": self.invite if WAIT_FOR_NODES else None, "lan": LAN,
        }

    def shutdown(self):
        for node in self.all_nodes:
            node.stop()


class Handler(BaseHTTPRequestHandler):
    hub = None

    def log_message(self, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass  # il browser ha chiuso la connessione: niente da fare

    def _json(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 200_000:
            raise ValueError("richiesta troppo grande")
        return json.loads(self.rfile.read(length) or b"{}")

    def _same_origin(self):
        # Solo la pagina servita da qui puo' dare comandi: nessun altro sito aperto nel browser.
        origin = self.headers.get("Origin")
        return origin is None or origin in (f"http://{HOST}:{PORT}", f"http://localhost:{PORT}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/state":
            self._json(200, self.hub.state())
        else:
            self._json(404, {"error": "pagina inesistente"})

    def do_POST(self):
        if not self._same_origin():
            return self._json(403, {"error": "origine non ammessa"})
        try:
            body = self._body()
            if self.path == "/api/chat":
                return self._chat(body)
            if self.path == "/api/node":
                self.hub.node_action(body["name"], body["action"])
            elif self.path == "/api/flush":
                self.hub.flush()
            elif self.path == "/api/false-accusation":
                self.hub.false_accusation()
            else:
                return self._json(404, {"error": "comando inesistente"})
            self._json(200, {"ok": True})
        except Busy:
            self._json(409, {"error": "La rete sta già lavorando: riprova tra un momento."})
        except Exception as e:
            self._json(400, {"error": str(e)})

    def _chat(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(event):
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        try:
            self.hub.chat(body.get("messages", []), emit)
        except Busy:
            emit({"t": "error", "error": "La rete sta già lavorando: riprova tra un momento."})
        except Incomplete as e:
            emit({"t": "error", "error": str(e)})
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as e:
            print(f"Domanda interrotta: {e}", flush=True)
            down = [n.name for n in self.hub.route if n is not None and not n.is_up()]
            emit({"t": "error", "error":
                  f"La risposta si è interrotta: il nodo {', '.join(down)} è spento. Riaccendilo e riprova."
                  if down else "La risposta si è interrotta: un nodo non ha risposto. Riprova."})


class ControlHandler(socketserver.BaseRequestHandler):
    """Porta d'ingresso per i nodi esterni. Chi si collega dimostra prima il
    possesso della propria chiave: l'indirizzo usato e' quello dimostrato, non
    uno dichiarato, quindi nessuno puo' entrare a nome di un altro."""
    hub = None

    def handle(self):
        try:
            sock, peer = secure.accept(self.hub.identity, self.request)
        except Exception:
            return
        while True:
            try:
                hdr, _ = wire.recv(sock)
            except (OSError, wire.ProtocolError, ValueError):
                return
            try:
                if hdr.get("op") == "join":
                    reply = self.hub.join(peer)
                elif hdr.get("op") == "ready":
                    self.hub.ready(peer, self.client_address[0], hdr["port"], hdr.get("raw_tx"))
                    reply = {}
                else:
                    raise ValueError("richiesta sconosciuta")
                wire.send(sock, {"ok": True, **reply})
            except Exception as e:
                try:
                    wire.send(sock, {"ok": False, "error": str(e)})
                except OSError:
                    return


class ControlServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Avvio della blockchain locale, modello {PROFILE['label']}...", flush=True)
    hub = Hub()
    Handler.hub = hub
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    if WAIT_FOR_NODES:
        ControlHandler.hub = hub
        control = ControlServer(("0.0.0.0" if LAN else "127.0.0.1", CONTROL_PORT), ControlHandler)
        threading.Thread(target=control.serve_forever, daemon=True).start()
        (Path(__file__).parent / "invite.txt").write_text(hub.invite, encoding="utf-8")
        print(f"Invito per i nodi: {hub.invite}", flush=True)
    print(f"Shardmind è pronto: http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.shutdown()


if __name__ == "__main__":
    main()
