"""Nodi, ricevute firmate, generazione distribuita e controlli a campione."""
import json
import secrets
import time
from dataclasses import dataclass, field

import torch
from eth_account import Account
from eth_account.messages import encode_defunct

from .hashing import keccak, merkle_root
from .model import tensor_bytes, tensor_hash


def receipt_digest(body):
    """Impronta di una ricevuta, calcolata su una codifica canonica."""
    return keccak(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


def _over_the_wire(t):
    """Simula il trasporto: il tensore viaggia come byte e viene ricostruito."""
    raw = tensor_bytes(t)
    return torch.frombuffer(bytearray(raw), dtype=t.dtype).view(t.shape).to(t.device), len(raw)


class Node:
    """Un partecipante: possiede una chiave e ospita uno stadio del modello.

    cheat="lazy" simula un nodo disonesto che non esegue i propri layer:
    restituisce l'ingresso cosi' com'e' ma firma come se avesse lavorato.
    """

    def __init__(self, name, account, stage, cheat=None):
        self.name, self.account, self.stage, self.cheat = name, account, stage, cheat
        self.receipts_signed = 0
        self.address = account.address

    def process(self, session, step, h, prev):
        t0 = time.perf_counter()
        if self.cheat == "lazy":
            out = (h[:, -1:, :] if self.stage.last else h).clone()
        else:
            out = self.stage.forward(session, h)
        t1 = time.perf_counter()
        body = {
            "v": 1, "session": session, "step": step, "node": self.address,
            "layers": [self.stage.start, self.stage.end],
            "in": tensor_hash(h), "out": tensor_hash(out), "prev": prev,
        }
        sig = self.account.sign_message(encode_defunct(receipt_digest(body))).signature.hex()
        self.last_timing = (t1 - t0, time.perf_counter() - t1)  # calcolo, impronte e firma
        self.receipts_signed += 1
        return out, {**body, "sig": sig}


@dataclass
class SessionResult:
    session: str
    route: list
    prompt_tokens: int
    tokens: list = field(default_factory=list)
    text: str = ""
    receipts: list = field(default_factory=list)   # in ordine di emissione
    inputs: list = field(default_factory=list)     # inputs[stadio][passo]: per i controlli
    last_outputs: list = field(default_factory=list)  # uscita dell'ultimo stadio a ogni passo
    work: list = field(default_factory=list)       # lavoro dichiarato da ogni stadio
    wire_bytes: int = 0
    ttft: float = 0.0
    decode_tps: float = 0.0

    @property
    def session_id(self):
        return bytes.fromhex(self.session)

    def receipts_root(self):
        return merkle_root([receipt_digest(r) for r in self.receipts])


class Network:
    def __init__(self, tokenizer, route):
        self.tok = tokenizer
        self.route = list(route)
        self.eos = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    def generate(self, prompt_ids, max_new_tokens=48, on_text=None):
        first = self.route[0].stage
        res = SessionResult(secrets.token_hex(32), list(self.route), len(prompt_ids))
        res.inputs = [[] for _ in self.route]
        res.work = [0] * len(self.route)
        prev = "0" * 64
        t_start = time.perf_counter()
        t_first = None
        step_ids = list(prompt_ids)
        for step in range(max_new_tokens):
            h = first.embed_tokens(step_ids)
            for i, node in enumerate(self.route):
                if i > 0:
                    h, n = _over_the_wire(h)
                    res.wire_bytes += n
                res.inputs[i].append(h)
                h, receipt = node.process(res.session, step, h, prev)
                prev = receipt_digest(receipt).hex()
                res.receipts.append(receipt)
                res.work[i] += (node.stage.end - node.stage.start) * len(step_ids)
            h, n = _over_the_wire(h)  # ritorno al primo nodo per scegliere il token
            res.wire_bytes += n
            res.last_outputs.append(h)
            token, _ = first.pick_token(h)
            if t_first is None:
                t_first = time.perf_counter()
            if token in self.eos:
                break
            res.tokens.append(token)
            text = self.tok.decode(res.tokens, skip_special_tokens=True)
            if on_text and not text.endswith("\ufffd"):
                on_text(text[len(res.text):])
                res.text = text
            step_ids = [token]
        t_end = time.perf_counter()
        res.text = self.tok.decode(res.tokens, skip_special_tokens=True)
        for node in self.route:
            node.stage.close(res.session)
        res.ttft = t_first - t_start
        if len(res.tokens) > 1 and t_end > t_first:
            res.decode_tps = (len(res.tokens) - 1) / (t_end - t_first)
        return res


def check_receipts(res):
    """Controlli che chiunque puo' fare senza ricalcolare nulla: firme valide,
    catena delle ricevute intatta, uscita di uno stadio = ingresso del successivo."""
    prev = "0" * 64
    n = len(res.route)
    for idx, r in enumerate(res.receipts):
        body = {k: v for k, v in r.items() if k != "sig"}
        signer = Account.recover_message(encode_defunct(receipt_digest(body)), signature=r["sig"])
        stage = idx % n
        if signer != r["node"] or r["node"] != res.route[stage].address:
            return f"firma non valida nella ricevuta {idx}"
        if r["prev"] != prev:
            return f"catena interrotta alla ricevuta {idx}"
        if stage > 0 and r["in"] != res.receipts[idx - 1]["out"]:
            return f"ingresso e uscita non combaciano alla ricevuta {idx}"
        prev = receipt_digest(r).hex()
    return None


def audit_stage(res, stage_idx):
    """Ricalcola da capo il lavoro di uno stadio e lo confronta con le ricevute.

    Il revisore rappresenta una replica onesta con gli stessi pesi: nella
    simulazione riusa i tensori gia' in memoria, con una cache separata.
    Restituisce il primo passo in cui il risultato non combacia, oppure None.
    """
    stage = res.route[stage_idx].stage
    n = len(res.route)
    key = res.session + "#audit"
    try:
        for step, h_in in enumerate(res.inputs[stage_idx]):
            receipt = res.receipts[step * n + stage_idx]
            if tensor_hash(h_in) != receipt["in"]:
                return step
            if tensor_hash(stage.forward(key, h_in)) != receipt["out"]:
                return step
    finally:
        stage.close(key)
    return None
