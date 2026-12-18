"""Protocollo fra nodi: messaggi su TCP con intestazione JSON e dati binari.

Formato: [lunghezza intestazione][lunghezza dati][intestazione JSON][dati].
Non viene mai deserializzato codice: i tensori viaggiano come byte grezzi e
forma, tipo e dimensione sono controllati prima di ricostruirli.
"""
import json
import socket
import struct

import torch

MAX_HEADER = 8 << 20
MAX_PAYLOAD = 64 << 20
MAX_CONTEXT = 2048
TIMEOUT = 60
DTYPES = {"float32": (torch.float32, 4), "float16": (torch.float16, 2)}


class ProtocolError(Exception):
    pass


def connect(addr, timeout=TIMEOUT):
    sock = socket.create_connection(tuple(addr), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def send(sock, header, payload=b""):
    h = json.dumps(header, separators=(",", ":")).encode()
    sock.sendall(struct.pack("!II", len(h), len(payload)) + h + bytes(payload))


def _recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:])
        if k == 0:
            raise ConnectionError("connessione chiusa")
        got += k
    return buf


def recv(sock):
    hlen, plen = struct.unpack("!II", _recv_exact(sock, 8))
    if hlen > MAX_HEADER or plen > MAX_PAYLOAD:
        raise ProtocolError("messaggio troppo grande")
    header = json.loads(_recv_exact(sock, hlen))
    if not isinstance(header, dict):
        raise ProtocolError("intestazione non valida")
    return header, _recv_exact(sock, plen)


def tensor_header(t):
    return {"shape": list(t.shape), "dtype": str(t.dtype).split(".")[-1]}


def to_tensor(header, payload, hidden, expect_dtype=None):
    """Ricostruisce un tensore [1, posizioni, hidden] dopo aver convalidato i
    byte. Il risultato sta in memoria centrale: chi lo usa lo sposta dove serve."""
    shape, name = header.get("shape"), header.get("dtype")
    if name not in DTYPES or (expect_dtype is not None and DTYPES[name][0] != expect_dtype):
        raise ProtocolError(f"tipo del tensore non ammesso: {name}")
    if (not isinstance(shape, list) or len(shape) != 3 or not all(isinstance(d, int) for d in shape)
            or shape[0] != 1 or not 1 <= shape[1] <= MAX_CONTEXT or shape[2] != hidden):
        raise ProtocolError(f"forma del tensore non valida: {shape}")
    dtype, size = DTYPES[name]
    if len(payload) != shape[1] * shape[2] * size:
        raise ProtocolError("dimensione dei dati diversa da quella dichiarata")
    return torch.frombuffer(bytearray(payload), dtype=dtype).view(shape)
