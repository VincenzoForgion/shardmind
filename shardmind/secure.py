"""Canale sicuro fra i partecipanti della rete.

Due garanzie, ottenute con strumenti standard:
- riservatezza: tutto il traffico viaggia dentro TLS 1.3;
- identita': ogni parte dimostra di possedere la chiave Ethereum con cui e'
  registrata sulla blockchain.

Come funziona. Ogni programma crea un certificato TLS usa e getta. Chi risponde
firma con la propria chiave Ethereum l'impronta di quel certificato: chi chiama
confronta la firma con il certificato che vede davvero, quindi un intermediario
che si mettesse in mezzo con un certificato proprio verrebbe scoperto. Chi
chiama firma a sua volta un numero casuale ricevuto dall'altra parte, legato
allo stesso certificato, cosi' la firma non puo' essere riusata altrove.

Chi ha il diritto di chiedere cosa lo decide il nodo, richiesta per richiesta:
vedi i "permessi di percorso" in fondo al file.

Prototipo: lo schema usa solo primitive standard, ma non e' stato revisionato
da esperti di sicurezza.
"""
import datetime
import hashlib
import json
import os
import secrets
import socket
import ssl
import tempfile
import time

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from eth_account import Account
from eth_account.messages import encode_defunct

from . import wire

HANDSHAKE_TIMEOUT = 15
TICKET_TTL = 900


class AuthError(ConnectionError):
    """L'altra parte non ha dimostrato di essere chi dice, o non e' ammessa."""


def _recover(text, signature):
    try:
        return Account.recover_message(encode_defunct(text=text), signature=signature)
    except Exception:
        return None


class Identity:
    """La chiave Ethereum di un partecipante e il suo certificato TLS temporaneo."""

    def __init__(self, account):
        self.account = account
        self.address = account.address
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "shardmind")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(days=1))
                .not_valid_after(now + datetime.timedelta(days=3650))
                .sign(key, hashes.SHA256()))
        self.cert_hash = hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
        self.server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.server_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        # La libreria TLS vuole certificato e chiave su file: li scrive in una
        # cartella temporanea privata e li cancella subito dopo averli letti.
        with tempfile.TemporaryDirectory() as tmp:
            cert_file, key_file = os.path.join(tmp, "c.pem"), os.path.join(tmp, "k.pem")
            with open(cert_file, "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
            with open(key_file, "wb") as f:
                f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
            self.server_ctx.load_cert_chain(cert_file, key_file)
        # Chi chiama non si fida di nessuna autorita': l'identita' si verifica
        # con la firma Ethereum sull'impronta del certificato, qui sotto.
        self.client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.client_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        self.client_ctx.check_hostname = False
        self.client_ctx.verify_mode = ssl.CERT_NONE

    def sign(self, text):
        return self.account.sign_message(encode_defunct(text=text)).signature.hex()


def accept(identity, raw_sock):
    """Lato che riceve la connessione. Restituisce il canale cifrato e
    l'indirizzo Ethereum dimostrato da chi ha chiamato."""
    raw_sock.settimeout(HANDSHAKE_TIMEOUT)
    tls = identity.server_ctx.wrap_socket(raw_sock, server_side=True)
    nonce = secrets.token_hex(16)
    wire.send(tls, {"type": "hello", "address": identity.address, "nonce": nonce,
                    "sig": identity.sign(f"shardmind-server|{identity.cert_hash}")})
    hdr, _ = wire.recv(tls)
    peer = hdr.get("address")
    proof = f"shardmind-client|{identity.cert_hash}|{nonce}"
    if hdr.get("type") != "auth" or not isinstance(peer, str) or _recover(proof, hdr.get("sig")) != peer:
        wire.send(tls, {"ok": False, "error": "identità non dimostrata"})
        raise AuthError("chi ha chiamato non ha dimostrato la propria identità")
    wire.send(tls, {"ok": True})
    tls.settimeout(wire.TIMEOUT)
    return tls, peer


def connect(identity, addr, expected=None, timeout=wire.TIMEOUT):
    """Lato che chiama. `expected` e' l'indirizzo Ethereum che deve rispondere:
    se risponde qualcun altro la connessione viene rifiutata."""
    raw = socket.create_connection((addr[0], addr[1]), timeout=timeout)
    try:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tls = identity.client_ctx.wrap_socket(raw)
    except Exception:
        raw.close()
        raise
    try:
        cert_hash = hashlib.sha256(tls.getpeercert(binary_form=True)).hexdigest()
        hdr, _ = wire.recv(tls)
        server = hdr.get("address")
        if (hdr.get("type") != "hello" or not isinstance(server, str)
                or _recover(f"shardmind-server|{cert_hash}", hdr.get("sig")) != server):
            raise AuthError("chi risponde non dimostra la propria identità: possibile intermediario")
        if expected is not None and server != expected:
            raise AuthError(f"ha risposto {server}, ma ci si aspettava {expected}")
        wire.send(tls, {"type": "auth", "address": identity.address,
                        "sig": identity.sign(f"shardmind-client|{cert_hash}|{hdr.get('nonce')}")})
        reply, _ = wire.recv(tls)
        if not reply.get("ok"):
            raise AuthError(reply.get("error", "connessione rifiutata"))
        return tls, server
    except Exception:
        tls.close()
        raise


# --- permessi di percorso ----------------------------------------------------
# Il coordinatore firma, per ogni sessione, l'elenco ordinato dei nodi che
# devono eseguirla. Un nodo accetta dati da elaborare solo da chi lo precede in
# un percorso firmato: nessun altro, nemmeno un altro nodo registrato, puo'
# fargli eseguire calcoli o iniettare dati in una sessione.

def _ticket_text(session, route, expires):
    return "shardmind-route|" + json.dumps([session, route, expires], separators=(",", ":"))


def make_ticket(identity, session, route_addresses):
    expires = int(time.time()) + TICKET_TTL
    return {"session": session, "route": list(route_addresses), "expires": expires,
            "sig": identity.sign(_ticket_text(session, list(route_addresses), expires))}


def check_ticket(ticket, hub_address, session, me, peer):
    """Controlla che il coordinatore abbia davvero messo `peer` subito prima
    di `me` nel percorso di questa sessione."""
    if not isinstance(ticket, dict):
        raise AuthError("manca il permesso di percorso")
    route, expires = ticket.get("route"), ticket.get("expires")
    if (ticket.get("session") != session or not isinstance(route, list) or not isinstance(expires, int)
            or _recover(_ticket_text(session, route, expires), ticket.get("sig")) != hub_address):
        raise AuthError("permesso di percorso non firmato dal coordinatore")
    if expires < time.time():
        raise AuthError("permesso di percorso scaduto")
    if me not in route or route.index(me) == 0 or route[route.index(me) - 1] != peer:
        raise AuthError("chi invia i dati non è il nodo precedente nel percorso")
