"""Prove di attacco al canale fra nodi. Usa due nodi veri del modello piccolo.

Uso: python test_security.py
"""
import secrets
import socket
import sys
import threading

from eth_account import Account
from transformers import AutoTokenizer

from shardmind import cluster, secure, wire
from shardmind.cluster import RemoteNode, close_everywhere, generate
from shardmind.model import ModelConfig
from shardmind.setup import MODEL_DIR

checks = []


def check(label, ok, detail=""):
    checks.append(bool(ok))
    print(f"  [{'OK' if ok else 'FALLITO'}] {label}{' (' + detail + ')' if detail else ''}")


def refused(fn):
    """Vero se l'operazione viene rifiutata; restituisce anche il motivo."""
    try:
        reply = fn()
    except (OSError, wire.ProtocolError, ValueError) as e:
        return True, str(e)[:70]
    if isinstance(reply, dict) and reply.get("ok") is False:
        return True, str(reply.get("error"))[:70]
    return False, "accettata"


def ask(identity, node, message, payload=b""):
    sock, _ = secure.connect(identity, node.addr, expected=node.address, timeout=10)
    with sock:
        wire.send(sock, message, payload)
        return wire.recv(sock)[0]


def serve_once(port_holder, handler):
    """Un finto server su una porta libera, per una sola connessione."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port_holder.append(listener.getsockname()[1])

    def run():
        conn, _ = listener.accept()
        try:
            handler(conn)
        except Exception:
            pass
        finally:
            conn.close()
            listener.close()

    threading.Thread(target=run, daemon=True).start()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    cfg = ModelConfig(MODEL_DIR)
    hub = cluster.identity()
    stranger = secure.Identity(Account.create())  # chiave valida, ma mai ammessa nella rete
    # Due nodi bastano per le prove: qui non conta la qualita' della risposta.
    a = RemoteNode("A", Account.create(), 9401, 0, 6, first=True)
    b = RemoteNode("B", Account.create(), 9402, 6, 12, last=True)
    ids = tok.encode("Hello, how are you?")
    try:
        for n in (a, b):
            n.launch()
        for n in (a, b):
            n.wait_ready()

        print("1. Uso legittimo")
        res = generate(tok, eos, [a, b], ids, 8)
        check("il coordinatore genera attraverso i due nodi su canale cifrato", len(res.receipts) >= 2)

        print("2. Connessione non cifrata")
        def plain():
            with wire.connect(a.addr[:2], timeout=5) as s:
                wire.send(s, {"op": "stats"})
                return wire.recv(s)[0]
        ok, why = refused(plain)
        check("un programma che non cifra non ottiene risposta", ok, why)

        print("3. Estraneo con una chiave propria, mai ammessa")
        for op, msg in [("leggere lo stato", {"op": "stats"}),
                        ("far generare il modello", {"op": "generate", "session": secrets.token_hex(32),
                                                     "prompt_ids": ids, "max_new": 4, "eos": [], "route": []}),
                        ("leggere i dati di una sessione", {"op": "inputs", "session": res.session}),
                        ("chiudere una sessione altrui", {"op": "close", "session": res.session})]:
            ok, why = refused(lambda: ask(stranger, a, msg))
            check(f"non può {op}", ok, why)
        still = len(a.inputs(res.session, cfg.hidden))
        check("la sessione presa di mira è ancora intatta", still == len(res.receipts) // 2, f"{still} passi")

        print("4. Estraneo che prova a iniettare dati in un nodo")
        fake = bytes(cfg.hidden * 4)
        base = {"op": "forward", "step": 0, "prev": "0" * 64, "route": [], "shape": [1, 1, cfg.hidden],
                "dtype": "float32"}
        new = secrets.token_hex(32)
        ok, why = refused(lambda: ask(stranger, b, {**base, "session": new}, fake))
        check("senza permesso di percorso", ok, why)
        forged = secure.make_ticket(stranger, new, [stranger.address, b.address])
        ok, why = refused(lambda: ask(stranger, b, {**base, "session": new, "ticket": forged}, fake))
        check("con un permesso firmato da sé", ok, why)
        real = secure.make_ticket(hub, new, [a.address, b.address])
        ok, why = refused(lambda: ask(stranger, b, {**base, "session": new, "ticket": real}, fake))
        check("con un permesso vero rubato, destinato a un altro nodo", ok, why)
        ok, why = refused(lambda: ask(stranger, b, {**base, "session": res.session,
                                                     "step": len(res.receipts) // 2}, fake))
        check("dentro una sessione già aperta da altri", ok, why)
        close_everywhere([a, b], res.session)

        print("5. Impostore che risponde al posto di un nodo")
        port = []
        impostor = secure.Identity(Account.create())
        serve_once(port, lambda conn: secure.accept(impostor, conn))
        ok, why = refused(lambda: secure.connect(hub, ("127.0.0.1", port[0]), expected=a.address, timeout=5))
        check("il coordinatore si accorge che risponde un'altra identità", ok, why)

        print("6. Intermediario che si mette in mezzo e copia il saluto del nodo vero")
        port, middle = [], secure.Identity(Account.create())

        def man_in_the_middle(conn):
            tls = middle.server_ctx.wrap_socket(conn, server_side=True)
            upstream = middle.client_ctx.wrap_socket(socket.create_connection(tuple(a.addr[:2]), timeout=5))
            hello, _ = wire.recv(upstream)  # saluto autentico, firmato dal nodo vero
            wire.send(tls, hello)
            wire.recv(tls)

        serve_once(port, man_in_the_middle)
        ok, why = refused(lambda: secure.connect(hub, ("127.0.0.1", port[0]), expected=a.address, timeout=5))
        check("il saluto copiato non combacia con il certificato dell'intermediario", ok, why)

        print("7. Intercettazione: qualcuno registra tutto il traffico fra coordinatore e nodo")
        port, captured = [], bytearray()

        def wiretap(conn):
            up = socket.create_connection(tuple(a.addr[:2]), timeout=10)

            def pump(src, dst):
                try:
                    while data := src.recv(65536):
                        captured.extend(data)
                        dst.sendall(data)
                except OSError:
                    pass
                finally:  # quando un lato chiude, chiude anche l'altro
                    for s in (src, dst):
                        try:
                            s.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass

            t = threading.Thread(target=pump, args=(up, conn), daemon=True)
            t.start()
            pump(conn, up)
            t.join(timeout=5)
            up.close()

        serve_once(port, wiretap)
        tapped = RemoteNode("A", a.account, port[0], 0, 6, first=True)  # stesso nodo, passando dalla spia
        res2 = generate(tok, eos, [tapped, b], ids, 8)
        close_everywhere([a, b], res2.session)
        leaks = [w for w in (b"prompt_ids", b"generate", res2.session.encode(), b"receipts") if w in captured]
        check(f"registrati {len(captured):,} byte: nessun contenuto leggibile", len(captured) > 2000 and not leaks,
              "trovato: " + ", ".join(w.decode() for w in leaks) if leaks else "")
        check("la generazione funziona anche con la spia in mezzo", len(res2.receipts) >= 2)

        counted = a.stats()["refused"] + b.stats()["refused"]
        print(f"\nI due nodi hanno contato {counted} richieste rifiutate.")
    finally:
        for n in (a, b):
            n.stop()
    print(f"Controlli superati: {sum(checks)}/{len(checks)}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
