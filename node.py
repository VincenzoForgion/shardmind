"""Shardmind: programma per partecipare alla rete come nodo.

Avvio: doppio clic su "Avvia nodo.bat", oppure:
  python node.py [--invite INVITO] [--lan] [--cpu] [--max-gb N]

Il programma controlla il computer, crea l'identità del nodo, misura quanta
memoria e quanta velocità può offrire, e le dichiara alla rete. Quando la rete
gli affida una parte del modello la carica, si registra sulla blockchain e
resta in ascolto. Per uscire: Ctrl+C o chiudere la finestra.

L'invito ha la forma  0xIndirizzoDelCoordinatore@computer:porta  e si copia
dalla pagina della rete. Contiene l'identità del coordinatore: il nodo parla
solo con chi dimostra di essere proprio lui.
"""
import argparse
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = HERE / "node_data"
INVITE_RE = re.compile(r"^(0x[0-9a-fA-F]{40})@([^:@\s]+):(\d{1,5})$")
DEVICE_NAMES = {"cuda": "scheda grafica", "cpu": "processore"}


def say(step, text):
    print(f"[{step}] {text}", flush=True)


def read_invite(arg):
    text = arg
    if not text and (HERE / "invite.txt").exists():
        text = (HERE / "invite.txt").read_text(encoding="utf-8")
    if not text:
        text = input("Incolla l'invito della rete e premi Invio: ")
    match = INVITE_RE.match(text.strip())
    if not match:
        raise SystemExit("Invito non valido. Deve avere la forma 0x…@computer:porta")
    return match.group(1), (match.group(2), int(match.group(3)))


def claim_identity():
    """Ogni programma avviato usa una propria chiave, salvata su questo computer.
    Avviandolo due volte si ottengono due nodi distinti."""
    import psutil
    from eth_account import Account
    DATA_DIR.mkdir(exist_ok=True)
    for i in range(1, 17):
        key_file, pid_file = DATA_DIR / f"nodo-{i}.key", DATA_DIR / f"nodo-{i}.pid"
        if pid_file.exists():
            try:
                if psutil.pid_exists(int(pid_file.read_text())):
                    continue  # identità già in uso da un altro programma acceso
            except ValueError:
                pass
        pid_file.write_text(str(os.getpid()))
        if not key_file.exists():
            key_file.write_text(Account.create().key.hex())
        return Account.from_key(key_file.read_text().strip()), pid_file
    raise SystemExit("Troppi nodi già accesi su questo computer.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--invite", help="invito copiato dalla pagina della rete")
    ap.add_argument("--lan", action="store_true", help="accetta connessioni da altri computer della rete locale")
    ap.add_argument("--cpu", action="store_true", help="usa il processore anche se c'è una scheda grafica")
    ap.add_argument("--max-gb", type=float, help="memoria massima da mettere a disposizione, in GB")
    args = ap.parse_args()
    print("Shardmind: avvio del nodo\n")
    hub_address, hub_addr = read_invite(args.invite)

    import psutil
    import torch
    has_gpu = torch.cuda.is_available() and not args.cpu
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        say("1/7", f"Computer: scheda grafica {torch.cuda.get_device_name(0)} con {vram:.0f} GB"
                   + (" (non usata: richiesto il processore)" if args.cpu else ""))
    else:
        say("1/7", "Computer: nessuna scheda grafica compatibile, userò il processore")

    account, pid_file = claim_identity()
    say("2/7", f"Identità del nodo: {account.address} (chiave salvata in node_data, non condividerla)")

    from shardmind import secure, wire
    identity = secure.Identity(account)

    def ask_hub(message):
        """Parla con il coordinatore su un canale cifrato: deve rispondere
        proprio l'indirizzo scritto nell'invito."""
        try:
            sock, _ = secure.connect(identity, hub_addr, expected=hub_address)
        except secure.AuthError as e:
            raise SystemExit(f"Chi risponde a {hub_addr[0]}:{hub_addr[1]} non è il coordinatore dell'invito: {e}")
        except OSError:
            raise SystemExit(f"La rete non risponde a {hub_addr[0]}:{hub_addr[1]}. È accesa?")
        with sock:
            wire.send(sock, message)
            reply, _ = wire.recv(sock)
        if not reply.get("ok"):
            raise SystemExit(f"La rete ha rifiutato la richiesta: {reply.get('error')}")
        return reply

    net = ask_hub({"op": "join"})
    os.environ["SHARDMIND_PROFILE"] = net["profile"]  # va impostato prima di caricare il resto
    from shardmind.model import WEIGHTS_FILE, file_hash, time_per_layer
    from shardmind.node_server import NodeService, make_server
    from shardmind.setup import MODEL_DIR
    device = "cuda" if has_gpu and "cuda" in net["devices"] else "cpu"
    if device not in net["devices"]:
        raise SystemExit(f"Questa rete accetta solo nodi su {', '.join(DEVICE_NAMES[d] for d in net['devices'])},"
                         f" che qui non è disponibile.")
    say("3/7", f"Coordinatore verificato. La rete usa {net['model']}")

    if not (MODEL_DIR / WEIGHTS_FILE).exists():
        say("4/7", "Scarico il modello dalla pagina ufficiale (può richiedere alcuni minuti)…")
        from download_model import download
        download(net["profile"])
    if file_hash(MODEL_DIR / WEIGHTS_FILE) != net["model_hash"]:
        raise SystemExit("Il modello su questo computer non è quello usato dalla rete: impronta diversa.")
    say("4/7", "Modello presente e verificato: l'impronta coincide con quella registrata sulla blockchain")

    # Quanto offrire: la memoria libera adesso, non quella totale, con un margine.
    if device == "cuda":
        free = torch.cuda.mem_get_info(0)[0] / 1024 ** 3 - 0.3
    else:
        free = psutil.virtual_memory().available / 1024 ** 3 - 1.5
    limit = args.max_gb or net.get("memory_cap_gb")
    capacity_gb = min(free, limit) if limit else free
    if capacity_gb < 0.5:
        raise SystemExit("Memoria libera insufficiente: chiudi qualche programma e riprova.")
    speed = time_per_layer(MODEL_DIR, device, net["dtype"])
    say("5/7", f"Offro alla rete: {DEVICE_NAMES[device]}, {capacity_gb:.1f} GB di memoria,"
               f" {speed * 1000:.1f} ms per layer")

    status = ask_hub({"op": "offer", "device": device, "capacity_gb": capacity_gb, "sec_per_layer": speed})
    told = None
    while status["status"] != "assigned":
        if status["status"] == "full":
            raise SystemExit("La rete è già completa: per ora non servono altri nodi.")
        line = (f"       in attesa: {status['nodes']} nodi offrono {status['have_gb']:.1f} GB,"
                f" ne servono circa {status['need_gb']:.1f}")
        if line != told:
            print(line, flush=True)
            told = line
        time.sleep(2)
        status = ask_hub({"op": "poll"})
    task = status
    say("6/7", f"La rete ti affida i layer {task['start']}–{task['end'] - 1}")

    try:
        service = NodeService(task["name"], account.key, task["start"], task["end"], first=task["first"],
                              last=task["last"], hub_address=hub_address, device=device,
                              memory_cap_gb=capacity_gb + 0.3 if device == "cuda" else None)
    except torch.OutOfMemoryError:
        raise SystemExit("Memoria insufficiente per la parte assegnata: riavvia offrendo meno con --max-gb.")
    service.contract = net["contract"]
    stats = service.stats()
    used = f"{stats['gpu_peak_mb'] / 1000:.2f} GB di scheda grafica" if stats["gpu_peak_mb"] else \
           f"{stats['rss'] / 1e9:.2f} GB di memoria"
    print(f"       parte caricata: {used}", flush=True)

    # Se la rete sta su un altro indirizzo (non questo computer), anche il nodo
    # deve essere raggiungibile dalla rete locale, altrimenti nessuno lo trova.
    lan = args.lan or hub_addr[0] not in ("127.0.0.1", "localhost")
    server = make_server(service, 0, host="0.0.0.0" if lan else "127.0.0.1")
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    raw_tx = None
    if task["tx"]:
        from eth_account import Account
        if task["tx"].get("to") != net["contract"]:
            raise SystemExit("La rete ha chiesto di firmare una transazione verso un indirizzo inatteso.")
        signed = Account.sign_transaction(task["tx"], account.key)
        raw_tx = "0x" + signed.raw_transaction.hex().removeprefix("0x")
    ask_hub({"op": "ready", "port": port, "raw_tx": raw_tx})
    say("7/7", "Registrato sulla blockchain e collegato alla rete")

    where = "da altri computer della rete locale" if lan else "solo da questo computer"
    print(f"\nIl nodo {task['name']} è attivo sulla porta {port} (raggiungibile {where}).")
    print("Connessioni cifrate; accetta comandi solo dal coordinatore dell'invito.")
    print("Lascia aperta questa finestra; premi Ctrl+C per uscire.\n")
    served = contests = refused = 0
    try:
        while True:
            time.sleep(5)
            if service.contests_signed != contests:
                contests = service.contests_signed
                print("  qualcuno ha accusato questo nodo: contestazione firmata e inviata", flush=True)
            if service.refused != refused:
                print(f"  richieste non autorizzate rifiutate: {service.refused}", flush=True)
                refused = service.refused
            if service.node.receipts_signed != served:
                served = service.node.receipts_signed
                print(f"  ricevute firmate finora: {served}", flush=True)
    except KeyboardInterrupt:
        print("Nodo spento.")
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
