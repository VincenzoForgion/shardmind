"""Test dello smart contract senza il modello: lotti, costo in gas e dispute."""
import secrets
import sys
from types import SimpleNamespace

from shardmind.ledger import Ledger

checks = []


def check(label, ok):
    checks.append(ok)
    print(f"  [{'OK' if ok else 'FALLITO'}] {label}")


def reverts(fn):
    try:
        fn()
        return False
    except Exception:
        return True


def fake_session(route):
    """Una sessione finta: per il contratto contano solo impronte e lavoro."""
    sid, root = secrets.token_bytes(32), secrets.token_bytes(32)
    return SimpleNamespace(session=sid.hex(), session_id=sid, receipts_root=lambda: root,
                           tokens=[0] * 40, route=route, work=[480, 480, 480, 480])


def main():
    ledger = Ledger("11" * 32, 24)
    acc = ledger.accounts
    route = [SimpleNamespace(address=acc[i + 1].address) for i in range(4)]
    for i, name in enumerate("ABCD"):
        ledger.register_node(name, route[i].address, i * 6, i * 6 + 6)
    v1, v2 = acc[5].address, acc[6].address
    v3 = acc[7].address
    ledger.register_node("V1", v1, 0, 24)
    ledger.register_node("V2", v2, 0, 24)
    ledger.register_node("V3", v3, 0, 24)
    credits = lambda a: ledger.node_state(a)["credits"]
    jailed = lambda a: ledger.node_state(a)["jailed"]

    print("1. Costo in gas: raggruppare le sessioni in lotti")
    per_session = {}
    for size in (1, 10, 100):
        sessions = [fake_session(route) for _ in range(size)]
        for s in sessions:
            ledger.add_session(s)
        gas = ledger.flush().gasUsed
        per_session[size] = gas / size
        print(f"  lotto da {size:>3} sessioni: {gas:>7,} gas in tutto, {gas / size:>9,.0f} per sessione")
    check("il costo per sessione cala raggruppando", per_session[100] < per_session[10] < per_session[1])
    last = sessions[-1]

    print("2. Frode vera, il baro non contesta")
    before = credits(v1)
    a0 = ledger.accuse(last.session, 2, v1)
    check("la cauzione viene bloccata", credits(v1) == before - 50)
    check("non si può chiudere prima della scadenza", reverts(lambda: ledger.finalize(a0)))
    ledger.mine(ledger.challenge_blocks + 1)
    ledger.finalize(a0)
    check("il baro perde tutti i crediti ed è escluso", credits(route[2].address) == 0 and jailed(route[2].address))
    check("l'accusatore riprende la cauzione e riceve il premio", credits(v1) == before + 50)
    check("stato: frode confermata", ledger.accusation(a0)["status"] == "frode confermata")

    print("3. Accusa falsa contro un nodo onesto")
    victim = route[1].address
    before_victim = credits(victim)
    a1 = ledger.accuse(last.session, 1, v2)
    arbiter = ledger.contest(a1, victim)
    check("l'arbitro estratto non è né accusatore né accusato", arbiter not in (v2, victim))
    check("l'arbitro è un nodo che ospita tutto il modello", arbiter in (v1, v3))
    check("solo l'arbitro estratto può decidere", reverts(lambda: ledger.resolve(a1, True, v2)))
    ledger.resolve(a1, False, arbiter)
    check("l'accusatore bugiardo perde tutto ed è escluso", credits(v2) == 0 and jailed(v2))
    check("il nodo onesto non è escluso e viene risarcito",
          not jailed(victim) and credits(victim) == before_victim + 50 + (20 if arbiter == victim else 0))
    check("stato: accusa respinta", ledger.accusation(a1)["status"] == "accusa respinta")

    print("4. Frode vera, il baro contesta lo stesso")
    a2 = ledger.accuse(last.session, 3, v1)
    arbiter = ledger.contest(a2, route[3].address)
    ledger.resolve(a2, True, arbiter)
    check("l'arbitro conferma: baro escluso", jailed(route[3].address) and credits(route[3].address) == 0)

    print("5. Un nodo riorganizzato cambia i propri layer")
    before_a = credits(route[0].address)
    ledger.w3.eth.wait_for_transaction_receipt(
        ledger.contract.functions.setLayers(0, 10).transact({"from": route[0].address}))
    state = ledger.node_state(route[0].address)
    check("i layer cambiano e i crediti restano", state["layers"] == (0, 10) and state["credits"] == before_a)
    check("un nodo escluso non può cambiarli", reverts(
        lambda: ledger.contract.functions.setLayers(0, 4).transact({"from": route[2].address})))

    print("6. Tentativi non validi")
    other = sessions[0]
    check("non si accusa due volte lo stesso stadio", reverts(lambda: ledger.accuse(last.session, 1, v1)))
    check("un nodo escluso non può accusare", reverts(lambda: ledger.accuse(other.session, 0, v2)))
    stored = ledger.sessions[other.session]
    forged = dict(stored, leaf=stored["leaf"][:2] + (999,) + stored["leaf"][3:])
    ledger.sessions["forged"] = forged
    check("una sessione alterata non passa la prova", reverts(lambda: ledger.accuse("forged", 0, v1)))
    check("solo il coordinatore registra i lotti", reverts(
        lambda: ledger.contract.functions.recordBatch(b"\x01" * 32, 1, [], []).transact({"from": v1})))

    print(f"\nControlli superati: {sum(checks)}/{len(checks)}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
