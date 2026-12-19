"""Chi ospita quali layer: divisione del modello fra i nodi che si presentano.

Ogni nodo dichiara quanta memoria mette a disposizione e quanto impiega a far
passare una parola in un layer. Il piano sceglie quanti layer dare a ciascuno
in modo che il modello ci stia e il tempo per parola sia il piu' basso
possibile: i layer vanno prima ai nodi piu' veloci, e un nodo lento viene
usato solo se la memoria degli altri non basta.

Idee prese da altri progetti (il codice e' scritto da zero):
- Petals stima il costo di un percorso sommando il calcolo di ogni blocco e
  un tempo fisso per ogni passaggio fra computer;
- exo divide i layer in proporzione alla memoria di ogni dispositivo;
- prima.cpp tiene conto anche della velocita' e scarta i dispositivi che
  rallenterebbero l'insieme.
"""
import math

OVERHEAD_GB = 0.25   # margine per cache e calcoli temporanei su ogni nodo
HOP_SECONDS = 0.004  # tempo stimato per ogni passaggio fra nodi, se non misurato


def capacity(offer, sizes, first):
    """Quanti layer entrano nella memoria offerta da un nodo."""
    room = offer["capacity_gb"] - OVERHEAD_GB - (sizes["embed_gb"] if first else 0)
    return max(0, math.floor(room / sizes["layer_gb"] + 1e-9))


def plan(offers, total_layers, sizes, hop_seconds=HOP_SECONDS):
    """offers: [{"id", "capacity_gb", "sec_per_layer"}]. Restituisce
    {"route": [(id, primo layer, layer finale escluso)], "seconds_per_token"}
    oppure None se la memoria offerta non basta."""
    best = None
    for first in offers:  # il primo nodo ospita anche il vocabolario
        counts = {o["id"]: 0 for o in offers}
        caps = {o["id"]: capacity(o, sizes, o is first) for o in offers}
        if caps[first["id"]] < 1:
            continue
        counts[first["id"]] = 1
        left = total_layers - 1
        for o in sorted(offers, key=lambda o: o["sec_per_layer"]):
            give = min(caps[o["id"]] - counts[o["id"]], left)
            counts[o["id"]] += give
            left -= give
        if left > 0:
            continue
        used = [first] + sorted((o for o in offers if o is not first and counts[o["id"]] > 0),
                                key=lambda o: o["sec_per_layer"])
        # Ogni parola attraversa la catena e il risultato torna indietro.
        cost = sum(counts[o["id"]] * o["sec_per_layer"] for o in used) + 2 * (len(used) - 1) * hop_seconds
        if best is None or cost < best[0]:
            best = (cost, used, counts)
    if best is None:
        return None
    cost, used, counts = best
    route, start = [], 0
    for o in used:
        route.append((o["id"], start, start + counts[o["id"]]))
        start += counts[o["id"]]
    return {"route": route, "seconds_per_token": cost}


def needed_gb(total_layers, sizes, nodes=1):
    """Memoria minima che la rete deve offrire in tutto."""
    return total_layers * sizes["layer_gb"] + sizes["embed_gb"] + nodes * OVERHEAD_GB
