"""Impronte usate dentro e fuori dalla blockchain (keccak, come su Ethereum)."""
from eth_utils import keccak as _keccak


def keccak(data):
    return bytes(_keccak(data))


def merkle_root(leaves):
    """Riassume molte ricevute in un'unica impronta da 32 byte."""
    if not leaves:
        return b"\x00" * 32
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [keccak(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def _pair(a, b):
    return keccak(a + b) if a <= b else keccak(b + a)


def merkle_tree(leaves):
    """Impronta di un lotto e, per ogni elemento, la prova che ne fa parte.
    Le coppie sono ordinate, cosi' il contratto verifica la prova senza
    conoscere la posizione dell'elemento."""
    layers = [list(leaves)]
    while len(layers[-1]) > 1:
        cur = layers[-1]
        layers.append([_pair(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i]
                       for i in range(0, len(cur), 2)])
    proofs = []
    for index in range(len(leaves)):
        proof, i = [], index
        for layer in layers[:-1]:
            sibling = i ^ 1
            if sibling < len(layer):
                proof.append(layer[sibling])
            i //= 2
        proofs.append(proof)
    return layers[-1][0], proofs
