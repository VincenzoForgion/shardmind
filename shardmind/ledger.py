"""Collegamento alla blockchain: una catena Ethereum locale con lo smart
contract ShardmindLedger. Lo stesso contratto puo' essere pubblicato su una
rete di prova pubblica senza modifiche."""
import threading
from pathlib import Path

import solcx
from eth_abi import encode
from eth_account import Account
from eth_tester import EthereumTester, PyEVMBackend
from web3 import EthereumTesterProvider, Web3

from .hashing import keccak, merkle_tree

SOLC_VERSION = "0.8.24"
CONTRACT_PATH = Path(__file__).parent.parent / "contracts" / "ShardmindLedger.sol"
# Frase di prova pubblica, usata da tutti gli strumenti di sviluppo Ethereum:
# i conti che ne derivano esistono solo sulla catena locale e non valgono nulla.
DEV_MNEMONIC = "test test test test test test test test test test test junk"
STATUS = ["nessuna", "aperta", "contestata", "frode confermata", "accusa respinta"]
LEAF_TYPES = ["bytes32", "bytes32", "uint32", "address[]", "uint256[]"]


def session_leaf(res):
    """Una sessione nella forma che entra nell'impronta del lotto."""
    return (res.session_id, res.receipts_root(), len(res.tokens),
            [n.address for n in res.route], list(res.work))


def leaf_hash(leaf):
    return keccak(keccak(encode(LEAF_TYPES, list(leaf))))


class Ledger:
    def __init__(self, model_hash_hex, total_layers, accounts=30):
        backend = PyEVMBackend.from_mnemonic(DEV_MNEMONIC, num_accounts=accounts)
        self.tester = EthereumTester(backend)
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.accounts = [Account.from_key(k.to_bytes()) for k in backend.account_keys]
        self.coordinator = self.accounts[0].address
        self.lock = threading.RLock()  # la catena locale non regge accessi contemporanei
        if SOLC_VERSION not in [str(v) for v in solcx.get_installed_solc_versions()]:
            solcx.install_solc(SOLC_VERSION)
        compiled = solcx.compile_source(
            CONTRACT_PATH.read_text(encoding="utf-8"),
            output_values=["abi", "bin"], solc_version=SOLC_VERSION)
        iface = next(v for k, v in compiled.items() if k.endswith(":ShardmindLedger"))
        self.log = []      # {"block", "event", "gas"}
        self.pending = []  # sessioni non ancora registrate
        self.sessions = {}  # sessione (hex) -> {"batch", "leaf", "proof"}
        factory = self.w3.eth.contract(abi=iface["abi"], bytecode=iface["bin"])
        tx = factory.constructor(bytes.fromhex(model_hash_hex), total_layers).transact({"from": self.coordinator})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx)
        self.contract = self.w3.eth.contract(address=receipt.contractAddress, abi=iface["abi"])
        self.challenge_blocks = self.contract.functions.CHALLENGE_BLOCKS().call()
        self._note(receipt, "contratto pubblicato")

    def _note(self, receipt, label):
        self.log.append({"block": receipt.blockNumber, "event": label, "gas": receipt.gasUsed})

    def _send(self, label, fn, sender):
        with self.lock:
            receipt = self.w3.eth.wait_for_transaction_receipt(fn.transact({"from": sender}))
            self._note(receipt, label)
            return receipt

    # --- nodi --------------------------------------------------------------
    def register_node(self, name, address, start, end):
        return self._send(f"registrazione di {name}", self.contract.functions.registerNode(start, end), address)

    def prepare_registration(self, address, start, end):
        """Prepara la transazione con cui un nodo esterno si registra da solo.
        Il nodo la firma con la propria chiave; qui gli si accredita solo il
        necessario per pagare il gas sulla catena locale."""
        with self.lock:
            if self.w3.eth.get_balance(address) < 10 ** 16:
                funding = self.w3.eth.send_transaction(
                    {"from": self.coordinator, "to": address, "value": 5 * 10 ** 16})
                self.w3.eth.wait_for_transaction_receipt(funding)
            registered = self.contract.functions.nodes(address).call()[0]
            fn = self.contract.functions.setLayers if registered else self.contract.functions.registerNode
            return self._unsigned(fn(start, end), address)

    def _unsigned(self, fn, address):
        tx = fn.build_transaction({
            "from": address, "nonce": self.w3.eth.get_transaction_count(address),
            "gas": 250000, "chainId": self.w3.eth.chain_id})
        tx.pop("from", None)
        return {k: v if isinstance(v, (int, str)) else Web3.to_hex(v) for k, v in tx.items()}

    def prepare_contest(self, address, accusation_id):
        """Prepara la contestazione che il nodo accusato firmera' da solo."""
        with self.lock:
            return self._unsigned(self.contract.functions.contest(accusation_id), address)

    def relay_contest(self, raw_tx, accusation_id):
        receipt = self.relay(raw_tx, f"accusa {accusation_id} contestata")
        return self.contract.events.Contested().process_receipt(receipt)[0]["args"]["arbiter"]

    def relay(self, raw_tx, label):
        """Inoltra alla catena una transazione gia' firmata da un nodo."""
        with self.lock:
            receipt = self.w3.eth.wait_for_transaction_receipt(self.w3.eth.send_raw_transaction(raw_tx))
            if receipt.status != 1:
                raise ValueError("registrazione rifiutata dal contratto")
            self._note(receipt, label)
            return receipt

    def node_state(self, address):
        with self.lock:
            registered, jailed, start, end, credits = self.contract.functions.nodes(address).call()
        return {"registered": registered, "jailed": jailed, "layers": (start, end), "credits": credits}

    # --- lotti di sessioni ---------------------------------------------------
    def add_session(self, res):
        with self.lock:
            self.pending.append(session_leaf(res))
            return len(self.pending)

    def flush(self):
        """Registra tutte le sessioni in attesa con una sola transazione."""
        with self.lock:
            if not self.pending:
                return None
            leaves, self.pending = self.pending, []
            root, proofs = merkle_tree([leaf_hash(leaf) for leaf in leaves])
            work = {}
            for leaf in leaves:
                for address, units in zip(leaf[3], leaf[4]):
                    work[address] = work.get(address, 0) + units
            batch_id = self.contract.functions.batchCount().call()
            receipt = self._send(
                f"lotto {batch_id}: {len(leaves)} sessioni",
                self.contract.functions.recordBatch(root, len(leaves), list(work), list(work.values())),
                self.coordinator)
            for leaf, proof in zip(leaves, proofs):
                self.sessions[leaf[0].hex()] = {"batch": batch_id, "leaf": leaf, "proof": proof}
            return receipt

    # --- dispute -----------------------------------------------------------
    def accuse(self, session_hex, stage, accuser):
        s = self.sessions[session_hex]
        receipt = self._send(f"accusa allo stadio {stage}",
                             self.contract.functions.accuse(s["batch"], s["leaf"], s["proof"], stage), accuser)
        return self.contract.events.Accused().process_receipt(receipt)[0]["args"]["id"]

    def contest(self, accusation_id, accused):
        receipt = self._send(f"accusa {accusation_id} contestata",
                             self.contract.functions.contest(accusation_id), accused)
        return self.contract.events.Contested().process_receipt(receipt)[0]["args"]["arbiter"]

    def resolve(self, accusation_id, fraud, arbiter):
        label = "frode confermata dall'arbitro" if fraud else "accusa respinta dall'arbitro"
        return self._send(f"accusa {accusation_id}: {label}",
                          self.contract.functions.resolve(accusation_id, fraud), arbiter)

    def finalize(self, accusation_id, sender=None):
        return self._send(f"accusa {accusation_id}: frode confermata, nessuna contestazione",
                          self.contract.functions.finalize(accusation_id), sender or self.coordinator)

    def accusation(self, accusation_id):
        with self.lock:
            status, accuser, accused, arbiter, session, stage, deadline = \
                self.contract.functions.accusations(accusation_id).call()
        return {"status": STATUS[status], "accuser": accuser, "accused": accused, "arbiter": arbiter,
                "session": bytes(session).hex(), "stage": stage, "deadline": deadline}

    def mine(self, blocks):
        """Fa passare il tempo sulla catena locale."""
        with self.lock:
            self.tester.mine_blocks(blocks)

    def block_number(self):
        with self.lock:
            return self.w3.eth.block_number
