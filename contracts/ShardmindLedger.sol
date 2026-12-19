// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// Registro on-chain di Shardmind (prototipo, versione 2).
///
/// Sulla catena finiscono solo: chi sono i nodi, un'impronta per ogni LOTTO di
/// sessioni, i crediti e le dispute. Prompt, tensori e pesi restano fuori.
/// I crediti sono punti simulati: non sono un token e non si possono trasferire.
///
/// Dispute: chi accusa un nodo blocca una cauzione. L'accusato puo' contestare
/// entro CHALLENGE_BLOCKS blocchi; in quel caso un terzo nodo, estratto dal
/// contratto, ricalcola e decide. Chi ha mentito perde tutti i crediti.
///
/// LIMITI NOTI: il coordinatore e' creduto sul lavoro dichiarato nei lotti;
/// l'arbitro e' creduto sul verdetto; l'estrazione usa blockhash, che chi
/// produce i blocchi puo' influenzare. Una versione reale deve ridurre la
/// disputa a una singola operazione verificabile dal contratto.
contract ShardmindLedger {
    uint256 public constant STARTING_CREDITS = 100;
    uint256 public constant ACCUSATION_BOND = 50;
    uint256 public constant ACCUSER_REWARD = 50;
    uint256 public constant ARBITER_REWARD = 20;
    uint256 public constant CHALLENGE_BLOCKS = 5;

    enum Status { None, Open, Contested, FraudConfirmed, AccusationRejected }

    struct Node {
        bool registered;
        bool jailed;
        uint16 layerStart;
        uint16 layerEnd; // esclusa
        uint256 credits;
    }

    /// Una sessione cosi' come entra nell'impronta del lotto.
    struct SessionLeaf {
        bytes32 sessionId;
        bytes32 receiptsRoot;
        uint32 tokens;
        address[] route;
        uint256[] work;
    }

    struct Accusation {
        Status status;
        address accuser;
        address accused;
        address arbiter;
        bytes32 sessionId;
        uint32 stage;
        uint64 deadline;
    }

    address public immutable coordinator;
    bytes32 public immutable modelHash;
    uint16 public immutable totalLayers;

    mapping(address => Node) public nodes;
    address[] public nodeList;
    bytes32[] public batchRoots;
    Accusation[] public accusations;
    mapping(bytes32 => bool) public alreadyAccused; // (sessione, stadio)

    event NodeRegistered(address indexed node, uint16 layerStart, uint16 layerEnd);
    event BatchRecorded(uint256 indexed batchId, bytes32 root, uint32 sessions);
    event Accused(uint256 indexed id, bytes32 sessionId, uint32 stage, address indexed accused, address indexed accuser, uint64 deadline);
    event Contested(uint256 indexed id, address indexed arbiter);
    event FraudConfirmed(uint256 indexed id, address indexed cheater, uint256 burned);
    event AccusationRejected(uint256 indexed id, address indexed liar, uint256 burned);

    constructor(bytes32 modelHash_, uint16 totalLayers_) {
        coordinator = msg.sender;
        modelHash = modelHash_;
        totalLayers = totalLayers_;
    }

    function registerNode(uint16 layerStart, uint16 layerEnd) external {
        require(!nodes[msg.sender].registered, "gia' registrato");
        require(layerStart < layerEnd && layerEnd <= totalLayers, "layer non validi");
        nodes[msg.sender] = Node(true, false, layerStart, layerEnd, STARTING_CREDITS);
        nodeList.push(msg.sender);
        emit NodeRegistered(msg.sender, layerStart, layerEnd);
    }

    /// Un nodo gia' registrato cambia la parte di modello che ospita, per
    /// esempio quando la rete viene riorganizzata. Crediti e stato restano.
    function setLayers(uint16 layerStart, uint16 layerEnd) external {
        Node storage n = nodes[msg.sender];
        require(n.registered && !n.jailed, "nodo non ammesso");
        require(layerStart < layerEnd && layerEnd <= totalLayers, "layer non validi");
        n.layerStart = layerStart;
        n.layerEnd = layerEnd;
        emit NodeRegistered(msg.sender, layerStart, layerEnd);
    }

    /// Registra un lotto di sessioni con una sola transazione: l'impronta di
    /// tutte le sessioni e il lavoro totale di ogni nodo.
    function recordBatch(bytes32 root, uint32 sessions, address[] calldata workers, uint256[] calldata work) external {
        require(msg.sender == coordinator, "solo il coordinatore");
        require(workers.length == work.length && sessions > 0, "dati incoerenti");
        for (uint256 i = 0; i < workers.length; i++) {
            Node storage n = nodes[workers[i]];
            require(n.registered, "nodo sconosciuto");
            if (!n.jailed) n.credits += work[i];
        }
        batchRoots.push(root);
        emit BatchRecorded(batchRoots.length - 1, root, sessions);
    }

    /// Accusa il nodo che ha eseguito lo stadio `stage` di una sessione.
    /// La prova dimostra che la sessione appartiene davvero a un lotto registrato.
    function accuse(uint256 batchId, SessionLeaf calldata s, bytes32[] calldata proof, uint32 stage)
        external returns (uint256 id)
    {
        require(batchId < batchRoots.length, "lotto sconosciuto");
        bytes32 leaf = keccak256(bytes.concat(keccak256(abi.encode(s.sessionId, s.receiptsRoot, s.tokens, s.route, s.work))));
        require(_verify(proof, batchRoots[batchId], leaf), "sessione non presente nel lotto");
        require(stage < s.route.length, "stadio inesistente");
        address accused = s.route[stage];
        Node storage accuser = nodes[msg.sender];
        require(accuser.registered && !accuser.jailed, "accusatore non ammesso");
        require(accused != msg.sender, "non puoi accusare te stesso");
        require(!nodes[accused].jailed, "nodo gia' escluso");
        require(accuser.credits >= ACCUSATION_BOND, "crediti insufficienti per la cauzione");
        bytes32 key = keccak256(abi.encode(s.sessionId, stage));
        require(!alreadyAccused[key], "gia' accusato per questo stadio");
        alreadyAccused[key] = true;
        accuser.credits -= ACCUSATION_BOND;
        uint64 deadline = uint64(block.number + CHALLENGE_BLOCKS);
        accusations.push(Accusation(Status.Open, msg.sender, accused, address(0), s.sessionId, stage, deadline));
        id = accusations.length - 1;
        emit Accused(id, s.sessionId, stage, accused, msg.sender, deadline);
    }

    /// L'accusato chiede un secondo parere: il contratto estrae un arbitro
    /// fra i nodi che ospitano l'intero modello.
    function contest(uint256 id) external {
        Accusation storage a = accusations[id];
        require(a.status == Status.Open, "accusa non aperta");
        require(msg.sender == a.accused, "solo l'accusato");
        require(block.number <= a.deadline, "tempo scaduto");
        uint256 n = nodeList.length;
        uint256 seed = uint256(keccak256(abi.encode(blockhash(block.number - 1), id)));
        for (uint256 i = 0; i < n; i++) {
            address c = nodeList[(seed + i) % n];
            // Puo' fare l'arbitro solo chi ospita tutto il modello: deve poter
            // ricalcolare il lavoro di qualunque stadio.
            Node storage candidate = nodes[c];
            if (c != a.accuser && c != a.accused && !candidate.jailed
                && candidate.layerStart == 0 && candidate.layerEnd == totalLayers) {
                a.arbiter = c;
                break;
            }
        }
        require(a.arbiter != address(0), "nessun arbitro disponibile");
        a.status = Status.Contested;
        emit Contested(id, a.arbiter);
    }

    /// L'arbitro ha ricalcolato lo stadio e dichiara chi aveva ragione.
    function resolve(uint256 id, bool fraud) external {
        Accusation storage a = accusations[id];
        require(a.status == Status.Contested, "accusa non contestata");
        require(msg.sender == a.arbiter, "solo l'arbitro estratto");
        nodes[a.arbiter].credits += ARBITER_REWARD;
        if (fraud) {
            _confirmFraud(id, a);
        } else {
            Node storage liar = nodes[a.accuser];
            uint256 burned = liar.credits;
            liar.credits = 0;
            liar.jailed = true;
            nodes[a.accused].credits += ACCUSATION_BOND; // risarcimento
            a.status = Status.AccusationRejected;
            emit AccusationRejected(id, a.accuser, burned + ACCUSATION_BOND);
        }
    }

    /// Se l'accusato non contesta entro la scadenza, l'accusa e' confermata.
    function finalize(uint256 id) external {
        Accusation storage a = accusations[id];
        require(a.status == Status.Open, "accusa non aperta");
        require(block.number > a.deadline, "tempo di contestazione non scaduto");
        _confirmFraud(id, a);
    }

    function batchCount() external view returns (uint256) { return batchRoots.length; }
    function accusationCount() external view returns (uint256) { return accusations.length; }
    function nodeCount() external view returns (uint256) { return nodeList.length; }

    function _confirmFraud(uint256 id, Accusation storage a) private {
        Node storage cheater = nodes[a.accused];
        // Chi bara perde tutto: i controlli sono a campione, quindi la penalita'
        // deve superare quanto si puo' guadagnare nelle sessioni non controllate.
        uint256 burned = cheater.credits;
        cheater.credits = 0;
        cheater.jailed = true;
        nodes[a.accuser].credits += ACCUSATION_BOND + ACCUSER_REWARD;
        a.status = Status.FraudConfirmed;
        emit FraudConfirmed(id, a.accused, burned);
    }

    function _verify(bytes32[] calldata proof, bytes32 root, bytes32 leaf) private pure returns (bool) {
        bytes32 h = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 p = proof[i];
            h = h <= p ? keccak256(abi.encodePacked(h, p)) : keccak256(abi.encodePacked(p, h));
        }
        return h == root;
    }
}
