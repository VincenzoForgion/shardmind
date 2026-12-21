# Shardmind

**An experiment: a blockchain where the nodes run one AI model together.**

Each node hosts a slice of a language model. A prompt travels through the nodes, every hop produces a signed receipt, and a smart contract records who did the work, awards credits and settles disputes. Running the model is the work the chain rewards.

This is an early prototype built in public. Everything below runs on a single machine.

## What works today

- **Split inference.** Qwen2.5 models split across separate node processes produce the same tokens as the intact model.
- **A model too big for one node.** Qwen2.5-1.5B (3.1 GB in FP16) fails to load in one node capped at 2 GB of GPU memory, and runs across two capped nodes.
- **On-chain ledger.** A Solidity contract on a local Ethereum chain stores the node registry, a Merkle root per batch of sessions, simulated credits and disputes. Prompts, tensors and weights stay off-chain. There is no token.
- **Catching cheaters.** A node that skips layers or runs degraded weights is caught by random recomputation, loses its credits and is removed.
- **Tolerance-based verification.** Honest nodes on different hardware do not produce identical numbers, so the check compares results within a tolerance. Measured on one machine: honest drift stays below 0.001 at the same precision, the mildest cheat tested starts at 0.064.
- **Disputes.** An accuser posts a bond; the accused can contest; a third node drawn by the contract recomputes. Whoever lied loses everything.
- **Secure channel.** TLS 1.3 between nodes, identities proven with the node's Ethereum key, and per-session route permits signed by the coordinator.
- **Node program.** A node creates its own key, joins with an invite, loads its slice, registers itself on-chain and contests accusations on its own.
- **Mixed hardware.** Nodes can run on a GPU or on the CPU. Each node reports its free memory and its measured time per layer, and the coordinator assigns layers so the model fits and the estimated time per token is lowest. A slow node is used only when the memory of the others is not enough.

## What is not solved

- **Different hardware.** The tolerance was measured on one machine (CPU versus one NVIDIA GPU). Other GPU vendors are untested, and the auditor must use the same precision as the node: with mixed precision the honest drift (0.0075) comes too close to the 0.01 limit.
- **Trust in the arbiter and the coordinator.** Disputes are not yet reduced to a single on-chain-verifiable step, and one coordinator routes all requests.
- **Real networks.** Never run across two physical machines. Latency over the internet is unmeasured.
- **Privacy.** Nodes can see the activations they process.
- **Not audited.** The security scheme uses standard primitives but has had no expert review.

## Run a node on a second computer (untested across real machines)

Needs Windows and Python 3.11. An NVIDIA GPU is used if present, otherwise the node runs on the CPU.

1. On the first computer run `Avvia rete (LAN).bat`, open http://127.0.0.1:8800 and copy the invite.
2. On the same computer run `Avvia nodo (LAN).bat` and paste the invite. When asked, offer only part of the memory, otherwise one large GPU can host the whole model and no second node is needed.
3. On the second computer download this repository into a short path such as `C:\Shardmind`, run `Installa.bat` (about 6 GB of downloads, with a hardware check before the model is fetched), then run `Avvia nodo (LAN).bat` and paste the same invite.
4. Allow Python through the Windows firewall on private networks on both computers.

## Ideas borrowed from other projects

No code was copied; these designs shaped ours.

- [Petals](https://github.com/bigscience-workshop/petals) (MIT): benchmark a node with single-token steps after a warm-up, and cost a route as compute per block plus a fixed time per hop.
- [exo](https://github.com/exo-explore/exo) (Apache-2.0): size a node by free memory, not total, and prefer fewer nodes.
- [prima.cpp](https://arxiv.org/abs/2504.08791) (MIT): choose the split that minimises time per token using each device's measured speed, not only its memory.
- [TOPLOC](https://arxiv.org/abs/2501.16007) (MIT): verify with a tolerance on recomputed activations, and treat a different precision as tampering.
- [Verde](https://arxiv.org/abs/2502.19405): narrow a dispute to a single operator. Not implemented here; it is the direction for removing trust in the arbiter.

The rest of this document is in Italian: setup, files, measurements and known limits.

---

# Note in italiano

## Come eseguirlo (Windows, Python 3.11)

Con doppio clic, dopo l'installazione:

- `Avvia rete.bat`: accende la rete senza nodi (profilo `mixed`: scheda grafica o processore). Poi apri http://127.0.0.1:8800.
- `Avvia nodo.bat`: accende un nodo che si unisce alla rete. Chiede quanta memoria offrire. Avvialo due volte per avere due nodi.
- `Avvia rete (LAN).bat` e `Avvia nodo (LAN).bat`: come sopra, ma fra computer diversi della stessa rete locale. Il nodo chiede l'invito mostrato nella pagina della rete.
- `Installa.bat`: prepara un computer nuovo a fare da nodo (ambiente Python, PyTorch, controllo di compatibilità, librerie e modello).
- `check_pc.py`: dice se la scheda grafica del computer è utilizzabile e quale parte del modello può ospitare.

Installazione e comandi da terminale:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install transformers safetensors huggingface_hub numpy psutil web3 eth-tester py-evm "eth-hash[pycryptodome]" py-solc-x
.\.venv\Scripts\python.exe download_model.py small
.\.venv\Scripts\python.exe download_model.py big
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe app.py                                  # modello piccolo su CPU, 4 nodi avviati da qui
.\.venv\Scripts\python.exe app.py --profile mixed --wait-for-nodes # nodi esterni su scheda grafica o processore, FP32
.\.venv\Scripts\python.exe app.py --profile big --wait-for-nodes   # solo schede grafiche, FP16, tetto di 2 GB per nodo
.\.venv\Scripts\python.exe node.py [--cpu] [--max-gb N]            # un nodo che si unisce alla rete
.\.venv\Scripts\python.exe test_capacity.py  # un nodo solo non regge il modello grande, due sì
.\.venv\Scripts\python.exe verify.py         # il modello diviso dà gli stessi token di quello intero?
.\.venv\Scripts\python.exe test_contract.py  # lotti, gas e dispute dello smart contract
.\.venv\Scripts\python.exe demo_net.py       # demo e misure da terminale (modello piccolo)
```

Se la cartella del progetto ha un percorso molto lungo, PyTorch per GPU non si carica: in quel caso i file `.bat` assegnano alla cartella la lettera `S:`. In una cartella dal percorso breve, come `C:\Shardmind`, lavorano sul posto.

## File

- `app.py`, `ui/index.html`: interfaccia web locale (domande al modello, nodi, crediti, registro).
- `node.py`: programma per chi vuole fare da nodo (crea la propria chiave, riceve i layer, si registra da solo).
- `shardmind/setup.py`: profili della rete (`small` su CPU, `big` su scheda grafica con tetto di memoria).
- `test_capacity.py`: prova del modello che non entra in un nodo solo.
- `drift_test.py`: quanto differiscono i risultati fra processore e scheda grafica, e quanto si allontana chi bara.
- `test_tolerance.py`: i controlli con tolleranza non accusano i nodi onesti e scoprono tre tipi di baro.
- `sim_network.py`: misura la velocità con ritardi di rete simulati fra i nodi.
- `shardmind/secure.py`: canale cifrato con identità verificata e permessi di percorso.
- `shardmind/planner.py`: decide quali layer affidare a ogni nodo in base a memoria e velocità.
- `test_security.py`: prove di attacco (estraneo, impostore, intermediario, intercettazione).
- `shardmind/model.py`: uno stadio del modello (layer contigui) con la sua cache.
- `shardmind/network.py`: ricevute firmate e controlli sulle ricevute.
- `shardmind/wire.py`: protocollo fra nodi (TCP, intestazione JSON e tensori in byte grezzi).
- `shardmind/node_server.py`: il programma di un nodo.
- `shardmind/cluster.py`: avvio dei nodi, generazione e controllo attraverso la rete.
- `shardmind/ledger.py`, `shardmind/hashing.py`: collegamento alla catena locale, lotti e prove.
- `contracts/ShardmindLedger.sol`: lo smart contract (lotti, crediti, dispute).
- `verify.py`, `test_contract.py`, `demo_net.py`: test e demo.
- `results/`: risultati dell'ultima esecuzione.

## Cosa funziona oggi

- 10 prompt su 10 danno gli stessi token del modello intero (greedy, FP32, CPU, stessa macchina).
- Nessun nodo carica il modello intero: ognuno legge dal file solo i propri pesi.
- Un nodo che salta il proprio lavoro viene scoperto dal ricalcolo a campione, perde i crediti ed è escluso.
- Una ricevuta alterata viene rilevata da firma e impronta on-chain.
- Le domande si registrano a lotti: da circa 105.000 gas per una domanda sola a 876 gas ciascuna in un lotto da 100.
- Chi accusa blocca una cauzione; l'accusato può contestare e un arbitro estratto dal contratto ricalcola. Chi ha mentito perde tutti i crediti.

## Costo della rete, simulato (2026-12-21, sim_network.py)

Nodi sullo stesso computer, ma ogni collegamento ritarda i dati come una rete vera. Ritardo di sola andata per collegamento.

| Ritardo | 2 nodi su scheda grafica | 4 nodi su processore |
|---|---|---|
| 0 ms, stesso computer | 24,7 token/s | 11,7 token/s |
| 2 ms, Wi-Fi di casa | 22,8 | 8,8 |
| 10 ms, stessa città | 14,5 | 6,6 |
| 25 ms, stesso paese | 9,0 | 4,2 |
| 50 ms, Europa | 5,8 | 2,5 |
| 100 ms, altro continente | 3,5 | 1,4 |

- La rete costa, per ogni token, il ritardo moltiplicato per il numero di passaggi: 2 con due nodi, 6 con quattro (andata lungo la catena e ritorno). Misurato e previsto coincidono entro pochi millisecondi.
- Aprire una sessione costa diversi andata e ritorno in più (connessione cifrata e verifica d'identità per ogni collegamento): con 100 ms di ritardo il primo token arriva dopo 2-4 secondi.
- Con le pause di rete anche il calcolo sulla scheda grafica rallenta, da 40 a 84 ms per token: probabilmente la scheda riduce la frequenza quando resta inattiva fra un token e l'altro.
- È una simulazione: ritardo fisso, senza perdite di pacchetti né variazioni.

## Rete mista scheda grafica e processore (2026-12-19)

Profilo `mixed`: Qwen2.5-1.5B in FP32 (5,7 GB). Un nodo su RTX 4060 limitato a 3,5 GB e uno sul processore, sullo stesso computer.

- Il coordinatore ha affidato i layer 0-9 e il vocabolario al processore, i layer 10-27 alla scheda.
- Circa 5 token/s; il processore è il collo di bottiglia (8,9 ms per layer contro 3,5 della scheda in quel momento).
- Il lavoro del nodo su processore, ricalcolato dal revisore su scheda grafica, combacia con scarto 0,000006.
- Limite: un nodo veloce con molta memoria si prende tutto il modello; gli altri restano inutilizzati. Non c'è ancora un criterio per far lavorare tutti.

## Controlli con tolleranza (2026-12-18, drift_test.py e test_tolerance.py)

Scarto relativo rispetto al processore in FP32, sugli stessi sei layer e 180 passi:

| Nodo onesto | Scarto massimo | | Nodo che bara | Scarto minimo |
|---|---|---|---|---|
| Processore, un solo thread | 0,0000012 | | Pesi compressi a 8 bit | 0,064 |
| Scheda grafica FP32 | 0,0000024 | | Salta un layer su sei | 0,22 |
| Scheda grafica FP32 con TF32 | 0,00085 | | Salta l'ultimo layer | 0,24 |
| Scheda grafica FP16 | 0,0025 | | Salta tutti i layer | 0,49 |

- Il confronto esatto non regge: cambiando solo il numero di thread nessun risultato resta identico (0 su 180).
- Il revisore ora chiede al nodo ingressi e uscite, controlla che siano quelli firmati nelle ricevute (confronto esatto) e confronta il proprio ricalcolo con l'uscita del nodo entro uno scarto dell'1%.
- Regola: il revisore usa la stessa precisione dei nodi. Con precisioni diverse lo scarto di un nodo onesto arriva a 0,0075, troppo vicino al limite.
- Un nodo onesto che riceve dati sbagliati da un baro a monte non viene accusato.
- Limite: misure fatte su un solo computer. Mancano schede di altre marche e il confronto FP16 fra due schede diverse.

## Sicurezza delle connessioni (2026-12-18, test_security.py: 15 controlli su 15)

- Tutto il traffico fra coordinatore e nodi, e fra nodo e nodo, viaggia in TLS 1.3.
- Ogni parte dimostra di possedere la chiave Ethereum con cui è registrata; la firma è legata al certificato della connessione, quindi un intermediario viene scoperto.
- Un nodo accetta comandi solo dal coordinatore indicato nell'invito, e dati da elaborare solo dal nodo che lo precede in un percorso firmato dal coordinatore per quella sessione.
- Costo misurato: circa 1 ms per token sulla stessa macchina.
- Non provato: due computer fisicamente diversi. Lo schema usa primitive standard ma non è stato revisionato da esperti.
- La pagina web non ha autenticazione e resta visibile solo dal computer della rete.

## Modello più grande del singolo nodo (2026-12-18, test_capacity.py)

Qwen2.5-1.5B in FP16 pesa 3,09 GB. Ogni nodo ha un tetto di 2 GB sulla scheda grafica (RTX 4060).

- Un nodo solo: il caricamento fallisce per memoria insufficiente a 1,98 GB.
- Due nodi: 1,60 GB e 1,51 GB, entrambi sotto il tetto. Risposte identiche al modello intero 4/4, ricalcoli a campione 4/4, circa 30 token/s.
- Limite della prova: i due nodi condividono la stessa scheda grafica dello stesso computer. Il tetto è imposto dal programma, non da due macchine distinte.

## Misure del 2026-12-18 (demo_net.py, CPU i7-13650HX, FP32, 48 token, mediana di 3 prove)

Due esecuzioni dello stesso test nello stesso giorno hanno dato risultati molto diversi per il modello intero:

| Esecuzione | Modello intero | Quattro nodi |
|---|---|---|
| Prima | primo token 284 ms, poi 10,4 token/s | 206 ms, poi 11,1 token/s |
| Seconda | primo token 138 ms, poi 18,5 token/s | 228 ms, poi 9,6 token/s |

Quindi non si può ancora dire quanto rallenta la divisione: nella seconda esecuzione i quattro nodi vanno a circa metà velocità. Serve un benchmark ripetuto, a computer scarico e con alimentazione collegata.

Dati stabili fra le due esecuzioni:

- Quattro programmi separati danno gli stessi token del modello intero.
- Per ogni token i nodi impiegano 89-102 ms: calcolo 69-78%, impronte e firme 20-25%, rete locale 3-6%.
- Dati: 3,5 KiB per passaggio fra nodi, 6 passaggi per token (21 KiB).
- Memoria: 2,9 GB in totale; il nodo A ne usa 1,1 GB.
- Un nodo spento a metà risposta produce un errore esplicito in meno di 3 s, le cache vengono liberate e la richiesta successiva riesce.

## Limiti noti

- I nodi sono programmi separati ma sullo stesso computer (127.0.0.1): manca la prova su rete vera, dove ogni passaggio costa di più.
- La tolleranza dei controlli è tarata su un solo computer: va verificata su altre schede grafiche.
- Il contratto si fida del verdetto dell'arbitro e del lavoro dichiarato dal coordinatore: la disputa non è ancora ridotta a un'operazione verificabile on-chain.
- Revisore e arbitro sono identità diverse dai nodi ma gestite dal programma del coordinatore. Può fare l'arbitro solo chi ospita tutto il modello.
- Il programma del nodo richiede Python, le librerie e la cartella del progetto già presenti: non è ancora un installatore per estranei. La modalità fra computer diversi (LAN) non è stata provata su due macchine vere.
- La chiave del nodo è salvata in chiaro in `node_data/`.
- Il controllo è a campione (uno stadio su quattro per sessione): un baro può passare inosservato per più sessioni.
- La catena è locale e i crediti sono punti simulati, non un token.
- Le prestazioni non sono state misurate con un benchmark rigoroso.
