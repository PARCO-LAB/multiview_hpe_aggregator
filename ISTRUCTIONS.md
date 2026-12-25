# ISTRUCTIONS: contesto per lavorare su questo repo

Scritto l'11-12-2026, alla fine della sessione che ha messo in produzione il nuovo nodo edge (v6) e ha confrontato vecchio e nuovo nodo con l'aggregatore. È pensato per una nuova sessione di Claude Code (o per chi riprende il lavoro): spiega il sistema, i repo, come testare e come pubblicare.

**Prossimo obiettivo:** una nuova versione dell'aggregatore che usi anche i dati SMPL-X pubblicati dai nuovi nodi edge (sezione 8).

---

## 1. Repo, remoti e cartelle

| Cosa | Dove | Note |
|---|---|---|
| **Questo repo (aggregatore)** | `/home/emartini/multiview_hpe_aggregator` | `origin` = GitHub `git@github.com:PARCO-LAB/multiview_hpe_aggregator.git`, `master` = unico branch di lavoro (dal 23-12-2026 contiene `bevibe-aggregator` e `unify-main`): il lavoro nuovo va su branch creati da `master`. |
| Mirror GitLab dell'aggregatore | `gitlab.com/ice_laboratory/ice-equipment/opera4.0/befine/multiview_hpe_aggregator` | **Vecchio**: fermo al 19-05-2023 (`117e047`). Non è la fonte di verità. |
| **COMETH** (dipendenza) | `./COMETH` (clone di `git@github.com:PARCO-LAB/COMETH.git`, ignorato da git) | Va tenuto **a una revisione compatibile** (sezione 5). |
| **Nodo edge v2 (Python)** | `/home/emartini/mqtt_maeve_cpp`, branch `bevibe-edge-node` | Remoti: `origin` = GitHub `PARCO-LAB/mqtt_maeve_cpp` (ssh), `ice` = mirror GitLab `ice_laboratory/ice-equipment/opera4.0/befine/mqtt_maeve_cpp`. I tag git `v6`/`v7` = codice delle immagini `befine-edge:v6`/`v7`. Ha un suo `CLAUDE.md`: leggilo. |
| **Viewer** `befine-viewer` | `/home/emartini/befine-viewer`, branch `bevibe-viewer` | GitHub `PARCO-LAB/befine-viewer` (+ mirror GitLab identico). Pagina web 3D che mostra le camere (dal republisher) e l'uscita Kafka di questo aggregatore. Contesto nel suo `ISTRUCTIONS.md`. |
| Manifest Kubernetes di produzione | GitLab `ice_laboratory/ice-software/data-collection-architecture/ice-configuration` | `jetson_cluster/01_befine_edge.yml`, `jetson_cluster/02_befine_republisher.yml`, `80_befine_aggregator.yml`. `master` è protetto (serve un Maintainer): si lavora con merge request. **Il repo contiene credenziali in chiaro: non copiarle mai altrove.** |
| Registry immagini di produzione | `registry.gitlab.com/ice_laboratory/ice-software/data-collection-architecture/opera/befine-images/` | `befine-edge` (v1…v7, `republisher-25d`; v7 = v6 + fix di `smplx_ik._fraction` vicino a 180°, commit `34e9fb8`, fatta il 12-12-2026 con `crane append` di un solo livello su v6), `befine-aggregator` (v1…v9, `befine-republisher-25d`; v8 = nuovo aggregatore `bevibe_agg`, commit `dee18b1`, caricata il 14-12-2026; v9 = fit scheletrico, commit `5930ac0`, digest `sha256:e14acb5792dabe488baacd68fa75dfce47d88dcdff3e02eacf414336d3394c94`, caricata il 16-12-2026, non ancora in produzione), `befine-viewer`. |
| Docker Hub del laboratorio | `parcolab/images` (privato) | Nuovo nodo = `maeve-mqtt-befine2.0`, vecchio = `maeve-mqtt-befine1.0`. Aggregatore: `maeve-mqtt-befine-aggregator-ice1.0-x86` (vecchio), `maeve-mqtt-befine-aggregator-ice2.0-x86` (= v8), `maeve-mqtt-befine-aggregator-ice2.1-x86` (= v9, digest `sha256:e81ef3b0774dc8ed4e24c52433d80d28f592bd5124e0b6e002d28a7b79cb2849`; privato, contiene il modello SMPL-X e i prior). Password: chiederla all'utente con l'inserimento sicuro, mai salvarla. |
| Dataset Vicon BeFine | NAS montato in `~/nas` (`//parconas.di.univr.it/MAEVE`), cartella `~/nas/BEFINE/validation_04_02_2022/` | Sezione 6. |

L'utente GitLab è `DoctorMartins9` con ruolo **Developer** sul gruppo `ice_laboratory`: può pushare branch e immagini, non può pushare su branch protetti.

---

## 2. Il sistema in produzione (cluster ICE, progetto OPERA/BeFine)

```
ZED  ──►  nodo edge (Jetson)  ──MQTT──►  [republisher 2.5D]  ──MQTT──►  aggregatore  ──Kafka──►  consumatori OPERA
          befine-edge:vN                 befine-edge:republisher-25d     befine-aggregator:v6         + viewer
          pubblica befine/jetsonzedXX/3d   ripubblica befine/jetsonzedXX   legge .../3d (vedi sotto)
```

- **Jetson:** `jetsonzed03`…`09`, Xavier NX, JetPack 5.0.2 (L4T R35.1), IP `10.197.18.203-209`. Non sono raggiungibili da parco06/parco07. Girano in un cluster **K3s** (`--docker`). Il README in `ice-configuration/jetson_cluster/` dice che nel marzo 2025 il cluster era senza master dopo un blackout: lo stato attuale va chiesto al team ICE (Marco Panato, Carlo Tadiello).
- **Nodo edge (`01_befine_edge.yml`):** Deployment `befine-edge`, namespace `befine`, `replicas: 2`, `nodeSelector befine=true`, privilegiato. Monta `hostPath /home/jetson/parco/configuration` su `/mnt/nas`, dove stanno `config.ini` ed estrinseci della Jetson. Nessun `command`: parte con il CMD dell'immagine `./pub_kp3d -fconf /mnt/nas/config.ini` da `/mqtt_maeve_cpp_bin`.
  - `v5` = vecchio nodo C++ (trt_pose). `v6` = nuovo nodo Python, drop-in: stesso CMD, config, topic e formato. Il passaggio `v5 → v6` è la **MR !1** di `ice-configuration`, da far approvare e applicare al team ICE.
- **Broker MQTT:** RabbitMQ con plugin MQTT (MQTT 3.1.1, QoS 0), utente `befine` (credenziali nei config del cluster, non qui). Topic dei nodi: `befine/jetsonzedXX/3d`.
- **Republisher (`02_befine_republisher.yml`):** immagine `befine-edge:republisher-25d` (codice `tool/from_3d_to_25d.py` del 2023). Legge `befine/jetsonzedXX/3d` e ripubblica su `befine/jetsonzedXX` con la conversione "2.5D": ogni giunto viene spostato sul piano di profondità del bacino (nel frame camera, corretto per la gravità), poi riportato nel mondo. Usa `/mnt/nas/extrinsics.txt` e `/mnt/nas/intrinsics.txt` della Jetson.
- **Aggregatore (`80_befine_aggregator.yml`):** immagine `befine-aggregator:v6`, x86, costruita il 30-07-2024 dal commit `346fd94` di questo repo, CMD `python3 multip_aggregator.py --config /mnt/nas/config.ini --subscriber mqtt --log ERROR`, quindi l'aggregatore di default **COMETH**. Pubblica su Kafka `opera_data_human_pose_aggregator`.
  - **Attenzione:** l'immagine v6 è stata costruita con una modifica **non committata**: `ENABLE_PATCH_FOR_ICE = True` in `communication/mqtt_communication.py`. Con il flag attivo il subscriber aggiunge `/3d` a ogni topic della config, quindi **in produzione l'aggregatore legge direttamente l'uscita 3D dei nodi e il republisher 2.5D non è nel suo percorso**.
  - `befine-aggregator:v7` è più vecchia della v6 (16-07-2024, commit `68981dd`), nonostante il numero.
  - **Config di produzione** (ConfigMap `befine-aggregator-cm` in `80_befine_aggregator.yml`, montata come `config.ini`):
    - subscribe MQTT su `icerabbitmq.rabbitmq-system.svc.cluster.local:1883`, utente `befine`, topic `["befine/jetsonzed03", …, "befine/jetsonzed09"]`, a cui il flag aggiunge `/3d`;
    - publish Kafka `kafka-cluster-kafka-bootstrap.kafka.svc.cluster.local:9092`, topic `opera_data_human_pose_aggregator`, utente `befine-aggregator`, `SASL_PLAINTEXT` + SCRAM, `auth=true`;
    - `step-init=67`, `window=67`;
    - 1 replica, limiti 2 GiB / 1 CPU.

    Le password stanno in Secret Kubernetes e in chiaro nella ConfigMap: non copiarle.
- **Viewer (`81_befine_viewer.yml`):** immagine `befine-viewer:v3` (19-05-2023, x86), codice nel repo GitLab `ice_laboratory/ice-equipment/opera4.0/befine/befine-viewer`; il bridge è `complete_viewer_ts/republish.py`, l'app web è TypeScript/three.js. Il bridge Python legge da **due sorgenti** e inoltra tutto al browser via websocket (porta 31678), con l'interfaccia su `befine-viewer.10.197.18.10.nip.io`:
  - **MQTT `befine/#`** (`MQTT_TOPICS`, `convert: false`): ogni messaggio dei nodi e del republisher, inoltrato così com'è;
  - **Kafka `opera_data_human_pose_aggregator`**: l'uscita dell'aggregatore, convertita da `con` a `continuousState` (`format_conversion`).

  Quindi l'uscita Kafka dell'aggregatore **deve restare nel formato attuale** (`con` a 18 punti) per il viewer. Il viewer disegna per ogni camera la coda `befine/jetsonzedXX` (uscita del republisher), quindi il republisher serve ancora al viewer anche se l'aggregatore non lo usa. I topic SMPL-X dei nodi vengono ignorati dall'app web. Dettagli in `/home/emartini/befine-viewer/ISTRUCTIONS.md`.

---

## 3. Cosa pubblica il nodo edge v2 (input della nuova versione)

Riferimento completo: `/home/emartini/mqtt_maeve_cpp/README.md` § MQTT interface, e `bevibe_edge/payload.py`.

`[MQTT] format` nel `config.ini` della Jetson sceglie quali topic escono:

| `format` | Topic pubblicati |
|---|---|
| `legacy` (**default**, è quello attivo in produzione) | solo i topic del vecchio nodo: `<topic>` (`continuousState`), `<topic>/options`, dump `<topic>/options/*` |
| `smplx` | `<topic>/smplx` (un messaggio per frame), `<topic>/meta` (retained), `<topic>/status` (retained, last will), `<topic>/dump/*` |
| `both` | tutti e due gli insiemi |

In produzione `<topic>` = `befine/jetsonzedXX/3d`, quindi con `format=both` arriverebbero anche `befine/jetsonzedXX/3d/smplx` e `.../3d/meta`. **Per usare SMPL-X nel cluster serve aggiungere `format=both` nella sezione `[MQTT]` dei `config.ini` delle Jetson** (`/home/jetson/parco/configuration/config.ini`). Senza `format=both` i nodi pubblicano solo il formato vecchio.

**Decisione (utente, 11-12-2026): `format=both` si può attivare.** Va fatto sulle Jetson del cluster (non raggiungibili da parco06), insieme al team ICE. Il viewer si iscrive a `befine/#`, quindi riceverà anche i nuovi topic: prima di attivarlo, controlla che la sua app web ignori i topic che non conosce e che il traffico in più (un messaggio `smplx` per frame per camera) sia accettabile.

**Formato vecchio** (quello che l'aggregatore legge oggi):
```json
{"continuousState": [[[x,y,z], [], ... 18 voci ...], ...], "frame_id": 812, "timestamp": 1643975864711, "timestamp_pub": 1643975864790}
```
18 punti per persona in quest'ordine: nose, l/r ear, l/r shoulder, l/r elbow, l/r wrist, l/r hip, l/r knee, l/r ankle, neck, mid shoulders, mid hips (`util/constant.py: Joints`). `[]` = non misurato. Metri, frame mondo (con estrinseci), timestamp in **ms**. Il nuovo nodo li riempie con i keypoint misurati (RTMPose Halpe26 + profondità), non con giunti di modello.

**Formato SMPL-X** (`<topic>/smplx`, `version` 1):
```json
{"version": 1, "node": "...", "frame_id": 812, "timestamp": 1643975864711, "timestamp_pub": 1643975864790,
 "frame": "world",
 "people": [{"id": 3, "score": 0.93,
   "pelvis": [x,y,z], "global_orient": [3],
   "body_pose": [63], "left_hand_pose": [45], "right_hand_pose": [45], "jaw_pose": [3],
   "betas": [16], "expression": [10],
   "joints": [[x,y,z], ...],
   "keypoints": [[x,y,z,c], null, ...]}]}
```
- `id`: stabile finché la persona è tracciata **dal singolo nodo**; non è un id globale.
- `pelvis` e `global_orient` sono nel `frame` (mondo); le altre pose sono relative al giunto padre (axis-angle).
- SMPL-X neutro, `use_pca=False`, `flat_hand_mean=True`; `transl = pelvis - J0(betas)`.
- `joints`: giunti SMPL-X dopo la forward kinematics (55 di default); nomi e ordine in `<topic>/meta`.
- `keypoints`: i 26 keypoint Halpe26 **misurati**, `[x,y,z,confidenza]` nel `frame`, `null` se non misurati (nomi in `meta.keypoint_names`). Per la triangolazione e la fusione multi-vista conviene usare questi: i `joints` sono un modello adattato.
- `<topic>/meta` (retained): versione, `frame` (`world`/`camera`), matrice estrinseci, `joint_names`, `keypoint_names`, impostazioni SMPL-X, info camera.

Sulla precisione: i keypoint misurati del nuovo nodo hanno ~7 cm di errore mediano per camera, mentre i giunti SMPL-X ~13 cm. La differenza viene soprattutto dalla definizione dei giunti: quelli SMPL-X sono dentro il corpo, i marker Vicon sulla pelle.

---

## 4. Struttura di questo repo (aggregatore)

- `multip_aggregator.py`: entry point di produzione. Argomenti con `tap`: `--config`, `--subscriber mqtt|kafka|none`, `--publisher`, `--aggregator cometh|standard` (default `cometh`), `--enable-filter` (FLK in coda), `--single`, `--log`. Legge la config INI (`[SUBSCRIBE-COMMUNICATION]` con `topic` = lista JSON, `[PUBLISH-COMMUNICATION]` con `communicator=mqtt|kafka`, `[GENERAL]` `step-init`, `window`). Nota: la password del publisher viene letta con `[1:-1]` (toglie le virgolette).
- `core.py`, classe `Aggregator`, il percorso "standard":
  1. il loop si sveglia su `subscriber.event`;
  2. prende l'ultimo messaggio per coda (`get_skeletons_interval*`);
  3. filtra gli scheletri con `processable` (VALID_BOXES);
  4. fa la fusione spaziale (`fusion/spatial_fusion.py`: clustering per distanza, mediana);
  5. fa la fusione temporale (`fusion/temporal_fusion.py`: tracking + EMA/filtri);
  6. pubblica `{"timestamp", "con": [{"keypoints": 18x3, "body_id"}], "frame_ids"}`.
- `physics_aggregator.py`, classe `DynamicAggregator`, cioè COMETH:
  1. per ogni camera associa le misure ai modelli `DynamicSkeleton` con l'ungherese (distanza mediana dei giunti, soglia `LSA_TRESHOLD`);
  2. crea un modello nuovo per ogni misura non associata e cancella i modelli dopo `COMETH_TIMEOUT`. L'errore di distanza della camera conta meno lungo il suo raggio (`COMETH_DEPTH_TOLERANCE`, sezione 6.7). Un modello nuovo si pubblica se lo vedono due camere, o una per `COMETH_MIN_HITS` passi con una posa plausibile (altezza di bacino e caviglie); i doppioni entro `COMETH_MERGE_DISTANCE` vengono fusi, salvo che una camera li abbia visti entrambi nello stesso passo a più di `COMETH_SAME_DISTANCE`;
  3. scarta i punti sotto il pavimento e i giunti su cui una camera non concorda con le altre (`COMETH_MAX_DISAGREEMENT`);
  4. `fit_model`: IK convessa su un modello biomeccanico (`nimblephysics`, più il solver `COMETH/qp_solver.py` compilato con numba dal branch COMETH `fix-qpik`, `cvxpy` nelle revisioni precedenti; file `COMETH/bsm.osim`, `BODY12/BODY15*.xml`), usando solo 12 dei 18 punti (`self.mapping`);
  5. pubblica nello stesso formato `con`, senza il collo.
- `communication/`: `mqtt_communication.py` (subscriber/publisher live; `ENABLE_PATCH_FOR_ICE`, `KNOWN_CAMERA_POSITIONS`), `kafka_communication.py`, `simple_json_communication.py` (`BasicJsonCommunication`, sorgente offline da file JSON, usata dai test Panoptic), `json_communication.py` (vecchia).
- `fusion/`, `filter/` (FLK, Butterworth, Savitzky-Golay, tracker), `skeleton/skeleton.py` (classe `Skeleton` sui 18 punti), `util/constant.py` (`KEY_*`, `Joints`, `VALID_BOXES` del laboratorio ICE per topic), `util/GlobalOption.py` (tutte le soglie e le convenzioni d'asse).
- `sync_*_aggregator.py`, `OpenPTrack.py`, `run_*panoptic*`, `run_tests.bash`, `merge_json.py`, `to_viewer.py`: esperimenti offline del 2024-25 (dataset Panoptic, confronto con OpenPTrack / Carraro 2018).
- `tool/from_3d_to_25d.py`: il republisher 2.5D. `tool/json_publisher*.py`: replay di vecchie registrazioni in un formato diverso (chiavi `people`, `i`, timestamp in ns); **non** legge i `lam_*.json`.
- `bench/`: banchi di prova (sezione 6): `run.sh`, `replay.py`, `mosquitto.conf` comuni; `vicon/` (una persona, Vicon), `panoptic/` e `panoptic_<sequenza>/` (più persone, CMU Panoptic, sezione 6.4), ognuno con `cfg/` e `data/`; `panoptic_all.sh` (una configurazione su tutte le sequenze Panoptic); uscite in `bench/out/<banco>/` (ignorata da git). `deploy/chunked_push.py`: caricamento di immagini sul registry GitLab (sezione 7).

### Problemi noti e correzioni in `master` (da `unify-main`) (verificati il 23-12-2026)
1. **Percorso live MQTT:** corretto. `MqttCommunication.get_skeletons_interval_timestamp()` prende l'ultimo messaggio di ogni camera e scarta i precedenti, come la v6 (`get_skeletons_interval`). Non usa la regola offline di `BasicJsonCommunication` (solo i timestamp uguali al minimo), che in live darebbe una camera per passo. COMETH e standard girano live via MQTT sui banchi. `KafkaCommunication` è solo un publisher: non c'è un consumer Kafka.
2. **Assi:** il default è ora Z-up (`HEIGHT_AXIS=2`, `ARROW_UP=1`) per ICE, Vicon e i banchi live. `[GENERAL] height-axis` e `arrow-up` permettono override. Gli entry point offline `sync_*_aggregator.py` mantengono esplicitamente Y-down come default per gli esperimenti Panoptic e accettano override CLI.
3. **Suffisso MQTT:** `[SUBSCRIBE-COMMUNICATION] topic-suffix` controlla il suffisso, default vuoto. `/3d` legge direttamente i dati raw del nodo. `ENABLE_PATCH_FOR_ICE` resta solo come fallback per i vecchi chiamanti; `bench/run.sh` usa il campo INI quando disponibile e conserva il `sed` per revisioni storiche.
4. **Republisher 2.5D:** l'import in `tool/from_3d_to_25d.py` è corretto. Il banco continua a usare la copia del commit `117e047` per mantenere la conversione di produzione invariata.
5. **Shape dello standard:** gli input da 16 giunti vengono completati a 18 con NaN e le fusioni vuote usano la forma 18×3, così l'uscita resta coerente con Kafka.
6. **`json_aggregator.py` (offline vecchio) è stale:** non è allineato a `core.py` e va in crash con `--publisher none`.
7. **`VALID_BOXES` e `KNOWN_CAMERA_POSITIONS`** sono cablati per i topic `befine/jetsonzed0X`. Per altri dataset usa topic diversi (es. `befine/nx4`), così il controllo delle box viene saltato.
8. COMETH non pubblica il collo (indice 15): nelle valutazioni conta 12 giunti invece di 13.

---

## 5. Ambiente di sviluppo

Python **3.10** (il codice usa `X | None`). Versioni fissate da COMETH: `torch 1.13.1`, `nimblephysics 0.10.36`, `cvxpy 1.2.1`, `numpy 1.21.6`. Servono anche `scipy 1.10.1` (le scipy più nuove rompono `cvxpy 1.2.1`) e `paho-mqtt 1.6.1` (la 2.x cambia l'API). Ricetta usata (con `uv`, già installato in `~/.local/bin`):

```bash
cd /home/emartini/multiview_hpe_aggregator
uv venv -p 3.10 .venv
uv pip install -p .venv/bin/python torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv/bin/python nimblephysics==0.10.36 cvxpy==1.2.1 numpy==1.21.6 scipy==1.10.1 \
    scikit-learn==1.2.2 pandas==1.5.3 matplotlib kafka-python paho-mqtt==1.6.1 pykalman typed-argument-parser requests
uv pip install -p .venv/bin/python numba==0.56.4   # nuovo aggregatore, solver SMPL-X compilato (facoltativo)
```

Il `.venv` è già creato e funziona con `a5593b0` e COMETH `origin/main` `66ea904`: i test di costruttore e fitting usano nimblephysics 0.10.36, cvxpy 1.2.1 e le altre versioni fissate. Non installare pacchetti nel venv condiviso senza prima ripetere la verifica; con altre versioni `DynamicSkeleton()` può andare in core dump.

**COMETH**: `physics_aggregator.py` supporta entrambe le API. `a5593b0` re-esporta le classi dal root del clone; `origin/main` `66ea904` sposta il package Python in `COMETH/COMETH`, rimuove il re-export root, cambia i nomi predefiniti dei config in stem, rinomina `body_dict` in `bodies_name_translated` e usa `.matrix()` per le trasformazioni Nimble. `BODY15_constrained_3D.xml` resta nel package ed è scelto per mantenere l'ordine BODY12/BODY15 dell'aggregatore; il nuovo `COCO_constrained_3D.xml` ha un ordine diverso. L'adattatore ripristina anche la copia iniziale del modello Nimble necessaria a `estimate_scale()` nella nuova API. `parameters.py` è spostato da `utils/` a `COMETH/parameters.py`; i limiti `Q_LOWER_BOUND`, `Q_UPPER_BOUND` e `QDOT_*` hanno la stessa forma usata dall'aggregatore. `BODY12.xml` corregge il bone del polso destro da `RElbow` a `RRadius`; il file `bsm.osim` resta disponibile e `bsm_upper.osim` è aggiunto.

Revisioni verificate:
- `66ea904` (`origin/main`, marzo 2026): funziona con l'adattatore di `master` e il venv fissato;
- `a5593b0` (gennaio 2025): compatibile con l'API precedente;
- `a30895c` (30-07-2024): revisione vicina all'immagine di produzione v6.

`git -C COMETH switch --detach <rev>`. I Dockerfile `Dockerfile.ice.x86`, `Dockerfile.x86` e `Dockerfile.arm` non clonano né fissano COMETH: copiano il build context. Per un'immagine riproducibile, il context deve contenere il clone COMETH alla revisione verificata. Nessuna immagine è stata costruita in questo lavoro.

---

## 6. Test: banchi Vicon (`bench/vicon/`) e Panoptic (`bench/panoptic/`, sezione 6.4)

**Dati** (NAS): `~/nas/BEFINE/validation_04_02_2022/`
- `json_vicon/s{0,1,2}/<take>.json`: ground truth Vicon a 100 Hz, formato `con` con gli stessi 18 indici.
- `nx4/`, `nx5/`, `nx6/`: per ogni camera
  - `extrinsics_final.txt` (4x4 camera→mondo, metri, virgole);
  - `intrinsics*.txt`;
  - gli SVO ZED di 3 soggetti × 12 take: `lam_s{0,1,2}_{lift,sit,walk,multiperson,...}_zed.svo`;
  - per `s0_lift` l'uscita del vecchio nodo, `lam_s0_lift_zed.json`.
- `images/nx{4,5,6}/`: frame estratti di `s0_lift` (`index.csv` con timestamp epoch ns, `color/`, `depth_u16/`, `intrinsics.csv`), HD2K 2208×1242.
- Il mondo Vicon ha Z verso l'alto. Le tre camere hanno timestamp sincronizzati.

**Registrazioni del nuovo nodo** su `s0_lift` (mondo Vicon) in `bench/vicon/data/`, per ogni camera tutti e tre i flussi di `format=both`, dalla stessa esecuzione. **I dati dei banchi non sono in git e non vanno pushati** (decisione dell'utente, 11-12-2026): `.gitignore` li esclude, in git c'è solo il `README.md` di ogni `data/`. Su parco06 sono già nella cartella locale di questo repo; altrove si rigenerano con i comandi del README (servono NAS e GPU).
- `nxN_s0_lift_new.json`: formato vecchio (`continuousState`), il topic `.../3d`;
- `nxN_s0_lift_smplx.json`: messaggi `.../3d/smplx` (parametri SMPL-X, 55 giunti, 26 keypoint Halpe con confidenza);
- `nxN_meta.json`: messaggio `.../3d/meta` (nomi di giunti e keypoint, estrinseci, K).

Formati e comando per rigenerarle: `bench/vicon/data/README.md` e sezione 6.3.

**`bench/vicon/cfg/`**: `cameras` (nomi delle camere, nell'ordine dei file passati a `run.sh`), `E_nxN.txt`/`K_nxN.txt` per il republisher (estrinseci e K puliti; `genfromtxt` non digerisce le virgole finali dei file originali), config dell'aggregatore (topic `befine/nx4..6`, publish MQTT su `befine/aggregated`). Le config dei republisher le genera `run.sh`; mosquitto (porta 18831) è in `bench/mosquitto.conf`.

### 6.1 Eseguire

```bash
cd /home/emartini/multiview_hpe_aggregator
B=bench/vicon; R=bench/run.sh; V=~/nas/BEFINE/validation_04_02_2022
NEW="$B/data/nx4_s0_lift_new.json $B/data/nx5_s0_lift_new.json $B/data/nx6_s0_lift_new.json"
OLD="$V/nx4/lam_s0_lift_zed.json $V/nx5/lam_s0_lift_zed.json $V/nx6/lam_s0_lift_zed.json"

REV=346fd94 RAW3D=1 $R vicon prod-new $NEW     # come in produzione (v6): legge .../3d, niente 2.5D
REV=346fd94 RAW3D=1 $R vicon prod-old $OLD
REV=117e047 CONVERT=false $R vicon agg23-new $NEW   # aggregatore 2023 senza 2.5D (il codice 2023 non ha RAW3D)
$R vicon wip-new $NEW                           # working tree di questo repo

# con i flussi SMPL-X (format=both): coppie topic=file in più dopo i tre file
EXTRA=""; for n in 4 5 6; do EXTRA="$EXTRA befine/nx$n/3d/smplx=$B/data/nx${n}_s0_lift_smplx.json befine/nx$n/3d/meta=$B/data/nx${n}_meta.json"; done
$R vicon wip-smplx $NEW $EXTRA
# opzioni: RAW3D=0 + CONVERT=true|false (passa dal republisher, con o senza 2.5D), AGGREGATOR=standard|cometh,
#          AGG_ARGS="--enable-filter", IMAGE=<immagine docker> per far girare un'immagine pubblicata

.venv/bin/python ../mqtt_maeve_cpp/tool/eval_aggregator.py \
    --vicon $V/json_vicon/s0/lift.json \
    --aggregated prod-new=bench/out/vicon/prod-new_agg.jsonl prod-old=bench/out/vicon/prod-old_agg.jsonl \
    --single new-nx4=$B/data/nx4_s0_lift_new.json old-nx4=$V/nx4/lam_s0_lift_zed.json
```

`run.sh` fa questo:
1. avvia mosquitto in Docker (`eclipse-mosquitto:2`, network host);
2. avvia un republisher per camera (codice del 2023) e l'aggregatore, da una copia della revisione scelta, con `COMETH` collegato. Genera una copia INI impostando `topic-suffix` da `RAW3D` e gli assi Z-up per i banchi live. Nelle revisioni vecchie applica ancora il `sed` a `ENABLE_PATCH_FOR_ICE` e agli assi;
3. ripubblica le registrazioni al ritmo originale (`replay.py`, ~30 s). I file con un solo oggetto JSON (`meta`) vengono pubblicati una volta, retained, prima del flusso, come fa il nodo all'avvio;
4. registra `befine/aggregated` in `bench/out/<banco>/<label>_agg.jsonl`; log nella stessa cartella.

`eval_aggregator.py` sincronizza ogni serie con il Vicon (offset che minimizza la mediana) e stampa errore mediano, MPJPE, PCK@10/20 cm e copertura. Con più persone in un messaggio usa quella con più giunti validi.

### 6.2 Risultati di riferimento (`s0_lift`, errore mediano, PCK@10 cm)

| Catena | Vecchio nodo | Nuovo nodo |
|---|---|---|
| camere singole nx4 / nx5 / nx6 | 23,2 / 12,2 / 19,6 cm | 7,8 / 6,9 / 6,9 cm |
| aggregatore 2023 (`117e047`, standard) con 2.5D | 16,5 cm (17%) | 12,3 cm (33%) |
| aggregatore 2023 senza 2.5D | 12,0 cm (36%) | **5,9 cm (79%)** |
| **produzione: immagine v6 (COMETH, raw 3D)** | **15,4 cm (20%)** | **9,9 cm (50%)** |
| codice v6 (`346fd94`) fatto passare dal 2.5D (non in produzione) | 24,7 cm (8%) | 15,9 cm (21%) |

Valori per giunto: `bench/vicon/reference/2026-12-11_s0_lift.json`. Le etichette `v6image(raw3d) run1/run2` sono due giri della stessa catena di produzione.

- **Riprova con le registrazioni attuali (11-12-2026, dopo l'aggiunta dei flussi SMPL-X):** aggregatore 2023 senza 2.5D 5,8 cm (79%), produzione v6 10,8 cm (45%). Stessa produzione con anche `smplx`/`meta` sui sotto-topic: 10,8 cm, identica. **`format=both` non disturba l'aggregatore di produzione** (si iscrive a `<topic>/3d` esatto).
- **Variabilità:** l'aggregatore lavora in tempo reale, quindi fra un giro e l'altro c'è circa 1 cm di differenza. Lo stesso codice v6 in locale ha dato 10,5–10,6 cm (nuovo) e 16,0–16,5 (vecchio). Confronta sempre più giri o più take.
- **Lettura:**
  - la fusione semplice sulle misure 3D del nuovo nodo (5,9 cm) batte ogni camera singola e COMETH (9,9 cm);
  - il 2.5D peggiora tutto con il nuovo nodo;
  - COMETH perdeva precisione perché l'IK si fermava dopo circa una iterazione, non per la definizione dei giunti: corretto, fa 5,2–5,3 cm (sezione 6.4).

### 6.3 Generare nuove registrazioni

Serve la GPU di parco06 (RTX 4090) e un ambiente con `onnxruntime-gpu`. Quello usato in questa sessione era temporaneo; si ricrea con un venv con `onnxruntime-gpu`, `numpy`, `scipy`, `opencv-python` più `pip install -r /home/emartini/mqtt_maeve_cpp/requirements.txt`. I modelli ONNX si scaricano da soli in `--models-dir`; il modello licenziato SMPL-X è in `~/collaborice_ws/src/human_smplx_estimator/human_smplx_estimator/multihmr/models/smplx/SMPLX_NEUTRAL.npz`.

```bash
cd /home/emartini/mqtt_maeve_cpp
python tool/record.py --frames $V/images/nx4 --extrinsics $V/nx4/extrinsics_final.txt --node nx4 \
    --smplx-model <SMPLX_NEUTRAL.npz> --models-dir <dir modelli> --preset lightweight \
    --out nx4_s0_lift_new.json --out-smplx nx4_s0_lift_smplx.json --out-meta nx4_meta.json
```
- Ogni uscita è facoltativa; tutte vengono dalla stessa inferenza, con le stesse funzioni di `payload.py` usate da `node.py`.
- Dal NAS ~3 minuti per camera (frame HD2K PNG); il primo avvio compila i motori TensorRT.
- TensorRT non è deterministico al bit: una nuova registrazione differisce di qualche cm su alcuni frame.
- Altri take (multiperson, walk, sit…) esistono solo come SVO: per estrarli serve lo ZED SDK (`pyzed`), che su parco06 non è installato. In alternativa si usa l'immagine x86 del nodo (`mqtt_maeve_cpp/Dockerfile.x86`), che legge SVO direttamente (`-fcamera file.svo`).
- Se un frame va in errore, `record.py` lo salta e scrive il traceback (come il nodo vero). Una volta (Kinect 8 di Panoptic) l'IK è divergente (valori ~1e37) e il giro successivo no: causa non trovata, segnalala se ricapita.

### 6.4 Banco multi-persona: CMU Panoptic (`bench/panoptic/`)

Il Vicon ha una persona sola. Per il tracking e le associazioni fra camere c'è il banco Panoptic: sequenza `170407_haggling_a1`, frame HD 3400–5200 (60 s), Kinect 6–10. Ci sono 3 persone, poi 2 escono, poi ne entrano 3 nuove. Dettagli, formati e comandi per rigenerare: `bench/panoptic/data/README.md`.

- **Adattatore:** `mqtt_maeve_cpp/tool/panoptic.py` (classe `PanopticKinectSource`, usata da `record.py --panoptic-kinect N --hd-range A B`). Produce colore, profondità registrata sul colore e K, come una camera vera. La registrazione è volutamente semplice: l'input non è perfetto, ma è lo stesso per ogni aggregatore.
- **Mondo:** metri, Z verso l'alto, pavimento a z = 0, come Vicon e ICE. Orologio: `univ_time` Panoptic in ms (non epoch).
- **Dati in `bench/panoptic/data/`** (gzip, solo in locale come quelli Vicon): GT, nuovo nodo (vecchio formato + `smplx` + `meta`) e vecchio nodo (uscite trt_pose del 2024 in `panoptic-toolbox/trtpose3D/`, convertite).
- **Valutazione:** `mqtt_maeve_cpp/tool/eval_multi.py`. Per ogni frame della GT prende il messaggio più vicino nel tempo (dopo un offset globale cercato in ±300 ms, entro `--max-dt` 100 ms) e abbina le persone con l'algoritmo ungherese (distanza media ≤ 0,5 m). Stampa DetRe/DetPr, cambi di ID, MOTA, e sulle persone abbinate errore mediano, MPJPE, PCK@10/20.

```bash
cd /home/emartini/multiview_hpe_aggregator
D=bench/panoptic/data; R=bench/run.sh; O=bench/out/panoptic
NEW=""; OLD=""; for n in 6 7 8 9 10; do NEW="$NEW $D/k${n}_new.json.gz"; OLD="$OLD $D/k${n}_old.json.gz"; done
REV=346fd94 RAW3D=1 $R panoptic prod-new $NEW          # produzione v6
REV=117e047 CONVERT=false $R panoptic agg23-new $NEW   # aggregatore 2023 senza 2.5D
$R panoptic wip-new $NEW                               # working tree
# flussi SMPL-X: EXTRA="befine/k6/3d/smplx=$D/k6_smplx.json.gz befine/k6/3d/meta=$D/k6_meta.json ..." dopo i 5 file
.venv/bin/python ../mqtt_maeve_cpp/tool/eval_multi.py --gt $D/gt.json.gz \
    --aggregated prod-new=$O/prod-new_agg.jsonl agg23-new=$O/agg23-new_agg.jsonl \
    --single k6=$D/k6_new.json.gz
```

**Risultati di riferimento (11-12-2026, un giro):**

| Catena | DetRe | DetPr | Cambi ID | MOTA | Errore mediano | PCK@10 |
|---|---|---|---|---|---|---|
| nuovo nodo, Kinect singole 6/7/8/9/10 | 89/78/79/79/79% | 95–100% | – | – | 4,9/6,0/5,1/5,1/6,2 cm | 64–79% |
| vecchio nodo, Kinect singole | 55–96% | 64–99% | – | – | 10,7–19,8 cm | 22–47% |
| **aggregatore 2023 (standard), nuovo nodo** | **96%** | **96%** | **7** | **91%** | **3,7 cm** | **91%** |
| aggregatore 2023, vecchio nodo | 94% | 85% | 29 | 77% | 11,8 cm | 40% |
| produzione v6 (COMETH), nuovo nodo | 37% | 97% | 107 | 34% | 17,3 cm | 32% |
| produzione v6, vecchio nodo | 29% | 96% | 85 | 26% | 24,0 cm | 7% |

- **COMETH v6 non regge il tempo reale con 3 persone:** in 60 s pubblica ~280 messaggi (~160 con persone) contro ~700 dell'aggregatore 2023, e logga `'NoneType' object is not iterable` a ogni finestra persa. Con `--max-dt 300` la recall sale all'86%, ma l'errore resta 17,6 cm e i cambi di ID 107: non è solo la frequenza. Il carico dipende dalla CPU: parco06 ha 8 core; la CPU del cluster ICE non è nota.
- I vecchi risultati offline in `panoptic-toolbox/results/*.csv` (HOTA, 2024-25: COMETH meglio di befine) vengono da script offline (`sync_*_aggregator.py`) e da un'altra metrica. Non sono confrontabili con questo banco, che gira in tempo reale come in produzione.
- La GT Panoptic è OpenPose triangolato, non marker: l'errore assoluto non è confrontabile col Vicon, i confronti fra metodi sì.

**Confronto live `master` (ex `unify-main`) (23-12-2026, input raw `/3d`, COMETH `origin/main` `66ea904`):**

| Catena | Vicon mediano | Vicon PCK@10 | Haggling DetRe | DetPr | Cambi ID | MOTA | Mediano haggling |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6 `346fd94` + COMETH `a30895c` (riferimento) | 10,2 cm | 49% | 42% | 97% | 120 | 38% | 13,9 cm |
| `unify-main`, COMETH (2 giri Vicon) | 9,3 cm | 55–56% | 35% | 97% | 161 | 30% | 22,5 cm |
| `unify-main`, standard | 5,8 cm | 80% | 98% | 97% | 328 | 88% | 3,8 cm |
| `bevibe_agg` | 5,9 cm | 79% | 97% | 99% | 0 | 96% | 3,5 cm |

- **Getter live:** la prima versione prendeva solo le code con timestamp identico al minimo, come `BasicJsonCommunication`. In live le camere non sono allineate al millisecondo, quindi ogni passo vedeva una sola camera: DetRe 12% per COMETH e 11% per standard. Ora il getter MQTT prende l'ultimo messaggio di ogni camera e scarta i precedenti, come la v6.
- **COMETH:** con `origin/main` gira in live al livello della v6. Su Vicon fa un po' meglio, su haggling ha recall simile ma errore più alto. Resta lento con più persone: 263 messaggi in 60 s. Nel log compaiono una volta `ARPACK error 3` e molte righe `Removed <giunto>` stampate da COMETH.
- **Standard (codice di `master`):** recall e precisione buone, ma 328 cambi di ID contro i 7–11 dell'aggregatore 2023 (`117e047`). È una regressione del tracking del 2024-25, non ancora indagata.
- **COMETH corretto (branch `cometh-fix` + COMETH `fix-qpik`, 23-12-2026, live, input `/3d`):**

  | Banco | DetRe | DetPr | Cambi ID | Mediano | PCK@10 |
  |---|---|---|---|---|---|
  | Vicon (2 giri) | – | – | – | 5,2–5,3 cm | 85% |
  | haggling (6 giri) | 99% | 98–99% | 0–6 | 4,0 cm | 92% |
  | ultimatum1, 7 persone (2 giri) | 100% | 99–100% | 1 | 5,1 cm | 89% |
  | sports1 | 100% | 97% | 2 | 5,3 cm | 93% |
  | build1 | 99% | 98% | 3 | 3,9 cm | 91% |
  | office1 | 100% | 100% | 2 | 3,7 cm | 95% |
  | office2 | 100% | 100% | 0 | 4,2 cm | 95% |

  - Tempo reale: circa 950 messaggi in 60 s su ogni sequenza (passo di 67 ms). Con 7 persone un passo dura circa 53 ms, quindi oltre non c'è molto margine.
  - Cause trovate: `qpIK` compilava un problema cvxpy per ogni combinazione di giunti visti (da cui la lentezza e `ARPACK error 3`); il criterio di arresto usava la media degli errori con segno e fermava l'IK dopo circa una iterazione (da cui l'errore alto).
  - Smentite: i limiti `QDOT_*` non erano usati (`MAXIMUM_VELOCITY` li sostituisce) e il filtro di Kalman non aveva effetto (tolto).
  - Senza numba i risultati sono identici, ma con 3 persone un passo dura circa 170 ms: in live numba serve.
- Il confronto con COMETH `a5593b0` è stato fatto solo con il getter vecchio. Le altre sequenze Panoptic non sono ancora state rifatte.

#### Altre sequenze Panoptic (`bench/panoptic_<sequenza>/`)

Cinque sequenze in più, stesse Kinect 6–10, 60 s ciascuna, stesso formato e stesso mondo di `bench/panoptic` (`170407_haggling_a1`). Finestre scelte dove ci sono più persone o più entrate/uscite; comandi per rigenerare nel `data/README.md` di ognuna (dati solo in locale).

| Banco | Frame HD | Persone | Difficoltà |
|---|---|---|---|
| `panoptic` (`170407_haggling_a1`) | 3400–5200 | 3, 6 identità | entrate/uscite |
| `panoptic_160422_ultimatum1` | 11573–13373 | 7 sempre | affollato, occlusioni |
| `panoptic_161029_sports1` | 1737–3537 | 0–2, 4 identità | movimenti veloci, entrate/uscite |
| `panoptic_161029_build1` | 7047–8847 | 2 | vicini, piegati/accovacciati |
| `panoptic_170915_office1` | 3452–5252 | 1 | controllo a una persona |
| `panoptic_170407_office2` | 2050–3850 | 1 | controllo a una persona (niente vecchio nodo) |

- Scartate: `161029_tools1` (i video Kinect 7–10 sul NAS sono danneggiati, si decodificano solo i primi frame; mancano anche i jpg di 8 e 10), `160906_band4` (senza `ksynctables`), `171204_pose1_sample` (senza Kinect).
- **Una configurazione su tutte le sequenze:** `[REV=... RAW3D=... AGGREGATOR=... AGG_ARGS=...] bench/panoptic_all.sh <etichetta> [new|old] [smplx]`. Lancia `run.sh` su ogni banco, valuta con `eval_multi.py` e stampa una riga per sequenza (`BENCHES="..."` per limitarle). ~75 s per sequenza.

**Risultati (11-12-2026, un giro, tempo reale su parco06):** DetRe / cambi ID / mediano.

| Catena | haggling (3) | ultimatum1 (7) | sports1 | build1 | office1 | office2 |
|---|---|---|---|---|---|---|
| nuovo nodo, Kinect singole (mediano) | 4,9–6,2 cm | 5,5–7,0 cm | 4,6–6,8 cm | 5,0–6,2 cm | 4,6–5,8 cm | 4,8–5,5 cm |
| vecchio nodo, Kinect singole (mediano) | 10,7–19,8 cm | 8,2–12,1 cm | 9,6–13,5 cm | 15,8–16,9 cm | 11,1–19,6 cm | – |
| aggregatore 2023, nuovo nodo | 94% / 11 / 3,7 cm | 52% / 122 / 5,3 cm | 91% / 34 / 5,1 cm | 94% / 11 / 3,9 cm | 99% / 1 / 3,5 cm | 99% / 0 / 4,2 cm |
| aggregatore 2023, vecchio nodo | 93% / 31 / 11,9 cm | 40% / 176 / 9,5 cm | 88% / 31 / 9,2 cm | 95% / 52 / 13,5 cm | 99% / 16 / 8,4 cm | – |
| produzione v6 (COMETH), nuovo nodo | 35% / 101 / 17,7 cm | 13% / 159 / 21,7 cm | 61% / 83 / 12,4 cm | 69% / 121 / 10,3 cm | 83% / 2 / 5,4 cm | 91% / 18 / 8,1 cm |
| produzione v6, vecchio nodo | 31% / 85 / 23,7 cm | 9% / 118 / 24,4 cm | 46% / 125 / 21,8 cm | 35% / 110 / 28,9 cm | 35% / 6 / 12,3 cm | – |
| nuovo aggregatore `bevibe_agg` (working tree 11-12 sera), `format=both` | 98% / 0 / 3,6 cm | 100% / 0 / 4,8 cm | 100% / 0 / 4,9 cm | 98% / 2 / 3,3 cm | 100% / 0 / 3,2 cm | 100% / 0 / 3,6 cm |
| `bevibe_agg` + uscita SMPL-X (11-12 notte), `format=both` | 98% / 0 / 3,6 cm | 100% / 0 / 4,8 cm | 100% / 0 / 4,9 cm | 98% / 2 / 3,3 cm | 100% / 0 / 3,2 cm | 100% / 0 / 3,6 cm |

- `bevibe_agg`: i keypoint live sono identici a quelli offline su tutte e 6 le sequenze, con e senza SMPL-X. Su ultimatum1 (7 persone), con SMPL-X attivo, il fit è saltato nel 25% dei passi (`smplx-max-backlog`) e la coda resta sotto i 42 messaggi. Senza il salto la coda arrivava a ~10.000 messaggi e la DetRe al 50%.
- Con 7 persone gli aggregatori vecchi non reggono il tempo reale: in 60 s il 2023 pubblica ~295 messaggi e COMETH ~60, contro i ~1000 del 2023 con 1–2 persone. `bevibe_agg` pubblica 1800 messaggi su ogni sequenza.
- Fra un giro e l'altro dello stesso banco i numeri in tempo reale cambiano un po' (aggregatore 2023 su haggling: 96%/7 il primo giro, 94%/11 questo).
- Gli offset trovati da `eval_multi` sono −20…−60 ms su tutte le sequenze (latenza della catena + sincronizzazione Kinect).

---

### 6.5 Banchi di generalizzazione: Human3.6M e Shelf (23-12-2026)

Vicon e Panoptic hanno in comune RTMPose-s e un sensore di profondità: un metodo può andare bene lì perché è tarato su quel sistema. Questi banchi cambiano camere, estimatore, tipo di errore e ground truth. Stessi formati di `bench/panoptic`, quindi funzionano `run.sh`, `sweep.py` e `panoptic_all.sh`.

| Banco | Camere | Ingresso | Ground truth | Camera singola (errore mediano) |
|---|---|---|---|---|
| `h36m_s9`, `h36m_s11` | 4 RGB, 1 persona | CPN + Ray3D (3D monoculare assoluto) | Vicon | 7,5–16,6 cm; 5,2–8,7 cm |
| `shelf` | 5 RGB, fino a 4 persone vicine | Multi-HMR (SMPL-X da una sola immagine) | annotata a mano | 10,3–22,6 cm |
| `panoptic*` con `old` | 5 Kinect | trt_pose invece di RTMPose | OpenPose triangolato | vedi 6.4 |

```bash
RAW3D=1 BENCHES="h36m_s9 h36m_s11 shelf" bench/panoptic_all.sh <label>                # live
.venv/bin/python bench/sweep.py 'bevibe:' 'mean:fusion.method=mean,track.filter=none' --bench h36m_s9 h36m_s11 shelf
```

- **Generazione:** `bench/make_h36m.py` e `bench/make_shelf.py`; scelte e comandi nelle intestazioni, limiti in `bench/<banco>/data/README.md`.
- **Regola d'uso:** servono per verificare, non per tarare. Le soglie si scelgono su Vicon e Panoptic. Un motore è utile se batte **la camera migliore** e **la media semplice** su ogni banco.
- **Shelf:** la ground truth non annota tutti in ogni frame. DetPr e MOTA valgono solo come confronto fra metodi.
- **Da non usare:** `HUMAN_MODEL/dataset/csv_openpose/3D_FCN` e `csv_trtpose/3D_FCN`: il bacino è copiato dal Vicon (errore 0,0 cm in quasi tutte le camere). Provato e scartato anche il dataset Campus: con immagini 360×288 Multi-HMR sbaglia la distanza di 0,4–1,5 m.

Primi risultati, offline con tempo ideale (errore mediano / medio, cm). "Prototipo" = rumore delle camere dentro l'IK + calibrazione online dei keypoint, non ancora nel repo:

| Banco | Camera migliore | Media semplice | COMETH `fix-qpik` | Prototipo COMETH | `bevibe_agg` |
|---|---|---|---|---|---|
| `h36m_s9` | 7,5 / 9,0 | 6,6 / 8,7 | 6,2 / 9,3 | 3,8 / 6,8 | 4,0 / 5,3 |
| `h36m_s11` | 5,2 / 6,4 | 4,5 / 6,0 | 6,5 / 7,0 | 3,5 / 4,2 | 3,0 / 3,6 |
| `shelf` | 10,3 / 13,3 | 9,2 / 10,2 | 9,7 / 12,4 | 6,6 / 8,9 | 6,6 / 7,5 |

- **COMETH attuale non supera l'esame:** su `h36m_s11` è peggio della camera migliore, su `shelf` è peggio della media semplice.
- **Persone doppie (cause in 6.6):** su `shelf` COMETH pubblica 5,6 persone per messaggio, `bevibe_agg` 3,8 (in scena sono al massimo 4 circa). Le soglie di associazione sono state scelte su camere con profondità.
- **Thread (corretto):** OpenBLAS divideva matrici piccole fra 8 thread e rallentava COMETH: 79 ms per passo contro 28 con un thread solo. Ora `multip_aggregator.py` imposta un thread per le librerie numeriche prima di caricare numpy; una variabile già esportata (`OPENBLAS_NUM_THREADS=8`) prevale. Live, 8 thread → 1:
  - `shelf`: 156–159 → 2–6 cambi ID, DetRe 81–82% → 100%, 294–326 → circa 780 messaggi;
  - haggling (3 giri alternati per parte): 112–119 → 2–6 cambi ID, circa 650 → 950 messaggi, mediana 4,2–4,5 → 4,0 cm;
  - `h36m_s11`: nessuna differenza (6,0–6,2 cm). L'errore medio ogni tanto passa da 7,6 a 9,4 cm con entrambi: varia fra un giro e l'altro.
- **Live con la correzione:** Vicon 5,1 cm; `h36m_s9` 6,6; `h36m_s11` 6,0–6,4; `shelf` 9,6; ultimatum1 (7 persone) 5,3 cm, 1 cambio ID, 929 messaggi.
- **Con trt_pose** (primi 30 s, COMETH attuale → prototipo, mediana): haggling 11,2 → 8,8, sports1 8,5 → 7,1, build1 14,5 → 9,3 cm. DetPr resta 60–75% su haggling e build1, sempre per persone in più.

### 6.6 Stesse scene, reti diverse (23-12-2026)

`bench/make_estimators.py` rigenera gli ingressi di Vicon e Panoptic con altre reti: stessi fotogrammi, camere, profondità e ground truth, cambia solo l'estimatore. Così ogni differenza dipende dalla rete.

| Rete | Tipo | Profondità | Camera singola, haggling (mediana; persone trovate) |
|---|---|---|---|
| `new` (RTMPose-s, nodo edge) | due stadi | camera | 5,1 cm; 81% |
| `yolo26s` (yolo26s-pose) | uno stadio | camera | 6,1 cm; 91% |
| `vitpose` (ViTPose-B, riquadri di yolo26s) | transformer | camera | 5,6 cm; 92% |
| `multihmr` (Multi-HMR 672-S) | modello SMPL-X | stimata dall'immagine | 19,1 cm; 83% |

`yolo26s` e `vitpose` passano dallo stesso `lifting.py` del nodo edge, con gli stessi parametri. Generate per `vicon`, `panoptic` (haggling), `panoptic_160422_ultimatum1` e `panoptic_161029_sports1`. Ultralytics è AGPL-3.0; anche la produzione ICE è ricerca accademica, quindi non è un ostacolo di per sé.

```bash
RAW3D=1 BENCHES=panoptic bench/panoptic_all.sh <label> yolo26s                                  # live
.venv/bin/python bench/sweep.py 'bevibe:' --bench vicon panoptic --src new yolo26s vitpose      # offline
```

Errore mediano / medio in cm, offline (haggling e Vicon interi, ultimatum1 e sports1 primi 30 s):

| Banco, rete | COMETH `fix-qpik` | Prototipo COMETH | `bevibe_agg` |
|---|---|---|---|
| Vicon, `new` | 5,3 / 6,7 | 4,9 / 5,9 | 5,0 / 6,5 |
| Vicon, `yolo26s` | 5,4 / 6,9 | 4,9 / 5,4 | 5,2 / 6,9 |
| Vicon, `vitpose` | 5,0 / 6,3 | 4,5 / 5,0 | 4,8 / 6,1 |
| Vicon, `multihmr` | 18,4 / 41,4 | 11,8 / 13,9 | 14,1 / 19,7 |
| haggling, `new` | 4,0 / 5,3 | 3,2 / 3,8 | 3,6 / 4,9 |
| haggling, `yolo26s` | 4,2 / 5,5 | 3,3 / 3,9 | 3,7 / 4,8 |
| haggling, `vitpose` | 3,8 / 5,2 | 2,8 / 3,6 | 3,3 / 4,3 |
| haggling, `multihmr` | 9,7 / 11,0 | 9,8 / 10,8 | 9,9 / 11,1 |
| ultimatum1, `new` | 5,2 / 7,0 | 4,7 / 5,9 | 4,8 / 5,8 |
| ultimatum1, `yolo26s` | 5,4 / 6,7 | 4,7 / 5,3 | 5,0 / 6,0 |
| ultimatum1, `vitpose` | 5,7 / 7,6 | 4,5 / 5,5 | 4,7 / 5,8 |
| sports1, `new` | 5,3 / 5,8 | 4,6 / 5,0 | 4,9 / 5,6 |
| sports1, `yolo26s` | 5,5 / 6,2 | 4,9 / 5,4 | 5,0 / 5,9 |
| sports1, `vitpose` | 5,4 / 6,4 | 4,5 / 4,9 | 4,7 / 5,4 |

- **Precisione dei giunti:** con le reti che usano la profondità la classifica fra i motori non cambia. Il prototipo dà la mediana e, tolto un caso, la media più basse.
- **Persone in più (DetPr), prima delle correzioni della sezione 6.7:** con COMETH su haggling 99% (`new`), 84% (`yolo26s`), 78% (`vitpose`); su ultimatum1 99%, 86%, 91%. `bevibe_agg` resta al 97–100%. Il prototipo non cambia nulla. Sono due difetti diversi:
  - **persone viste da una sola camera** (`yolo26s`, `vitpose`): bastano 3 rilevamenti di una camera per confermarle (`COMETH_MIN_HITS`). Su haggling quasi tutte sono oltre il bordo dell'area coperta: in parte persone vere appena uscite, che la GT non annota, in parte scheletri falsi (uno, con il bacino a 27 cm da terra, dura oltre 10 s). `bevibe_agg` chiede due camere;
  - **doppioni** (`multihmr` e `shelf`): le camere non concordano sulla distanza della persona e nascono due modelli a 0,4–0,5 m. Su `shelf` il 46% delle persone pubblicate ne ha un'altra a meno di 0,6 m, contro il 4% di `bevibe_agg`.
- **`multihmr` su Panoptic è un caso limite:** su ultimatum1 e sports1 anche `bevibe_agg` scende al 48% di DetPr. Serve a vedere come cede un motore, non a misurarne la precisione.
- **Live, `yolo26s` su haggling:** 955 messaggi, 4,2 cm, DetPr 83%, 1 cambio ID, come offline.

### 6.7 COMETH: persone inesistenti e doppioni (23-12-2026)

Due correzioni in `physics_aggregator.py` (branch `cometh-one-camera`), tarate solo su Panoptic. Le soglie sono in `util/GlobalOption.py`.

1. **Persone viste da una sola camera** (`confirm()`). Le false hanno altezze impossibili: caviglie a 0,6–1,5 m da terra, oppure bacino a 0,28 m con il busto dritto. Per essere pubblicato, un modello visto da una camera deve avere una posa plausibile per `COMETH_MIN_HITS` = 3 passi di fila: bacino fra 0,35 e 1,25 m, caviglia più bassa sotto 0,5 m. Con due camere basta un passo, e vale solo il limite alto: una persona già accucciata va bene. Dopo la conferma l'altezza non conta più, quindi chi cade o si sdraia resta pubblicato.
   - Aumentare i passi non serve: da 3 a 5 le persone false sono quasi le stesse e con una sola camera si perdono 1,5–4 punti di DetRe.
   - Limite noto: chi entra in scena già sdraiato o seduto a terra, visto da una sola camera, non viene pubblicato finché non si alza o non lo vede una seconda camera.
2. **Doppioni** (`depth_spread()`). Ogni camera sbaglia poco di lato (3–16 cm con tutte le reti) e molto lungo il raggio (2 cm con la profondità, fino a 1 m con `multihmr`). La distanza fra misura e modello, e fra modelli da fondere, ora conta meno lungo i raggi delle camere coinvolte (`COMETH_DEPTH_TOLERANCE`, stabile fra 0,5 e 0,75). Due modelli entro `COMETH_SAME_DISTANCE` (10 cm) si fondono sempre: è una persona rilevata due volte dalla stessa camera.
   - Servono le posizioni delle camere: `MqttCommunication` le legge dal topic `<topic>/meta` (retained) dei nodi edge con `format=both`, altrimenti usa `KNOWN_CAMERA_POSITIONS`, che ora vale anche con il suffisso `/3d`. Senza posizioni la distanza torna quella di prima.
   - Le costanti di `KNOWN_CAMERA_POSITIONS` differiscono fino a 0,7 m (camera 07) dagli estrinseci in `bench/ice_demo_7cam`: meglio `meta`.

Prima → dopo, offline (haggling primi 40 s, ultimatum1 25 s, con `multihmr` 15 s, `shelf` 40 s):

| Banco, rete | DetRe | DetPr | Cambi ID |
|---|---|---|---|
| haggling, `new` | 98,8 → 98,8% | 97,5 → 97,5% | 2 → 0 |
| haggling, `yolo26s` | 99,6 → 99,6% | 87,1 → 97,2% | 1 → 1 |
| haggling, `vitpose` | 99,4 → 99,4% | 79,5 → 97,4% | 1 → 1 |
| haggling, `old` (trt_pose) | 98,4 → 98,9% | 66,6 → 78,3% | 1 → 0 |
| haggling, `multihmr` | 98,6 → 97,4% | 42,3 → 83,7% | 13 → 5 |
| ultimatum1, `yolo26s` | 100 → 100% | 87,7 → 100% | 0 → 0 |
| ultimatum1, `vitpose` | 99,9 → 100% | 89,3 → 99,4% | 2 → 0 |
| ultimatum1, `multihmr` | 94,8 → 87,6% | 33,2 → 45,5% | 20 → 26 |
| `shelf` (controllo) | 100 → 100% | 25,8 → 37,3% (`bevibe_agg` 39,5%, GT parziale) | 11 → 1 |

- **Errore dei giunti:** invariato dove c'è la profondità. Con `multihmr` la mediana sale (haggling 9,8 → 11,9 cm): prima fra due doppioni la metrica sceglieva il più vicino, ora c'è una persona sola, media di camere che non concordano. Serve pesare le camere dentro `qpIK`.
- **Una sola camera accesa** (haggling e Vicon): DetRe identico a prima.
- **`shelf`:** persone pubblicate per messaggio 5,7 → 3,8; con un'altra entro 60 cm 49 → 6%.
- **Dati reali ICE** (`ice_demo_7cam`, 7 camere, senza GT): con una persona in scena 1,68 → 1,16 persone per messaggio e 13 → 4 identità. Gli extra rimasti vengono quasi tutti dalla camera 07. Con più persone 4,9 → 3,0 e 62 → 15 identità.
- **Tempo:** circa 0,5 ms in più per passo.
- **Live** (un giro per banco, posizioni da `meta`, nessun errore nei log): haggling `new` 4,0 cm, DetRe 99%, DetPr 99%, 0 cambi ID; haggling `vitpose` 3,8 cm, 100%, 98%, 0; `shelf` 9,8 cm, 100%, 37%, 1 cambio ID; Vicon 5,2 cm.

### 6.8 COMETH: pavimento nell'IK (23-12-2026)

Vincolo rigido dentro `qpIK` (COMETH branch `floor-constraint`, aggregatore branch `cometh-floor`): nessun giunto può scendere sotto il pavimento di più di `COMETH_FLOOR_MARGIN` = 5 cm (`inf` lo spegne). Il margine copre gli errori di calibrazione: su `shelf` la caviglia della GT sta a circa −3 cm. Senza il parametro `floor` di `qpIK` (altre revisioni di COMETH) l'aggregatore funziona come prima.

- **Solutore** (`solve_qp`): lo scarto dal pavimento è un'incognita in più con limite `s >= 0`, legata da una molla molto rigida. Una soluzione esiste sempre, anche se i limiti di velocità impediscono di risalire subito. Verificato contro SciPy su 1000 problemi. Se il metodo veloce entra in ciclo subentra `primal_active_set`, che sostituisce la discesa a coordinate.
- **Quando agisce:** solo su `build1` (persona accucciata), nell'11% delle pose con 5 camere e nel 28% con la sola k8. Quasi sempre la caviglia non è misurata da nessuna camera e il modello la mette fino a 40 cm sottoterra.
- **Effetto su quelle pose**, errore medio delle gambe: con la sola k8 11,8 → 9,5 cm; con 5 camere 17,6 → 17,6 cm (15,4 con margine 0). La caviglia sottoterra risale ma non si avvicina a quella vera (33,9 → 35,0 cm): il vincolo dice dove non può stare, non dove sta.
- **Media di scena:** invariata su tutti i banchi, compreso `shelf`.
- **Punti misurati sotto quota zero:** restano scartati. Tenerli non cambia nulla su `build1`.
- **Auto-collisione: provata e non inserita.** Prototipo a molle dentro l'IK (avambracci-busto, tibia-tibia), peso relativo a un punto visto da una camera. Con peso 1 l'errore non cambia (±0,2 cm) e con più camere le compenetrazioni restano quasi tutte (ultimatum1 24 → 23% delle pose). Con peso 10 calano, ma l'errore medio sale: ultimatum1 6,9 → 8,2 cm, haggling con la sola k7 10,7 → 12,2; migliora solo haggling a 5 camere (5,5 → 5,3). Con più camere le braccia compenetrate sono misurate nel 98–100% dei casi: il problema è nelle misure, non nella loro mancanza.

### 6.9 Prior da AMASS nel modello BSM: primi esperimenti (23-12-2026)

Dati: `~/nas/HUMAN_MODEL/AMASS_torque_nomuscles`, un CSV per sequenza con angoli, velocità, accelerazioni, coppie, scale dei segmenti e contatti. I 49 gradi di libertà hanno gli stessi nomi di COMETH ma **un altro ordine: allineare per nome**. Asse z in alto, angoli in radianti. Sono dati derivati da AMASS: solo ricerca, mai in git.

- **Limiti di COMETH stretti su schiena e torace:** `lumbar_extension` e `thorax_extension` sono a ±5°; il 97% e l'80% delle pose del campione stanno fuori.
- **Punti nascosti con una camera** (1768 casi, Panoptic): COMETH 34,9 cm, pose AMASS più simili 24,2, posa media 25,7.
- **Arto nascosto da 0,1 a 2 s** (446 sequenze, 137 soggetti, 38 di test; il resto del corpo è noto senza errore). Errore di polso / caviglia in cm:

| | 0,1 s | 0,2 s | 0,5 s | 1 s | 2 s |
|---|---|---|---|---|---|
| ultima posizione | 4,8 / 5,9 | 8,8 / 10,7 | 16,7 / 19,2 | 20,4 / 20,0 | 25,5 / 23,1 |
| solo prior | 24,3 / 18,3 | 24,1 / 19,0 | 24,4 / 18,5 | 24,8 / 19,2 | 24,3 / 18,8 |
| memoria + prior, incertezza appresa che cresce con la velocità | 2,2 / 2,5 | 7,0 / 7,7 | 15,8 / 15,0 | 19,6 / 16,6 | 21,5 / 17,8 |
| memoria + prior, incertezza dalle coppie | 4,5 / 3,4 | 8,6 / 8,8 | 17,3 / 16,9 | 20,2 / 17,6 | 22,8 / 18,6 |

- **Ipotesi scartata:** ricavare la crescita dell'incertezza dalle coppie, `M(q)^-1 S M(q)^-1`. È peggiore di una covarianza appresa dagli spostamenti in tutti i 10 casi, con le coppie dei file e con quelle ricalcolate; in validazione il suo peso ottimo è sempre zero.
- **Incertezza ottimista sui soggetti nuovi:** la regione al 90% contiene il vero nell'87–90% dei casi a 0,1 s e nel 79–81% a 2 s.

### 6.10 COMETH: telecamere, memoria e prior nello stesso problema, `mapIK` (23-12-2026)

> Dal branch `paper` di COMETH vale la versione 2 (§6.12): senza pavimento, inclinazione del bacino, dipendenza dalla velocità ed errore laterale 0,01 D. I numeri qui sotto sono della prima.

COMETH branch `pose-prior`, aggregatore branch `cometh-prior`. `mapIK` cerca la posa più probabile dati le telecamere, la posa precedente e il prior, ognuno pesato con la sua incertezza, dentro i limiti di posizione, velocità e pavimento. Resta un QP convesso per iterazione, risolto dallo stesso solutore di `qpIK`. **È spento di default**: si accende con `[GENERAL] cometh-prior=<file npz>`; senza, l'uscita è identica byte per byte a prima (vicon, panoptic, shelf).

- **Telecamere:** ogni punto ha una covarianza 3×3, precisa di lato (0,01 D) e larga lungo il raggio (0,02 + 0,005 D²), più 3 cm di errore comune. I punti lontani dalla posa pesano meno. Serve la posizione delle camere (messaggi `meta`); senza, l'incertezza è uguale in ogni direzione.
- **Memoria e prior:** gli angoli seguono un processo che dimentica la posa precedente e tende al prior, tanto più in fretta quanto più il giunto si muoveva. Un giunto nascosto parte da dov'era e arriva alla posa più coerente con i giunti visibili. Il prior è una gaussiana sugli angoli, più l'inclinazione del bacino rispetto alla verticale dati gli angoli.
- **Offset dei punti:** la distanza tra il punto della rete e quello del modello (massimo 8 cm) è un'incognita, imparata per ogni persona. I punti pubblicati la comprendono.
- **Limiti articolari:** con il prior si allargano fino all'intervallo 1–99% di AMASS (schiena e torace erano a ±5°).
- **Incertezza:** `covariance` dà la covarianza del risultato. Non è ancora pubblicata.

**Prior:** `COMETH/utils/train_pose_prior.py <dataset> <output.npz>` (circa un minuto dal NAS; 193 soggetti, 633 sequenze, pose anche specchiate). Il file sta in `~/.cache/cometh/pose_prior.npz`. Deriva da AMASS: solo ricerca, mai in git.

Errore medio (cm) offline, stessi istanti e persone per tutte le versioni. "Nascosto" = non misurato da nessuna camera.

| | visibili, tutte le camere | nascosti, tutte le camere | visibili, una camera | nascosti, una camera |
|---|---|---|---|---|
| `qpIK` | 6,5 | 26,9 | 8,9 | 36,3 |
| **`mapIK`** | **4,9** | **12,2** | **7,6** | **21,4** |
| senza memoria | 4,8 | 17,9 | 7,3 | 21,8 |
| senza inclinazione del bacino | 4,9 | 11,6 | 7,7 | 25,8 |
| senza prior* | 5,0 | 12,9 | 8,2 | 30,3 |
| camere uguali in ogni direzione* | 5,2 | 11,8 | 7,6 | 26,8 |
| senza offset* | 5,5 | 12,5 | 8,2 | 27,3 |

\* misurate prima di aggiungere l'inclinazione del bacino: vanno confrontate con la riga "senza inclinazione". I punti nascosti con tutte le camere sono pochi (325): differenze di 1 cm non contano.

- **Parametri** (`MAP_*` in `parameters.py`) scelti su Vicon e Panoptic `new`, le scene della tabella.
- **Verifica su 17 scene non usate per la scelta** (h36m, shelf, office1, altre reti): i visibili migliorano in tutte, in media 10,2 → 7,2 cm. h36m_s9 7,0 → 4,9; h36m_s11 11,4 → 3,6; shelf 12,9 → 9,5; panoptic vitpose 4,9 → 3,7; multihmr 14,6 → 9,4; vicon multihmr quasi uguale (14,3 → 13,9).
- **Nascosti con una camera** (1048 casi, Panoptic): 21,7 cm contro 28,7 delle pose AMASS più simili e 27,6 della posa media. Le caviglie restano poco peggio della posa media (20,2 contro 18,5).
- **Tremolio** (differenza seconda media della posa): dimezzato, per esempio 4,7 → 2,2 cm su haggling.
- **Incertezza:** la regione al 90% contiene il vero nel 90–99% dei casi per i punti visibili con reti che hanno la profondità, ma solo nel 53–81% con multihmr (profondità stimata da RGB), nel 62% con `old` e nel 74% per i punti nascosti con una camera. Lì è ottimista.
- **La memoria** serve con più camere (nascosti 17,9 → 12,2). Con una sola non aiuta, e i visibili sono un po' meglio senza.
- **Persone in più:** la precisione cala in alcune scene (panoptic `old` 84 → 79%, ultimatum1 vitpose 98,6 → 95,2, sports1 multihmr 52,5 → 48,0). Su `old` e vitpose le persone in più c'erano già, quasi tutte viste da una sola camera, ma alcune durano di più. Associazione e fusione dei doppioni usano ancora la regola di §6.7, non la covarianza nuova.
- **Tempo:** 63 contro 54 ms per passo con 7 persone, un thread (camere a 67 ms).
- **Dal vivo** (`RAW3D=1 PRIOR=<npz>` con `bench/run.sh` o `bench/panoptic_all.sh`; una corsa per versione, errore mediano `qpIK` → `mapIK`): Vicon 5,2 → 4,6 cm, haggling 4,0 → 3,1, ultimatum1 5,2 → 4,5 (scambi di identità 1 → 0). Nessun errore nei log. Con le 7 persone di ultimatum1 i messaggi calano da 916 a 833 (−9%): lì il tempo di calcolo è al limite.

### 6.11 COMETH: solo telecamere RGB calibrate, `cometh-rgb` (24-12-2026)

COMETH branch `rays`, aggregatore branch `cometh-rgb`. L'ingresso sono i punti 2D della rete, senza profondità: ogni punto è un raggio nello spazio. `ray_aggregator.py: RayAggregator` estende `DynamicAggregator`; `--aggregator cometh` non cambia (uscite identiche su sei prove).

- **Associazione:** distanza mediana dei giunti di un modello dai raggi di una persona, scontata nelle direzioni in cui il modello è incerto.
- **Persone nuove:** i raggi rimasti si raggruppano fra camere se passano a meno di 10 cm l'uno dall'altro (mediana sui giunti), si triangolano, e il risultato deve avere misure da corpo umano. Si pubblicano subito con tre camere d'accordo, dopo `COMETH_MIN_HITS` passi con due.
- **Posa:** `mapIK(..., rays=True)`. Ogni camera informa solo di traverso al proprio raggio; la distanza la danno le altre camere, la memoria e il prior. Il prior è obbligatorio.
- **Soglie** (`COMETH_RAY_*`) fissate a priori, mai tarate sui banchi.
- **Durata dei modelli:** un passo più lento di 100 ms ora conta come un passo (`remove_lost`, anche per l'ingresso 3D). Prima, con 7 persone dal vivo, ogni modello nuovo scadeva prima della seconda misura: 1733 scambi di identità.

**Messaggi** su `<topic>/2d`: `{"timestamp", "frame_id", "people2d": [{"score", "keypoints": 18×[u, v, confidenza] o []}]}`, pixel già corretti per la distorsione. Il messaggio `<topic>/3d/meta` deve avere `extrinsics` e `camera.K`. Gli edge node oggi non pubblicano i punti 2D: è da aggiungere in `mqtt_maeve_cpp`.

**Registrazioni 2D:** `bench/make_points2d.py <banco>` (yolo26s e vitpose per vicon, panoptic*, shelf; punti CPN del laboratorio per h36m), 2–4 minuti per camera. Stessi fotogrammi e reti di §6.6.

```bash
PRIOR=~/.cache/cometh/pose_prior.npz AGGREGATOR=cometh-rgb BENCHES="panoptic" bench/panoptic_all.sh rgb yolo26s_2d   # h36m: cpn_2d
```

Errore medio (cm) offline, stessi istanti e persone. Le colonne 3D usano la stessa rete con la profondità, tranne dove segnato.

| | `qpIK` 3D | `mapIK` 3D | solo RGB |
|---|---|---|---|
| h36m_s9 (CPN) | 7,0 | 4,9 | **4,1** |
| h36m_s11 (CPN) | 11,4 | 3,6 | **3,3** |
| shelf (yolo26s, vitpose)* | 12,9 | 9,5 | **5,4** |
| vicon yolo26s / vitpose | 6,6 / 6,0 | **5,2 / 4,8** | 5,9 / 5,4 |
| haggling yolo26s / vitpose | 4,7 / 4,4 | **3,7 / 3,5** | 4,8 / 3,9 |
| sports1 yolo26s / vitpose | 6,2 / 7,8 | 5,5 / 5,2 | **5,0 / 4,6** |
| ultimatum1 yolo26s / vitpose | 7,6 / 7,9 | **5,4 / 5,0** | 5,7 / 5,4 |
| build1 yolo26s / vitpose* | 6,3 | 4,2 | 4,5 / **3,4** |

\* 3D di un'altra rete (Multi-HMR per shelf, l'edge node per build1): il confronto comprende la differenza fra le reti.

- **Lettura:** con sensori di profondità buoni la profondità serve ancora un po' (Vicon, haggling, ultimatum1). Con la profondità stimata da RGB è meglio ignorarla.
- **Persone:** recall 99,4–100%, precisione uguale o migliore del 3D, nessuno scambio di identità (shelf 0–1).
- **Numero di camere** (recall): con due 98% su h36m e haggling, 80–92% su sports1, 68–89% su ultimatum1; con tre 93–100%.
- **Una camera sola:** una persona nuova non nasce. `COMETH_RAY_SINGLE` la mette dove i piedi toccano il pavimento, ma sbaglia di 17–33 cm e crea persone false: spento.
- **Tempo:** 45 ms per passo con 7 persone, un thread.

Dal vivo via MQTT, una corsa per scena (yolo26s; CPN per h36m), nessun errore nei log:

| | errore mediano (cm) | recall / precisione | scambi di identità | messaggi |
|---|---|---|---|---|
| haggling | 3,6 | 100 / 99% | 0 | 956 |
| ultimatum1 (7 persone) | 4,8 | 100 / 100% | 0 | 937 |
| sports1 | 4,6 | 100 / 97% | 0 | 941 |
| build1 | 3,2 | 100 / 100% | 0 | 941 |
| h36m_s9 / s11 | 3,5 / 3,1 | 100 / 100% | 0 | 745 |
| shelf (verità parziale: la precisione non conta) | 4,1 | 100 / 40% | 1 | 780 |

Vicon con i soli punti 2D è misurato solo offline. L'ingresso 3D con `mapIK` su ultimatum1, riprovato dopo la modifica a `remove_lost`, dà 4,5 cm, 1 scambio e 812 messaggi (prima 4,5, 0 e 833, una corsa ciascuno).

### 6.12 Confronto con la letteratura per il paper (`bench/paper/`, 24-12-2026)

Aggregatore branch `paper-bench`, COMETH branch `paper`. Tutti i metodi partono dagli stessi punti 2D (o 3D) salvati e si misurano allo stesso modo (`common.py`, 12 giunti). 

Il metodo da proporre è la **versione 2** di `mapIK` (`mapik2`), qui sotto. La versione 1 (`mapik`) è quella dei test aperti per primi; le sue tabelle seguono più avanti.

#### Versione 2 (`mapik2`) e uscita offline (`mapik2-offline`)

**Cosa cambia**, scelto solo sulle scene di sviluppo (COMETH `b56e62e`, aggregatore `e7580a8`):

- tolti pavimento, inclinazione del bacino, oblio che dipende dalla velocità, rete sui giunti nascosti, limiti articolari appresi;
- tolto l'errore laterale che cresce con la distanza (`MAP_LATERAL_SD`). Resta quello lungo il raggio per le telecamere di profondità;
- gli altri parametri (oblio, scostamenti, robustezza, errore dei keypoint, correlazione) variati uno alla volta in RGB: differenze di pochi decimi di mm con tutte le telecamere, quindi lasciati com'erano. In 3D provati solo oblio e errore laterale.

L'ipotesi sull'errore laterale era nata guardando i test della versione 1. Per questo `mapik2` ha un **secondo test**, con scene mai usate e aperte dopo il commit: H36M S6 e S8 (la prima ripresa di ogni azione, 30 in tutto) e Panoptic `161029_tools1` (1–2 persone, Kinect 1–6: gli altri sono mancanti o danneggiati sul NAS).

**Offline** (`COMETH/smoother.py`, `methods/cometh.py --offline`): alternativa per le registrazioni, non la proposta principale. Cerca la sequenza di pose più probabile dati tutti i fotogrammi, anche i successivi (Gauss-Newton su tutta la sequenza, un passaggio avanti e uno indietro per iterazione), con gli stessi termini di `mapIK` e nessun parametro in più. Va confrontata con Pose2Sim, che filtra avanti e indietro. La prima stesura (una sola correzione lineare) sui vecchi test non migliorava l'errore; è stata sostituita guardando le scene di sviluppo, prima di aprire il secondo test (COMETH `0df5ca9`, aggregatore `b7c3688`).

**Secondo test**, errore medio (mm) / giunti entro 10 cm (%), ViTPose:

| | mapik2 | mapik2-offline | mapik | qpik | mean | rpt | mvpose | pose2sim |
|---|---|---|---|---|---|---|---|---|
| H36M S6+S8, 4 | 38,8 / 97,0 | **38,6 / 97,3** | 40,6 / 96,4 | 63,5 / 83,4 | 45,1 / 94,6 | 45,9 / 94,1 | 47,2 / 93,1 | 41,0 / 96,3 |
| H36M S6+S8, 3 | 43,7 / 95,4 | **43,1 / 95,8** | 46,7 / 94,3 | 68,0 / 81,6 | 52,2 / 90,9 | 56,6 / 89,4 | 66,4 / 75,1 | 52,2 / 92,2 |
| H36M S6+S8, 2 | 49,1 / 93,6 | **48,4 / 94,1** | 55,3 / 90,9 | 73,9 / 78,8 | 53,8 / 87,1 | 62,9 / 87,7 | – | 56,3 / 90,1 |
| tools1, 6 | 28,8 / 99,3 | 29,2 / **99,5** | 29,3 / 99,2 | 40,3 / 98,8 | 31,3 / 99,1 | 29,7 / 99,2 | 40,9 / 96,6 | **28,3** / 97,5 |
| tools1, 3 | 39,5 / 95,8 | 40,6 / **96,2** | **39,0** / 95,6 | 51,3 / 92,7 | 41,0 / 94,1 | 45,6 / 91,7 | 50,2 / 84,1 | 43,4 / 92,6 |
| tools1, 2 | 44,1 / 94,0 | 43,1 / **94,9** | 44,5 / 93,9 | 54,1 / 90,6 | **42,8** / 90,0 | 50,3 / 88,4 | 49,3 / 66,1 | 48,1 / 91,8 |

| tools1, Kinect (3D) | mapik2 | mapik2-offline | mapik | qpik | mean | openptrack |
|---|---|---|---|---|---|---|
| 6 | **29,9** / 98,3 | 30,4 / **98,5** | 30,7 / 98,1 | 42,6 / 96,4 | 33,6 / 97,1 | 93,5 / 67,6 |
| 3 | 36,0 / 95,9 | **35,7 / 96,1** | 36,4 / 95,7 | 52,4 / 90,9 | 44,6 / 91,1 | 98,5 / 62,2 |
| 2 | 43,4 / 94,2 | **42,3 / 94,6** | 45,8 / 93,2 | 68,3 / 78,4 | 66,7 / 79,7 | 111,7 / 57,1 |

- **Ripresa per ripresa** (`takes.py`, H36M S6+S8, 30 riprese, 4 / 2 telecamere): `mapik2` meglio di Pose2Sim di 2,2 / 7,1 mm e di RPT di 6,9 / 14,4 mm, in 30 riprese su 30; meglio di `mapik` di 2,1 / 6,7 mm (29 e 30 su 30). I soggetti però sono solo due.
- **Media semplice con 2 telecamere:** su tools1 ha un errore medio più basso, ma dà meno giunti e quelli mancanti non contano nell'errore.

**Primi test, a posteriori** (la modifica principale era stata suggerita da questi stessi test: vanno dichiarati così). RGB, ViTPose:

| | mapik2 | mapik2-offline | mapik | rpt | pose2sim |
|---|---|---|---|---|---|
| H36M S9+S11, 4 | 40,5 / **99,1** | **40,0** / 99,0 | 41,7 / 98,7 | 48,8 / 95,9 | 43,0 / 98,4 |
| H36M S9+S11, 2 | 52,2 / 94,2 | **51,0 / 94,7** | 56,0 / 92,1 | 69,6 / 87,7 | 60,3 / 90,6 |
| Shelf, 5 | **51,9** / 91,7 | 52,2 / **91,8** | 52,8 / 91,4 | 54,3 / 90,9 | 52,0 / 91,2 |
| Shelf, 3 | 53,6 / 90,8 | **53,5 / 91,0** | 54,5 / 90,3 | 61,3 / 88,3 | 56,2 / 89,9 |
| OpenCap, 5 | **36,7** / 97,1 | 37,2 / 97,0 | 36,9 / 97,0 | 38,3 / **97,5** | **36,7 / 97,5** |
| OpenCap, 2 | 39,9 / 93,1 | 40,0 / 93,3 | 40,8 / 92,9 | 41,9 / **93,9** | **39,5 / 93,9** |
| Panoptic, 10 | **39,6** / 97,6 | 39,8 / 97,6 | 40,5 / 97,5 | 39,9 / **97,7** | 40,5 / 97,1 |
| Panoptic, 5 | **42,9 / 97,4** | 43,0 / 97,4 | 44,6 / 97,1 | 45,4 / 96,3 | 44,8 / 96,6 |
| Panoptic, 3 | 45,0 / 95,0 | **44,2 / 95,4** | 46,6 / 94,6 | 58,8 / 86,7 | 54,3 / 90,1 |
| Panoptic, 2 | 77,4 / 77,8 | **75,8 / 78,6** | 77,5 / 77,4 | 109,8 / 57,8 | 98,7 / 69,2 |

Kinect (3D) con 10 / 5 / 3 / 2 telecamere: `mapik2` 41,4 / 43,3 / 49,0 / 78,0 mm, offline 43,3 / 43,7 / 48,4 / 77,9, `mapik` 42,1 / 44,6 / 51,6 / 76,1.

**Quando usare l'offline:** poche telecamere o giunti nascosti (Panoptic con arti nascosti, 2 RGB: 81,5 → 78,8 mm), e quando serve un movimento fluido (errore di accelerazione più basso nella maggior parte dei casi, di solito del 5–30%). Con molte telecamere l'errore medio resta uguale o peggiora un po'. Il caso peggiore è Panoptic con 10 Kinect: +1,9 mm, per salti di 15–25 cm in pochi istanti. Non è mancata convergenza: con 20 iterazioni i salti restano.

**Dove `mapik2` è peggiore di `mapik`:** Panoptic con 2 Kinect (+1,9 mm), arti nascosti con 2 RGB (+2,5 mm; serviva la rete) e punti 2D di Multi-HMR su Panoptic (153 contro 133 mm con 10 telecamere).

**Ablation di `mapik2`** (primi test, ViTPose, mm / %; `run_ablation.sh`):

| | RGB 5 | RGB 2 | nasc RGB 2 | 3D 5 | 3D 2 | OpenCap 2 | H36M S11 2 |
|---|---|---|---|---|---|---|---|
| completo | 42,9 / 97,4 | 77,4 / 77,8 | 81,5 / 76,4 | 43,3 / 97,2 | 78,0 / 80,9 | 39,9 / 93,1 | 49,9 / 95,1 |
| offline | 43,0 / 97,4 | 75,8 / 78,6 | 78,8 / 78,0 | 43,7 / 97,3 | 77,9 / 81,1 | 40,0 / 93,3 | 48,9 / 95,5 |
| senza memoria | 47,5 / 95,5 | 93,4 / 72,4 | 97,3 / 69,9 | 47,8 / 95,6 | 80,6 / 76,8 | 65,9 / 80,2 | 67,8 / 86,9 |
| senza prior | 43,1 / 97,4 | 83,1 / 75,8 | 87,2 / 73,4 | 43,7 / 97,1 | 82,4 / 79,5 | 39,6 / 93,1 | 57,1 / 91,3 |
| senza scostamenti dei keypoint | 50,1 / 96,0 | 84,1 / 75,2 | 87,1 / 69,3 | 51,9 / 94,6 | 82,4 / 76,3 | 39,8 / 92,9 | 49,2 / 94,7 |
| senza pesi robusti | 45,5 / 96,7 | 76,6 / 76,3 | 78,3 / 74,8 | 46,1 / 96,0 | 89,2 / 77,8 | 39,7 / 93,2 | 51,5 / 94,4 |
| senza confidenze | 44,0 / 97,3 | 77,9 / 76,4 | 83,3 / 74,7 | – | – | 40,0 / 93,0 | 52,5 / 93,8 |
| stesso peso in ogni direzione | – | – | – | 47,3 / 96,0 | 82,1 / 78,2 | – | – |
| senza profondità (solo raggi) | – | – | – | 45,4 / 97,0 | 105,7 / 64,8 | – | – |
| senza limiti articolari | 43,2 / 97,2 | 76,6 / 77,6 | 80,6 / 76,0 | 43,6 / 97,0 | 78,6 / 80,4 | 39,9 / 93,1 | 54,0 / 92,9 |
| senza correlazioni nel prior | 42,9 / 97,5 | 78,1 / 77,1 | 81,4 / 75,7 | 44,1 / 96,8 | 78,2 / 80,6 | 40,7 / 92,7 | 51,1 / 94,8 |

La memoria è la parte che conta di più; il prior con due telecamere; scostamenti e pesi robusti con cinque. Le correlazioni del prior contano poco (al massimo 1,2 mm).

**Dal vivo** (una corsa ciascuno, nessun errore nei log): `cometh-rgb` su ultimatum1 (7 persone, YOLO26s) 4,5 cm di mediana, nessuno scambio di identità, 953 messaggi (versione 1: 4,8, 0, 937). Vicon in 3D 4,3 cm di mediana (versione 1: 4,6).

```bash
METHODS=mapik EXTRA=--offline bench/paper/run_cometh.sh 4 "vitpose" all h36m_s6     # scrive mapik2 e mapik2-offline
.venv/bin/python bench/paper/report.py --only h36m_new,tools --metrics mpjpe,pck100,accel
# scene del secondo test: make_scenes.py panoptic2; make_h36m_full.py S6 S8, poi di nuovo con --first-takes
```

`mapik` (versione 1) si rifà dai commit congelati: aggregatore `2de6964`, COMETH `204c6e9`.

#### Più soggetti, altri tre metodi e calibrazione dell'incertezza (24-12-2026)

`mapik2` congelato, nessun parametro toccato dopo aver visto questi risultati.

**Cinque soggetti di H36M mai usati** (S1, S5, S6, S7, S8; la prima ripresa di ogni azione, 74 in tutto, sincronizzazione controllata per ripresa e telecamera). mm / % entro 10 cm, ViTPose:

| telecamere | mapik2 | mapik2-offline | mapik | qpik | mean | rpt | mvpose | pose2sim | cotton (offline) | kwon |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 40,6 / 98,4 | **40,5 / 98,5** | 42,6 / 97,7 | 58,1 / 87,9 | 46,4 / 95,9 | 46,8 / 95,7 | 49,0 / 94,3 | 42,6 / 97,7 | 43,3 / 97,6 | 57,4 / 91,1 |
| 3 | 45,5 / 96,5 | **44,7 / 96,9** | 49,8 / 94,3 | 62,9 / 86,0 | 53,6 / 92,0 | 58,1 / 90,6 | 65,9 / 77,1 | 52,9 / 93,4 | – | – |
| 2 | 50,6 / 94,3 | **49,4 / 95,0** | 57,0 / 90,9 | 67,6 / 83,7 | 54,0 / 88,1 | 64,2 / 88,2 | – | 57,0 / 91,0 | 52,4 / 94,2 | 77,6 / 79,2 |

Ripresa per ripresa (`takes.py`, media di YOLO26x e ViTPose; Cotton solo ViTPose), differenza di `mapik2` in mm e riprese in cui è migliore:

| telecamere | pose2sim | rpt | mean | mapik | cotton |
|---|---|---|---|---|---|
| 4 | -1,7 (71/74) | -5,6 (74/74) | -4,1 (72/74) | -1,6 (73/74) | -2,3 (58/74) |
| 3 | -8,1 (71/74) | -12,2 (73/74) | -6,3 (71/74) | -3,6 (71/74) | – |
| 2 | -8,9 (71/74) | -15,9 (73/74) | -3,4 (70/74) | -5,8 (74/74) | -2,1 (62/74) |

Il segno è lo stesso in ognuno dei cinque soggetti. Con YOLO26x e 2 telecamere la media semplice ha un errore medio più basso (50,8 contro 52,1 mm) ma l'84,7% dei giunti entro 10 cm contro il 92,9%: i giunti che non dà non contano nell'errore.

**Metodi aggiunti** (ambienti in `~/.cache/paper/`, tutte le scelte nell'intestazione di ogni file):

- `kwon.py` (Kwon, Tanke, Gall, ACCV 2020: filtro bayesiano a particelle con modello di moto appreso). Codice e pesi degli autori. Vuole le mappe di OpenPose: sono costruite dai nostri punti 2D, quindi è il loro metodo **adattato**, non la loro catena. Il paper non era scaricabile: i parametri vengono dal codice, non sono verificati sul testo.
- `cotton.py` (Cotton 2025, arXiv 2502.06486: distribuzione a posteriori sugli angoli di un modello biomeccanico, ottimizzata su tutta la registrazione). Modello e rete dal loro codice (AGPL, solo letto), l'ottimizzazione è **riscritta dal paper**. Una sola persona, a posteriori.
- `voxelpose.py` (Faster-VoxelPose, ECCV 2022). Codice e pesi degli autori, dalle immagini. Addestrato sulle camere HD 3, 6, 12, 13, 23 di Panoptic: sui Kinect è fuori dal suo dominio; `160422_ultimatum1` è tra le sue sequenze di addestramento (lo favorisce). Non è applicabile a H36M senza riaddestrarlo.

Panoptic, mm / % entro 10 cm; tra parentesi la % di persone inesistenti, se sopra 10. `mapik2` e `kwon` con ViTPose:

| scena, Kinect | mapik2 | pose2sim | kwon | voxelpose |
|---|---|---|---|---|
| office1, 5 | **28,2 / 100** | 30,6 / 99,2 | 34,6 / 99,9 | 37,6 / 95,8 |
| office1, 3 | **29,9 / 99,9** | 35,2 / 97,6 | 42,2 / 97,6 | 42,0 / 93,7 |
| office1, 2 | **44,1 / 96,4** | 49,6 / 92,4 | 54,6 / 90,2 | 51,3 / 92,8 (44) |
| office2, 5 | **42,5 / 97,6** | 43,0 / **97,6** | 49,4 / 95,8 | 66,4 / 91,0 |
| office2, 3 | **45,0 / 95,7** | 52,2 / 90,9 | 75,2 / 85,4 | 88,4 / 81,6 |
| office2, 2 | **67,3 / 85,4** | 75,6 / 76,6 | 96,9 / 70,6 | 115,1 / 67,0 (58) |
| haggling, 5 | **37,7 / 98,9** | 39,2 / 98,5 (19) | 43,7 / 96,9 | 44,8 / 95,7 |
| haggling, 3 | **37,7 / 97,4** | 48,5 / 90,5 (19) | 48,2 / 92,9 | 44,8 / 94,2 |
| haggling, 2 | **68,8 / 77,6** | 123,0 / 69,7 (21) | 89,9 / 60,7 | 85,2 / 68,3 (45) |
| ultimatum, 5 | **47,4 / 96,4** | 49,5 / 95,4 | memoria esaurita (9 GB) | 58,1 / 95,3 |
| ultimatum, 3 | **50,2 / 93,3** | 59,9 / 88,6 | 62,6 / 62,5 (23) | 66,0 / 87,6 (17) |
| ultimatum, 2 | **88,0 / 73,7** | 101,0 / 64,1 | 104,1 / 62,1 | 130,1 / 52,6 (39) |

Con le 5 camere HD di addestramento, su office2, VoxelPose fa 44,9 mm (mediana 19,8) contro 24,8 di `mapik2`. Con 5 o 10 Kinect trova però le persone meglio di tutti (F1 99,6 contro 98,3 e 95,5 di `mapik2`).

**Calibrazione dell'incertezza** (`calibration.py`; parametri in `calibration.json`, stimati solo sulle quattro scene `dev_*` e salvati nel commit `2fd58d0` prima dei test). La covarianza interna di `mapIK` è troppo larga dove le camere sono tante e troppo stretta in pochi casi. Quella calibrata è `scale[n] S + common² I`, con `n` le camere che hanno visto il giunto (0, 1, 2, 3 o più) e code di una t di Student. In COMETH la dà `keypoint_error()`; la stima della posa non cambia.

| test | errori dentro la regione al 50 / 90 / 95% |
|---|---|
| H36M, cinque soggetti, 4 / 2 telecamere | 48 / 90 / 95 e 58 / 92 / 96 |
| tools1, RGB, 6 / 3 / 2 | 72 / 97 / 99, 61 / 95 / 98, 66 / 97 / 99 |
| Panoptic (4 scene), RGB, 5 / 2 | 37 / 94 / 97 e 48 / 86 / 91 |
| Panoptic (4 scene), Kinect 3D, 5 / 2 | 43 / 95 / 97 e 51 / 85 / 90 |
| Panoptic con arti nascosti, RGB, 5 / 2 | 41 / 95 / 97 e 51 / 87 / 92 |

Confronto con gli altri metodi che danno un'incertezza, scene a una persona. "Margine": quanto lontano deve stare un robot perché l'errore lungo una direzione orizzontale lo superi l'1% delle volte, riscalando ogni metodo a posteriori alla stessa sicurezza:

| | regione al 95%, 4 camere | 2 camere | margine, 4 camere | 2 camere |
|---|---|---|---|---|
| mapik2 calibrato | 95% | 96% | 5,8 cm | 8,5 cm |
| cotton | 39% | 67% | 8,0 cm | 10,6 cm |
| kwon | 92% | 85% | 11,7 cm | 16,6 cm |

(H36M, cinque soggetti.) Qui le covarianze di Cotton e Kwon sono quelle del metodo, non calibrate, mentre la nostra lo è: **il confronto non è alla pari**. Con la stessa calibrazione per tutti e tre, stimata su S9 e S11 (`calibration.py fit h36m_five --on h36m_two --method ...`, modello `single`, che non usa quante camere vedono il giunto), quasi tutto il vantaggio su Cotton sparisce:

| calibrati sugli stessi dati | regione al 95%, 4 / 2 camere | margine, 4 camere | 2 camere |
|---|---|---|---|
| mapik2 | 94% / 92% | 5,8 cm | 8,5 cm |
| cotton (offline) | 92% / 93% | 6,4 cm | 8,7 cm |
| kwon | 97% / 91% | 9,9 cm | 14,6 cm |

Nel paper va usata questa tabella, non la precedente.

**Limiti da dichiarare:**

- **Contare le camere basta quasi sempre.** Una varianza fissa per ogni numero di camere che vedono il giunto (`views`, stimata allo stesso modo) copre altrettanto bene. La covarianza della posa aggiunge qualcosa con due camere RGB e occlusioni: margine più stretto del 14–17% su office2, haggling e ultimatum. Negli altri casi è alla pari, con 2 Kinect a volte un po' peggio.
- **Scene di Panoptic non del tutto indipendenti:** haggling e ultimatum1 sono altri minuti di sequenze usate per la calibrazione. Nuovi davvero sono office1, office2, tools1 e H36M; il guadagno con due RGB, tra questi, si vede solo su office2 (l'unico con molte occlusioni).
- **Persone che nessuna camera rileva:** la regione al 90% ne contiene il 15–35%. Attenzione: la classe è definita da rilevamenti a più di 60 px dalla verità, quindi è scelta in parte sull'errore stesso. Prima qui c'era scritto che lo scheletro segue i rilevamenti di un vicino: **era sbagliato**, vedi sotto.
- L'errore di ogni giunto è poco correlato con quello previsto (0–0,4 su Panoptic, negativo su H36M con 4 camere): lì domina la differenza tra il punto della rete e quello della verità a terra.
- La calibrazione vale per punti 2D simili a quelli di YOLO26 e ViTPose; non è stata provata con Multi-HMR.
- È un margine calcolato a tavolino: nessun robot, e nessuna garanzia ai fini delle norme di sicurezza.

```bash
METHODS=mapik EXTRA=--covariance bench/paper/run_cometh.sh 3 "vitpose" all h36m_s1       # scrive anche .cov.npz
.venv/bin/python bench/paper/calibration.py test h36m_five --method mapik2               # o cotton, kwon
.venv/bin/python bench/paper/report.py --only h36m_five,learned
```

`mapik2` è migliore di Kwon in 74 riprese su 74 (-16,6 mm con 4 telecamere, -27,2 con 2).

Attenzione alla RAM: Kwon con molte persone supera i 7 GB, e più metodi insieme hanno esaurito i 31 GB di parco06 e fatto chiudere anche T3 Code.

#### Persone mancanti e robot virtuale (24-12-2026)

**Scambi di persona: quasi non esistono.** Seguendo quali rilevamenti alimentano ogni scheletro (RGB, scene di sviluppo), quelli certi sono 43 istanti su circa 6300, in una sola registrazione (ultimatum, YOLO26s, k6+k10). Con 5 camere su `dev_sports` ce ne sono altri 363, con errore di 5–6 cm: probabilmente è l'identità nella verità a terra, non verificato. Gli errori gravi sono altri due: persone quasi del tutto coperte e localizzate male, e **persone che mancano dall'uscita**, che nessuna misura di copertura contava.

**Chi manca sta entrando.** Con due camere, una persona nuova compare solo quando la vedono entrambe. Secondi dall'ingresso, media (massimo) sulle coppie di camere, ViTPose (`entrances.py`; solo 12 ingressi in tutto; Pose2Sim su Campus gira con una coppia su tre, con le altre va in errore):

| scena | ingressi | la vede una camera | mapik2 | pose2sim | rpt | mvpose |
|---|---|---|---|---|---|---|
| panoptic_haggling | 3 | 0,1 (0,6) | 0,8 (1,3) | 0,5 (1,7) | 0,9 (1,8) | 0,8 (1,5) |
| panoptic_ultimatum2 | 1 | 0,2 (0,9) | 1,4 (1,9) | 1,6 (2,0) | 1,3 (1,9) | 0,9 (1,2) |
| campus | 3 | 0,0 (0,1) | 4,5 (17,2) | 7,0 (18,1) | 4,8 (17,1) | 3,5 (17,1) |

**Regioni da una camera (`+1`).** Una persona che nessuno scheletro spiega si colloca lungo il raggio con la lunghezza apparente degli arti e le caviglie sul pavimento: errore mediano sulla distanza circa 2% (sviluppo), con una regione lunga nella direzione dello sguardo e stretta di lato.

**Robot virtuale** (`guard.py`): un punto a caso nella scena deve fermarsi se un giunto di chiunque è entro 0,5 m, ora o nei prossimi 0,4 s. Contano tutte le persone, anche quelle che il metodo non dà. Parametri stimati su sviluppo e congelati nel commit `74a03fa` prima di aprire le scene nuove. Tempo fermo inutilmente (%), a parità di pericoli mancati (1%; Campus 2%), RGB:

| | sviluppo (incrociata), 2 camere | haggling2 + ultimatum2, 2 | 3 e 5 | campus (2% mancati), 2 | 3 |
|---|---|---|---|---|---|
| margine fisso, solo scheletri | 94,9 | 44,6 | 5,3 | 61,2 | 60,1 |
| margine fisso, +1 | 21,4 | 9,3 | 4,9 | 15,6 | 6,9 |
| previsione + numero di camere, +1 | 21,0 | 8,5 | 3,9 | 23,5 | **4,8** |
| previsione + covarianza di `mapik2`, +1 | **13,4** | **7,3** | **3,9** | 18,8 | 5,0 |
| ogni camera da sola, senza fusione | – | 17,5 | 12,4 | 25,8 | 14,2 |
| mvpose, margine fisso, +1 | – | 8,8 | 6,8 | 27,9 | 10,7 |
| pose2sim, previsione, +1 | – | 10,0 | 4,4 | (10,9, una coppia) | 6,7 |
| rpt, previsione, +1 | – | 12,9 | 4,3 | 23,8 | 12,2 |

- **Con due camere conta soprattutto `+1`**, e aiuta tutti i metodi: non è un pregio di `mapik2`.
- **La covarianza della posa** aggiunge qualcosa solo con due camere RGB: 7,3 contro 8,5 su haggling2 + ultimatum2 (tutto da ultimatum2: 9,1 contro 11,7; su haggling2 5,5 contro 5,5), 6,7 contro 7,1 sulle quattro scene Panoptic già viste. Con 3 o 5 camere e con i Kinect è alla pari. Su Campus con due camere il margine fisso è migliore (15,6).
- **Soglia fissata su sviluppo per l'1% di mancati** (`cal +1`): 0,3–0,7% su Panoptic (prudente), ma 1,1–3,4% su Campus: all'aperto e con immagini 360x288 **la garanzia non si trasferisce**.
- **Indizi online** (residuo, velocità, copertura da parte di altri): margine più stretto del 2–12% in validazione incrociata, peggiore copertura su ultimatum. Non adottati.
- **Tenere le persone perse** per 2 o 10 s: con `+1` non serve.

**Terzo test, precisione** (scene mai aperte prima, `mapik2` congelato; mm / % entro 10 cm; media di YOLO26x e ViTPose, quattro coppie di Kinect):

| | mapik2 | pose2sim | rpt | mvpose |
|---|---|---|---|---|
| haggling2, 2 | **53,2 / 90,7** | 63,0 / 85,5 | 68,7 / 78,4 | 61,7 / 85,4 |
| haggling2, 3 | **38,6 / 97,4** | 40,6 / 96,6 | 45,3 / 94,1 | 58,4 / 88,8 |
| haggling2, 5 | **33,7 / 99,4** | 35,3 / 99,0 | 35,5 / 98,8 | 46,5 / 94,9 |
| ultimatum2, 2 | **80,4 / 71,8** | 117,0 / 58,8 | 119,7 / 56,5 | 111,3 / 69,8 |
| ultimatum2, 3 | **41,1 / 96,8** | 60,5 / 91,4 | 62,3 / 90,7 | 136,9 / 64,8 |
| campus, 2 | **110,6 / 45,7** | (148,7 / 32,6, una coppia) | 110,7 / 28,8 | 117,8 / 27,2 |
| campus, 3 | **91,8 / 65,7** | 111,3 / 62,8 | 98,0 / 46,8 | 108,3 / 50,2 |

Su ultimatum2 con due camere `mapik2` trova il 90,0% delle persone, MVPose il 96,4%.

**Limiti:** haggling2 e ultimatum2 sono altri minuti di sequenze già usate per lo sviluppo (persone nuove su haggling2); solo Campus è un dataset nuovo. Il robot è un punto simulato, senza la sagoma del corpo, e l'1% di mancati è lontanissimo da ciò che chiedono le norme. `160906_band4` non si può usare: i video dei Kinect non hanno le tabelle di sincronizzazione.

**Letteratura** (note in `~/.cache/paper/literature_association.md`): il lavoro più vicino è Thumm et al. 2026 (arXiv 2604.15221, regioni conformi su pose previste e verifica del robot), che assume una sola persona sempre presente e lascia a lavori futuri chi entra o esce. Da citare anche il monitoraggio delle occlusioni con più sensori (NIST 2012) e la ricostruzione da sagome (Fraunhofer), che trattano lo spazio non visto in modo prudente. Kwon: il testo dell'articolo dà i parametri solo in grafici, quindi valgono i valori del loro codice.

```bash
.venv/bin/python bench/paper/guard.py cross|fit|test new campus --methods mapik2,rpt,mvpose,pose2sim,cameras
.venv/bin/python bench/paper/entrances.py
```

#### Da una a N camere (`mapik3`, 25-12-2026)

**Domanda:** con una sola camera RGB il modello sta in piedi grazie al prior? **Da solo no.** Con il solo prior la posa è verosimile, ma la distanza dalla camera non è osservabile: errore 58 cm e 54% di persone trovate. Bastano però due indizi geometrici, scritti come misure in più di `mapIK`:

1. **Piedi sul pavimento.** Il raggio di una caviglia incontra il pavimento dove sta il piede, chiunque sia la persona e in qualunque postura (errore 1–2%). Vincola la caviglia. Il busto è legato ai piedi solo se la persona è in piedi (10 cm; seduta o a terra 50 cm).
2. **Lunghezza apparente degli arti**, debole (30%, poi 15% quando la statura è nota). La statura si impara dal rapporto fra i due indizi, dopo 15 fotogrammi.

Si accende con `COMETH_RAY_SINGLE` (`[GENERAL] cometh-single=true` dal vivo, `--single` in `methods/cometh.py`, etichetta `mapik3`); spento, i risultati sono identici al bit a `mapik2`. È lo stesso motore: ogni persona usa le camere che la vedono in quell'istante, da 1 a N. Parametri scelti su `dev_*`, `h36m_s6` e `h36m_s8` e congelati nel commit `eda4d70`. **Attenzione:** una prima versione era già stata provata con una camera su haggling, ultimatum, office1, H36M, Shelf e Campus, e i suoi errori su Shelf e H36M hanno suggerito la seconda. Mai viste con una camera: office2, haggling2, ultimatum2.

**Una camera**, ViTPose (errore assoluto medio in mm / % di giunti entro 10 cm; persone inquadrate, abbinate entro 1 m; Kinect 6, 8 e 10 una alla volta):

| | mapik3 | solo prior (prima) | Multi-HMR |
|---|---|---|---|
| sviluppo Panoptic | **134 / 53** | 578 / 4 | – |
| sviluppo H36M (S6, S8) | **133 / 53** | 535 / 3 | – |
| haggling | **101 / 59** | 437 / 11 | 292 / 16 |
| ultimatum | **141 / 50** | 484 / 6 | 443 / 8 |
| office1 | **153 / 45** | 489 / 4 | 342 / 18 |
| H36M S9 | **153 / 46** | – | 320 / 8 |
| H36M S11 | **161 / 47** | – | 340 / 5 |
| Shelf (zero dei dati) | 336 / 6 | 509 / 2 | **205 / 25** |
| Shelf (quota del pavimento corretta) | **135 / 53** | – | 205 / 25 |
| Campus | **249 / 15** | 532 / 2 | – |

- L'errore è quasi tutto nella distanza (5–13 cm), di lato è 4–6 cm. **Nella forma della posa Multi-HMR è migliore su tutte le scene tranne office1**: con allineamento 67–81 mm contro 72–95.
- Multi-HMR 672-S su Panoptic si riproietta 20–40 px troppo in basso (su H36M e Shelf no: non è la calibrazione).
- **La quota del pavimento va misurata.** In Shelf le caviglie annotate sono a −2 cm: lo zero non è il pavimento, e l'errore passa da 13 a 34 cm. Su due scene di sviluppo, un errore di quota di 5 cm porta l'errore da 11 a 12–14 cm, di 10 cm a 16.
- Confronto non diretto con i metodi monoculari: Ray3D dichiara 109,5 mm assoluti su H36M, ma è addestrato su H36M; qui nessuna parte lo è, e protocollo e giunti sono diversi.
- **Ablazione** (sviluppo Panoptic / H36M, mm; fra parentesi la posa allineata): completo 134 / 133 (92 / 77); senza prior 163 / 172 (122 / 112); senza memoria 136 / 123 (92 / 75); senza offset 147 / 135 (99 / 91). Il prior serve alla posa, il pavimento alla posizione; la memoria con una camera non aiuta.

**Due o più camere:** il guadagno più utile. Chi è visto da una sola camera ha subito uno scheletro, che si corregge quando arriva la seconda (mm / % entro 10 cm / % persone trovate; YOLO26x e ViTPose):

| 2 camere | mapik3 | mapik2 | migliore degli altri per ogni voce |
|---|---|---|---|
| haggling2 | 53,0 / 90,9 / 99,7 | 53,2 / 90,7 / 99,5 | 61,7 / 85,5 / 97,7 |
| ultimatum2 | **67,0 / 84,4 / 99,7** | 80,4 / 71,8 / 90,0 | 111,3 / 69,8 / 96,4 |
| haggling | 64,5 / **84,3 / 99,3** | 65,0 / 79,8 / 94,1 | 78,9 / 76,6 / 96,2 |
| ultimatum | **78,2 / 79,6 / 99,7** | 82,9 / 73,2 / 92,4 | 118,0 / 66,8 / 96,7 |
| campus | 138,9 / 47,7 / **95,3** | 110,6 / 45,7 / 79,1 | 110,7 / 32,6 / 71,8 |

Con 3 o più camere è pari a `mapik2`. Su Campus le persone in più sono localizzate peggio, quindi l'errore medio sale, e quelle non annotate passano dal 24 al 31%.

**Chi entra** (secondi, media e massimo, ViTPose, due camere): dev_sports 2,6 (9,8) → 0,2 (1,1); haggling 0,8 → 0,2; ultimatum2 1,4 → 0,3; campus 4,5 (17,2) → 0,4 (3,0). È quasi il momento in cui la prima camera la vede. Sempre solo 12 ingressi.

**Robot virtuale**, solo nei punti che almeno una camera inquadra (`--monitored`, quindi non confrontabile con la tabella sopra). Tempo fermo inutilmente (%) all'1% di pericoli mancati, haggling2 + ultimatum2:

| | 1 camera | 2 camere | 3 e 5 |
|---|---|---|---|
| mapik2, margine fisso, solo scheletri | – | 46,2 | 5,4 |
| **mapik3, margine fisso, solo scheletri** | 79,6 | **8,0** | 5,1 |
| mapik3, covarianza, +1 | 41,3 | **6,9** | **3,9** |
| mapik3, numero di camere, +1 | 35,5 | 7,2 | 4,0 |
| mvpose, margine fisso, +1 | – | 10,4 | 7,0 |
| pose2sim, margine fisso, +1 | – | 11,8 | 5,4 |
| rpt, margine fisso, +1 | – | 14,2 | 5,4 |
| spazio non visto = occupato (`unproven`) | 71,2 | 82,5 | 96,8 |

- Lo scheletro da una camera sostituisce la regione `+1`: con due camere aggiungerla cambia poco.
- **La regola prudente** (è libero solo ciò che una camera vede fuori dai riquadri delle persone) con due camere costa 10–20 volte di più: 82,5% all'1% di mancati, 49,6% al 5% (contro 8,0 e 2,3). È una versione semplice, con i riquadri dei rilevamenti e non le sagome: va migliorata prima di pubblicarla.
- **Una camera non basta per il robot**: all'1% di mancati si ferma inutilmente nel 24–41% del tempo; al 5% nel 7–9%. Su Campus con una camera l'1% non si raggiunge.
- Campus, due camere, 2% di mancati: 63,3 → 17,0 (solo scheletri, margine fisso); 11,6 con covarianza e `+1`.

**Incertezza con una camera** (`calibration.py --method mapik3 --on dev_one`): la regione al 95% contiene il vero nel 93–97% dei casi su Panoptic e nel 98–99% su H36M. A pari sicurezza il margine della covarianza è del 21–24% più stretto di un margine costante su H36M (29–32 cm contro 38–41), e fra 0 e 17% su Panoptic.

**Letteratura** (`~/.cache/paper/literature_one_camera.md`, 43 lavori, quasi tutti letti solo nell'abstract): gli ingredienti esistono già separati: Ray3D (arXiv 2203.11471, raggi e altezza della camera), MonoLoco (1906.06059, statura e incertezza), MetricPose (2611.08954, contatto col pavimento), UPose3D (2404.14634, numero di viste qualsiasi). Non è stato trovato un motore unico da 1 a N camere che impara la statura di ciascuno e dà una covarianza lunga lungo lo sguardo. La regola "non visto = occupato" è nota (Flacco e De Luca 2017, Hänel 2012): nuova può essere solo la misura congiunta con le persone mancanti. arXiv 2610.40199 misura pericoli mancati e fermate inutili con una camera RGB.

**Dal vivo** via MQTT (`bench/run.sh`, haggling, ViTPose; una corsa per riga; con meno camere le altre trasmettono fotogrammi senza persone):

| | DetRe | DetPr | ID switch | errore medio | entro 10 cm |
|---|---|---|---|---|---|
| solo k8 | 99% | 98% | 1 | 10,4 cm | 63% |
| k6+k10 | 99% | 99% | 0 | 4,7 cm | 94% |
| k6+k10, opzione spenta | 97% | 99% | 0 | 4,6 cm | 95% |
| tutte e 5 | 100% | 98% | 0 | 3,3 cm | 99% |

```bash
.venv/bin/python bench/paper/methods/cometh.py panoptic_ultimatum2 --net vitpose --kind 2d --single --covariance --cameras k6,k6+k10
.venv/bin/python bench/paper/one_camera.py panoptic_ultimatum2 --cameras k6
.venv/bin/python bench/paper/guard.py test new campus --kinds 2d --monitored --methods mapik3,mapik2,unproven,mvpose
PRIOR=~/.cache/cometh/pose_prior.npz SINGLE=1 AGGREGATOR=cometh-rgb bench/panoptic_all.sh <etichetta> yolo26s_2d
```

#### Versione 1 (`mapik`): primi test

La configurazione è stata congelata prima di questi test (aggregatore `2de6964`, COMETH `204c6e9`).

**Scene di test** (nessun parametro nostro è stato scelto qui):

| | cosa | telecamere |
|---|---|---|
| Panoptic | office1, office2 (1 persona), altri minuti di haggling (3) e ultimatum1 (fino a 7) | 10 Kinect; office2 anche 31 HD |
| H36M | S9 e S11, 55 azioni | 4 RGB |
| Shelf | tutti i fotogrammi annotati | 5 RGB |
| OpenCap | 9 soggetti, prove in laboratorio | 5 telefoni |

Le scene di sviluppo (`dev_*`: i banchi Panoptic di §6.4 e §6.6) sono le sole usate per scegliere i parametri. Lì, con YOLO26s e ViTPose insieme, `mapik` fa 45,5 / 48,5 / 78,4 mm con 5 / 3 / 2 RGB (Pose2Sim 45,7 / 54,0 / 111,5; RPT 46,6 / 63,9 / 102,4).

**Metodi:** RapidPoseTriangulation (`rpt`), MVPose senza aspetto (`mvpose`), Pose2Sim (`pose2sim`), OpenPTrack riscritto (`openptrack`, 3D), COMETH pubblicato (`qpik`), il nostro (`mapik`) e `mean`: la nostra associazione con la semplice triangolazione o media, per separare la fusione dall'associazione. Parametri degli autori; scelte e motivi in testa a ogni file di `methods/`. Pose2Sim filtra avanti e indietro: vede il futuro, va letto come riferimento offline.

```bash
bench/paper/run_cometh.sh 4 "yolo26x vitpose" all,k6+k10 panoptic_office1      # noi, qpik, mean
bench/paper/run_others.sh 2 "yolo26x vitpose" all,k6+k10 panoptic_office1      # letteratura (LIMIT=1800: rinuncia dopo 1800 s)
bench/paper/run_ablation.sh 3
.venv/bin/python bench/paper/report.py [--only h36m] [--metrics mpjpe,pck100]  # tabelle in Markdown
.venv/bin/python bench/paper/takes.py h36m_s9,h36m_s11 vitpose all mapik rpt pose2sim   # azione per azione
```

Errore medio (mm) / giunti entro 10 cm (%), punti 2D di ViTPose. L'errore medio non conta i giunti che un metodo non dà: con poche telecamere va letto insieme alla percentuale.

| | mapik | qpik | mean | rpt | mvpose | pose2sim |
|---|---|---|---|---|---|---|
| H36M, 4 | **41,7 / 98,7** | 81,0 / 73,8 | 47,1 / 96,9 | 48,8 / 95,9 | 51,0 / 94,3 | 43,0 / 98,4 |
| H36M, 2 | **56,0 / 92,1** | 88,3 / 70,8 | 56,9 / 88,3 | 69,6 / 87,7 | – | 60,3 / 90,6 |
| Shelf, 5 | 52,8 / **91,4** | 66,8 / 82,9 | 54,2 / 91,3 | 54,3 / 90,9 | 61,5 / 84,4 | **52,0** / 91,2 |
| Shelf, 3 | **54,5 / 90,3** | 66,0 / 83,4 | 56,8 / 89,3 | 61,3 / 88,3 | 69,0 / 79,8 | 56,2 / 89,9 |
| OpenCap, 5 | 36,9 / 97,0 | 40,2 / 95,0 | 37,1 / 97,0 | 38,3 / 97,5 | 40,9 / 96,0 | **36,7 / 97,5** |
| OpenCap, 2 | 40,8 / 92,9 | 42,2 / 91,2 | **39,2** / 92,0 | 41,9 / 93,9 | – | 39,5 / **93,9** |
| Panoptic, 10 | 40,5 / 97,5 | 54,8 / 92,9 | 43,1 / 97,3 | **39,9 / 97,7** | 58,7 / 81,3 | 40,5 / 97,1 |
| Panoptic, 5 | **44,6 / 97,1** | 61,6 / 90,5 | 50,3 / 95,3 | 45,4 / 96,3 | 69,3 / 83,8 | 44,8 / 96,6 |
| Panoptic, 3 | **46,6 / 94,6** | 71,9 / 83,7 | 58,8 / 86,4 | 58,8 / 86,7 | 121,3 / 61,6 | 54,3 / 90,1 |
| Panoptic, 2 | 77,5 / **77,4** | 108,7 / 62,5 | **70,7** / 60,6 | 109,8 / 57,8 | 125,0 / 49,9 | 98,7 / 69,2 |

Panoptic con i Kinect (3D, ViTPose):

| telecamere | mapik | qpik | mean | openptrack |
|---|---|---|---|---|
| 10 | **42,1 / 97,8** | 52,0 / 94,5 | 45,2 / 96,4 | 85,5 / 70,5 |
| 5 | **44,6 / 97,1** | 63,4 / 86,3 | 54,1 / 92,3 | 95,8 / 67,6 |
| 3 | **51,6 / 92,2** | 75,2 / 79,4 | 68,2 / 85,3 | 108,9 / 62,2 |
| 2 | **76,1 / 80,1** | 104,6 / 68,0 | 93,6 / 72,7 | 138,0 / 57,0 |

- **Quando conviene:** con poche telecamere, giunti nascosti e reti imprecise. Con molte telecamere e una buona rete triangolare basta: con 10 Kinect RPT è alla pari o meglio di meno di 1 mm.
- **H36M azione per azione** (4 telecamere, ViTPose): meglio di Pose2Sim in 46 su 55 (−1,3 mm), di RPT in 53 (−6,7). Con 2: 47 (−4,2) e 55 (−13,0).
- **OpenCap:** alla pari con 5 telecamere; con 2 la triangolazione è meglio di 1,6 mm. I risultati di OpenCap stesso (HRNet): 35,8 con 5 telecamere e 39,3 con 2; il nostro con YOLO26x: 35,2 e 39,1.
- **Fluidità:** su H36M l'errore di accelerazione è il più basso (9,5 mm/passo² contro 13,8 di Pose2Sim e 28 di RPT).
- **31 telecamere HD** (office2, ViTPose, mm con 2 / 5 / 10 / 31): mapik 67 / 35,5 / 24,1 / **18,7**; rpt 144 / 90 / 31 / 20,3. Pose2Sim oltre 10 telecamere richiede 90 s per istante: non fattibile.
- **Tempo** (un thread): 7,5 ms per istante con 1 persona e 4 RGB; con 7 persone e 5 telecamere 47 ms (RGB) e 77 ms (3D).

**Arti nascosti** (`occlude.py`: 1 s ogni 2,5 s un arto sparisce da tutte le telecamere). Errore per numero di telecamere che vedono il giunto, ultimatum1, 2 RGB (`visibility.py`):

| | nascosto | una telecamera | due | tutti |
|---|---|---|---|---|
| mapik | 118 | 107 | 67 | 76 |
| senza prior | 129 | 146 | 72 | 85 |
| pose2sim | 127 | 175 | 74 | 90 |
| rpt | 369 | 392 | 82 | 141 |

**Ablation** (ViTPose, mm; "nasc" = arti nascosti):

| | RGB 5 | RGB 2 | nasc RGB 2 | 3D 5 | 3D 2 | OpenCap 2 | H36M S11 2 |
|---|---|---|---|---|---|---|---|
| completo | 44,6 | 77,5 | 79,0 | 44,6 | 76,1 | 40,8 | 54,1 |
| senza memoria | 49,4 | 91,0 | 95,5 | 49,0 | 82,1 | 64,6 | 74,2 |
| senza prior | 44,4 | 90,3 | 88,3 | 44,9 | 81,2 | 39,9 | 57,6 |
| senza scostamenti dei keypoint | 51,5 | 83,7 | 88,1 | 52,0 | 80,0 | 41,3 | 55,1 |
| senza pesi robusti | 47,4 | 74,8 | 79,5 | 48,5 | 91,2 | 40,7 | 54,5 |
| senza confidenze | 46,2 | 80,5 | 84,0 | – | – | 40,6 | 56,1 |
| stesso peso a ogni telecamera e direzione | **42,9** | 76,4 | 78,1 | 47,2 | 78,6 | **39,9** | **50,8** |
| senza profondità (solo raggi) | – | – | – | 46,7 | 105,6 | – | – |
| senza limiti articolari | 44,9 | 78,3 | 80,7 | 45,0 | 76,8 | 40,8 | 61,0 |
| senza rete sui giunti nascosti | 44,6 | **71,8** | 81,0 | 44,6 | 77,7 | 40,8 | 53,0 |
| senza correlazioni nel prior | 44,4 | 78,0 | 79,1 | 44,5 | 77,1 | 42,4 | 56,8 |
| senza inclinazione / pavimento / velocità | 44,5–44,6 | 77,7–78,3 | 79,1–80,3 | 44,5–44,6 | 76,1–76,5 | 40,4–40,9 | 53,4–54,1 |
| con i limiti appresi (OCSVM) | 44,5 | 77,4 | 78,9 | 44,6 | 76,0 | 40,8 | 54,1 |
| senza prior, con i limiti appresi | 44,5 | 85,9 | 88,9 | 44,9 | 80,0 | 40,3 | 54,2 |

- **Contano:** la memoria più di tutto; il prior con 2 telecamere; scostamenti, confidenze e pesi robusti.
- **Non contano:** inclinazione del bacino, pavimento, dipendenza dalla velocità. Tolti nella versione 2.
- **Ipotesi sbagliata:** con le RGB l'errore laterale non cresce con la distanza (`MAP_LATERAL_SD`). Toglierlo migliora quasi ovunque, anche sulle scene di sviluppo (−1,5 mm con 5 telecamere). Scoperto sui test: cambiato nella versione 2, non in queste tabelle. Con questa modifica (`--off cov`, a posteriori, ViTPose): H36M 40,4 con 4 telecamere e 52,5 con 2; Shelf 51,9; Panoptic 39,7 / 42,9 / 44,6 / 76,4 con 10 / 5 / 3 / 2; OpenCap 36,7 e 39,9. Per i Kinect invece la direzione conta e va tenuta.

**Limiti articolari appresi** (Keyvanian et al., Humanoids 2023: one-class SVM; `joint_limits.py`, vincolo nell'IK invece della sola verifica). Su AMASS solo il 29–42% del volume fra minimo e massimo è una posa umana, e il 96–98% delle pose di soggetti mai visti sta dentro. Nell'IK però non cambiano nulla se c'è il prior gaussiano; al posto del prior ne recuperano una parte.

**Prior da reti neurali su AMASS.** Su soggetti mai visti battono la gaussiana (giunti nascosti: −18% da una posa sola, −28% con il tempo). Dentro l'IK:

- mistura di gaussiane e rete sugli angoli: peggio della gaussiana sulle scene di sviluppo (107 e 116–130 mm contro 101 sui giunti nascosti), perché gli angoli stimati dall'IK non sono quelli della motion capture. Tolte dal codice.
- rete sui keypoint, usata come telecamera virtuale (`hidden_keypoints.py`): sullo sviluppo −8% con 2 telecamere insieme a un oblio più rapido. Sui test 1–2 mm quando gli arti sono nascosti, ma +5,7 mm con 2 RGB e tutto visibile. Non è il motivo per cui il metodo è buono: tolta nella versione 2.

**3D stimato da RGB** (Multi-HMR): i parametri della profondità valgono per i Kinect. Con l'incertezza misurata sulle scene di sviluppo (0,3 m, riga `mapik+mono`) OpenCap a 5 telecamere passa da 153 a 65 mm. Usarne solo i punti 2D è ancora meglio o uguale (63 mm; con 2 telecamere 70 contro 171).

**Limiti del confronto, da dichiarare:**

- MVPose senza la parte di aspetto (solo geometria); con 2 telecamere non trova quasi nessuno.
- OpenPTrack riscritto da noi, con il rumore di misura del nostro laboratorio.
- OpenCap: le telecamere non erano sincronizzate (fino a 0,23 s), quindi `make_opencap.py sync` stima ritardi e posizione comune con YOLO26x e la motion capture. Esclusi le camminate e il soggetto 6 (senza video).
- H36M: escluse 5 azioni di S9 con video e motion capture di durata diversa.
- Panoptic: haggling e ultimatum1 sono altri minuti delle sequenze di sviluppo; solo office1 e office2 sono sequenze nuove.
- Prior e rete vengono da tutto AMASS (che comprende TotalCapture): non provarli su TotalCapture.
- Metodi appresi a volume (VoxelPose e simili) non provati: si citano i numeri pubblicati.

## 7. Pubblicare

### Codice
- **GitHub** (`origin`, ssh, funziona già): `git push origin <branch>`. Su `master` di questo repo lavorano più persone (Stefano Aldegheri, Enrico Martini): meglio un branch + PR.
- **GitLab** (https): `glab` è installato in `~/.local/bin` e autenticato come l'utente (OAuth device flow, token in `~/.config/glab-cli/config.yml`). Per git su https si usa il suo credential helper:
  ```bash
  git -c credential.helper= -c credential.helper='!~/.local/bin/glab auth git-credential' push <remote-gitlab> <branch>
  ```
  API: `glab api projects/<id>/...` (id utili: `ice-configuration` = 21577360, `befine-images` = 35815929, mirror `mqtt_maeve_cpp` = 44086764, mirror aggregatore = 44086614).
- Se il login GitLab è scaduto: `glab auth login --hostname gitlab.com --device`; l'utente autorizza il codice su https://gitlab.com/oauth/device.

### Immagini
- Docker usa `glab` come credential helper per `registry.gitlab.com` (`glab auth configure-docker`, già fatto): `docker pull/push registry.gitlab.com/...` funzionano senza login.
- Per Docker Hub (`parcolab`): chiedere la password o un token all'utente con l'inserimento sicuro e fare il login in un `DOCKER_CONFIG` temporaneo, poi cancellarlo.
- **Copiare un'immagine fra registry:** `crane copy` (in `~/.local/bin`) non usa il disco locale. Il caricamento da parco06 verso GitLab però è instabile, e i layer grandi (>1 GB) in un solo PATCH falliscono (token scaduto o TLS chiuso). In quel caso usare `deploy/chunked_push.py <sorgente> <registry.gitlab.com/...:tag>`: carica a pezzi da 64 MB, rinnova il token a ogni pezzo e riprende dopo gli errori.
- L'immagine dell'aggregatore di produzione è **x86** (gira sul cluster Kubernetes di ICE, non sulle Jetson). I Dockerfile sono `Dockerfile.ice.x86`, `Dockerfile.x86` e `Dockerfile.arm` per l'aggregatore vecchio, e `Dockerfile.bevibe` per quello nuovo (sezione 8.2, immagine `v9`). Prima di costruire un'immagine controlla i valori di `ENABLE_PATCH_FOR_ICE` e di `GlobalOption.py` (sezione 4).
- Spazio disco su parco06: le immagini dell'aggregatore pesano ~9 GB; cancellale dopo i test.

### Deploy
Il deploy si fa cambiando il tag nel manifest di `ice-configuration` con una **merge request** verso `master` (vedi MR !1 per l'edge); il team ICE fa il merge e applica. Non c'è CI. Un deploy in produzione va sempre concordato con l'utente prima di aprire la MR.

---

## 8. Nuova versione: aggregatore SMPL-X (nata sul branch `bevibe-aggregator`, ora in `master`)

**Decisioni dell'utente (11-12-2026):**
- si lavorava sul branch `bevibe-aggregator`, ora unito in `master`;
- **si parte da zero** e si provano **più metodi di fusione** e configurazioni, confrontati sui banchi Vicon (una persona, precisione) e Panoptic (più persone, tracking; sezione 6.4), senza dare per scontata né la fusione semplice né COMETH. Per Panoptic l'utente ha detto che non serve un input perfetto: serve un banco fisso uguale per tutti;
- l'**uscita Kafka resta nel formato vecchio** (`{"timestamp", "con": [{"keypoints": 18x3, "body_id"}], "frame_ids"}`), perché la leggono il viewer e i consumatori OPERA;
- i nodi edge possono pubblicare `format=both`: l'aggregatore può leggere sia `continuousState` sia `smplx`/`meta`.

### Spunti

Cosa c'è già a disposizione dal nodo edge (`format=both`):
- **Keypoint misurati** Halpe26 3D con confidenza. Sono il dato più preciso (~7 cm per camera) e la confidenza è utile per pesare le viste: nel nodo, i punti con confidenza ≥ 0,7 sbagliano ~6 cm, quelli sotto 0,5 ~47 cm.
- **SMPL-X per persona**: `betas` (forma), `body_pose`/`global_orient`/`pelvis`, `joints` 55, `id` locale.

Direzioni naturali:
1. Fusione multi-vista dei keypoint pesata per confidenza.
2. Fusione dei parametri SMPL-X: forma (`betas`) consistente per persona; posa fusa o rifittata sui keypoint fusi.
3. Mantenere l'uscita `con` a 18 punti (o una nuova uscita versionata) per i consumatori Kafka esistenti.

Partire dal percorso live funzionante (`346fd94` + `ENABLE_PATCH_FOR_ICE` come opzione), sistemare i problemi della sezione 4 e usare entrambi i banchi per ogni modifica. Finora il riferimento da battere è l'aggregatore 2023 senza 2.5D: 5,8 cm sul Vicon, 3,7 cm con 7 cambi di ID su Panoptic. COMETH v6 su Panoptic non regge il tempo reale (sezione 6.4).

### 8.1 Stato (11-12-2026): nuovo aggregatore `bevibe_agg/`

Scritto da zero, solo `numpy` e `scipy` (niente torch, nimblephysics o COMETH). Non tocca il codice vecchio.

- **`bevibe_aggregator.py`** è l'entry point live. Legge la stessa INI di `multip_aggregator.py`, quindi la ConfigMap di produzione va bene così com'è. Pubblica MQTT o Kafka nel formato `con` di sempre (`body_id` intero, NaN per i giunti mancanti). Le opzioni nuove stanno in una sezione facoltativa `[BEVIBE]`:
  - `input-suffix`, default `/3d`: sostituisce `ENABLE_PATCH_FOR_ICE`;
  - `source`: `auto` | `legacy` | `smplx`;
  - `min-conf`;
  - qualsiasi parametro `assoc.*`, `fusion.*`, `track.*`, sovrascrivibile anche con `--set chiave=valore`.
- **Pipeline** (docstring di `bevibe_agg/aggregator.py`), tutta sul tempo dei messaggi, quindi live e offline danno lo stesso risultato:
  1. prende l'ultimo frame di ogni camera;
  2. associa ogni camera alle tracce con l'ungherese, gestendo anche le viste specchiate sinistra/destra;
  3. raggruppa fra camere i rilevamenti non associati e ne fa tracce nuove;
  4. fonde le viste e aggiorna il filtro;
  5. unisce i duplicati.
- **Fusione** (`fusion.py`): `median`, `mean`, `wmean`, `robust` (Huber + scarto), `ray`.
  - `ray` (default) è il modello di rumore RGB-D: errore piccolo in direzione, grande in profondità lungo il raggio della camera, pesato per confidenza.
  - Ha bisogno delle posizioni delle camere, che prende dagli estrinseci di `<topic>/meta`. Senza `meta` passa a `robust`.
- **Filtri** (`tracker.py`): `none` (default), `ema`, `kalman`.
- **Banchi:**
  - `AGGREGATOR=bevibe bench/run.sh ...` lo fa girare live. I flussi `smplx`/`meta` vanno passati come coppie in più (sezione 6.1).
  - `bench/sweep.py` confronta molte configurazioni offline e in parallelo: `.venv/bin/python bench/sweep.py 'nome:fusion.method=median,track.filter=ema' ... [--bench vicon 'panoptic*']`, oppure `--grid methods` / `--grid panoptic`. `smplx=1` aggiunge il fit SMPL-X e ne valuta i giunti (riga `SMPL-X joints`).
- **Live a uno o tre processi** (`processes`: `auto` default = tre se ci sono almeno 2 CPU, limite del container compreso, altrimenti uno; `true`; `false`). Il pod ICE ha 1 CPU, quindi lì gira in un processo: a parità di lavoro costa meno CPU in totale, perché non passa dati fra processi. Con 1 CPU e tre processi, a 21 persone il core si satura e la coda fra decoder e aggregatore cresce senza che scatti il recupero (i frame restano nel buffer del processo che li manda); in un processo invece regge. I tre stadi:
  - **decoder:** MQTT, JSON e `InputDecoder`. Dai messaggi `smplx` taglia prima del parse i campi che non servono (pose, forma, 55 giunti: 3/4 dei numeri), con fallback al parse completo;
  - **aggregatore:** associazione, fusione e tracce;
  - **output:** fit SMPL-X, JSON e pubblicazione.
  - I dati fra i processi sono array numpy (`Frame`, `Step` in `pipeline.py`), quindi l'output è identico all'offline, SMPL-X compreso (verificato in live con 1 e 3 processi).
  - **In ritardo:** se a uno stadio aspettano più di `max-backlog` elementi (default 60), tiene solo l'ultimo per camera, così la latenza resta limitata. Se all'output aspettano più di `smplx-max-backlog` passi (default 3), quel passo esce senza `smplx`.
  - **Arresto:** i figli escono se il padre muore (anche `kill -9`) e il padre li ferma su SIGTERM/SIGINT. Senza questo, un decoder orfano restava connesso al broker con lo stesso client id e buttava fuori quello nuovo (visto al banco).
  - **Broker non raggiungibile:** la connessione MQTT è asincrona e riprova da sola (1–30 s), anche all'avvio.
- **Orologi delle camere** (`bevibe_agg/clock.py`, solo live; `clock-align = true` default, `clock-tolerance-ms = 25`):
  - l'aggregatore lavora sui timestamp dei messaggi, quindi gli orologi delle Jetson devono essere allineati (il README del nodo edge chiede Chrony). La v6 di produzione invece prende l'ultimo messaggio di ogni camera qualunque sia il timestamp, quindi un orologio sbagliato lì non si nota;
  - per ogni camera stima il ritardo minimo (arrivo − timestamp) sugli ultimi 10 s; la camera che si discosta dalla mediana delle camere di più di 25 ms viene riportata sull'orologio comune. Le camere sincronizzate non vengono mai toccate, quindi live e offline restano identici; le correzioni finiscono nel log come `camera clocks off`;
  - se tutte le camere tornano indietro di più di `assoc.reset_ms` (2 s) rispetto all'ultimo passo, l'aggregatore riparte da zero invece di aspettare il vecchio orologio;
  - **verificato** (immagine v8, haggling, 1 CPU, Kafka): con k7 avanti di 3 s e k9 indietro di 0,4 s (`replay.py --skew`) il risultato è identico a quello con orologi giusti (DetRe 97%, 0 ID switch, 3,6 cm); con `clock-align=false` non esce nessuna persona.
- **Costo per stadio** (CPU per 60 s di dati, ognuno su un core; banchi `bench/stress.py`: ultimatum1 replicato 3 e 5 volte, a 12 m di distanza):

  | Persone | decoder | aggregatore | output con SMPL-X |
  |---|---|---|---|
  | 2,5 (haggling) | 4% | 5% | 3% |
  | 7 (ultimatum1) | 7% | 9% | 7% |
  | 21 (×3) | 15% | 22% | 20% |
  | 35 (×5) | 22% | 39% | 33% |

  All'inizio di questo lavoro 7 persone costavano 75 s di CPU su un core solo (32 s aggregatore + 43 s SMPL-X). L'output vettorizzato è identico al bit (35 configurazioni × 7 banchi).
  - **Live, tutte e 6 le sequenze e ×3 (21 persone):** SMPL-X sul 100% dei passi, code a 0–3, niente scartato.
  - **×5 (35 persone):** in live il limite è il banco. Replayer Python più mosquitto non reggono 14 MB/s: anche il client C del broker riceve solo ~76% dei messaggi. Il live a 35 persone misura quindi l'harness, non l'aggregatore.

- **Uscita SMPL-X** (facoltativa, spenta di default; `bevibe_agg/smplx_fit.py`):
  - Si attiva con `smplx-model = <path>/SMPLX_NEUTRAL.npz` in `[BEVIBE]` (o `--set smplx-model=...`; offline `--smplx-model`). Il modello è sul NAS in `HUMAN_MODEL/SMPL_MODELS/`: va montato, non copiato nel repo né in immagini pubbliche.
  - Per ogni traccia gira lo **stesso solver del nodo edge**: IK in forma chiusa e corporatura (10 betas) dalle mediane delle lunghezze delle ossa. `bevibe_agg/smplx/` è una copia di `mqtt_maeve_cpp/bevibe_edge/smplx_ik.py` e `skeleton.py` (commit 34e9fb8), da tenere allineata. L'ingresso sono i 18 giunti fusi più 8 keypoint Halpe fusi apposta (occhi, alluci, mignoli, talloni), che orientano testa e piedi. Col solo formato vecchio mancano, e testa e piedi restano in posa di riposo.
  - Dove esce:
    - default: un campo `smplx` accanto a `keypoints`/`body_id` in ogni persona di `con`. Il bridge del viewer legge solo `keypoints` e `body_id`, quindi non se ne accorge;
    - con `smplx-topic = <topic>`: su un topic separato, come messaggio frame del formato v1 del nodo edge (`node: "aggregator"`, `people[].id` = `body_id`), e `con` resta identico a prima.
  - Campi per persona, come il formato v1 del nodo edge, mondo Z-up: `pelvis`, `global_orient`, `body_pose` (21×3), mani/mascella/espressione a zero, `betas` (16), `joints` (55 giunti in FK, `smplx-joints` = 0/22/55).
  - Precisione sul Vicon: i giunti SMPL-X (FK) fanno 6,7 cm di mediano contro i 5,0 cm dei keypoint fusi, e stanno a 2–5 cm dai keypoint. È il prezzo di ossa rigide e corporatura stimata. Per la posizione dei giunti i `keypoints` restano più precisi; SMPL-X serve per rotazioni e forma del corpo.
  - **Solver** (`smplx.solver`, default `auto`):
    - `numba`: `smplx/ik_numba.py`, lo stesso algoritmo compilato, ~0,15 ms per persona;
    - `batch`: `ik_batch.py`, numpy vettorizzato su tutte le persone di un passo;
    - `python`: `ik.py`, quello del nodo edge, ~2,3 ms per persona.
    - I tre coincidono a 1e-12 (`bench/check_ik_batch.py`). numba è facoltativo (`requirements-bevibe.txt`); senza, `auto` usa `batch`/`python`.
    - La prima volta compila in ~30 s, con cache in `$NUMBA_CACHE_DIR` o `~/.cache/bevibe_numba`. Nell'immagine Docker va fatto al build: `python -m bevibe_agg.smplx.ik_numba` non richiede il modello. `run.sh` lo fa prima di avviare l'aggregatore.
  - **Bug trovato nel solver del nodo edge** (`mqtt_maeve_cpp/bevibe_edge/smplx_ik.py`, `_fraction`):
    - con rotazioni fra ~170° e 179,94° l'asse viene dalla parte antisimmetrica senza normalizzarlo, e gli errori di arrotondamento lo rendono non unitario;
    - il risultato non è più una rotazione, e `_fit_chain` amplifica l'errore in 20 iterazioni;
    - scipy alla fine lo nasconde riproiettando, ma le posizioni intermedie (arti) sono sbagliate;
    - corretto in `ik.py` e nel nodo edge (`mqtt_maeve_cpp` 34e9fb8, branch `bevibe-edge-node`): quaternione da 0,1 rad sotto 180° e asse normalizzato. Le Jetson girano ancora la versione vecchia finché l'immagine non viene ricostruita.
  - Errore dei giunti SMPL-X (FK) rispetto ai keypoint fusi, offline, mediano:

    | Banco | keypoint | giunti SMPL-X |
    |---|---|---|
    | Vicon | 5,0 cm | 6,7 cm |
    | haggling | 3,6 cm | 5,6 cm |
    | ultimatum1 | 4,8 cm | 5,3 cm |
    | build1 | 3,3 cm | 3,7 cm |
    | sports1 | 4,9 cm | 5,0 cm |
    | office2 | 3,6 cm | 4,7 cm |
    | office1 | 3,2 cm | 4,3 cm |

    La GT Panoptic è OpenPose triangolato, quindi più vicina ai keypoint che ai centri articolari SMPL-X. Il Vicon è il riferimento più onesto.

**Risultati** (live, due giri identici; offline uguale):

| Catena | Vicon mediano / PCK@10 | Panoptic DetRe / cambi ID / MOTA / mediano / PCK@10 |
|---|---|---|
| **nuovo, `format=both` (keypoint + confidenza + `meta`), `ray`** | **5,0 cm / 85%** | **98% / 0 / 98% / 3,6 cm / 95%** |
| nuovo, solo formato vecchio + `meta` (offline) | 5,2 cm / 82% | 98% / 0 / 98% / 3,7 cm / 95% |
| nuovo, solo formato vecchio senza `meta` (= `robust`) | 5,9 cm / 79% | 98% / 0 / 97% / 3,5 cm / 91% |
| aggregatore 2023 senza 2.5D | 5,9 cm / 79% | 96% / 7 / 91% / 3,7 cm / 91% |
| produzione v6 (COMETH) | 10,8 cm / 45% | 37% / 107 / 34% / 17,3 cm / 32% |

**Cosa si è visto:**
- Il guadagno viene soprattutto dalla geometria delle camere (modello `ray`): con le sole posizioni delle camere anche il formato vecchio arriva a 5,2 cm. La confidenza dei keypoint aggiunge poco.
- Le differenze fra i parametri di `ray` sono di ±0,2 cm, cioè rumore.
- `mean`/`wmean` senza scarto degli outlier vanno male (8 cm).
- I filtri temporali non aiutano: `kalman` peggiora il Vicon di 1–2 cm, `ema` è neutro. Il banco Vicon a 15 Hz con passo di 33 ms riusa ogni frame due volte.
- Su tutte e 6 le sequenze Panoptic (`--grid panoptic`, 15 configurazioni) il tracking è quasi al massimo con qualsiasi parametro: 0 cambi di ID, salvo 1–3 su build1, e DetRe 98–100%, anche con 7 persone. Il default (`ray`, filtro `none`) è il migliore o pari al migliore ovunque.
  - `median` è sempre il peggiore: +0,2…0,7 cm.
  - `assoc.min_views_new=3` perde persone: −6% di DetRe su sports1 e office1.
  - `robust`/`legacy` senza `meta` fanno 0,1–0,4 cm peggio di `ray`.
  - Gli altri parametri (gate, cluster, merge, torso, min-conf, filtri) cambiano al massimo ±0,1 cm.

**Immagine di produzione `befine-aggregator:v8`** (`Dockerfile.bevibe`, 13-12-2026):
- **Plug and play:** sostituisce la v6 cambiando **solo il tag** in `80_befine_aggregator.yml`. Stessa ConfigMap (`/mnt/nas/config.ini`), stessi topic in ingresso (`befine/jetsonzedXX` + `/3d`, e `/3d/smplx`, `/3d/meta` se le Jetson hanno `format=both`), stessa uscita Kafka `opera_data_human_pose_aggregator` nel formato `con`. Nessun `command` nel manifest: parte con il CMD dell'immagine `python3 bevibe_aggregator.py --config /mnt/nas/config.ini --log INFO`.
- **Contenuto:** `python:3.10-slim` con le versioni esatte dei banchi (`deploy/requirements-bevibe.lock`), solo `bevibe_aggregator.py` e `bevibe_agg/` (`Dockerfile.bevibe.dockerignore`), 575 MB contro i ~9 GB della v6.
  - Il solver numba è compilato al build con `NUMBA_CPU_NAME=generic`, così la cache vale su qualsiasi nodo x86 (stessa velocità, 0,14 ms per persona).
  - Un thread per processo (`OMP_NUM_THREADS=1` …): il pod ha 1 CPU.
  - Contiene `SMPLX_NEUTRAL.npz` in `/opt/smplx/` (licenza solo ricerca: il registry `befine-images` è privato, va bene; mai in un registry pubblico, per quello c'è `--target base` senza modello).
- **SMPL-X** resta spento con la ConfigMap attuale. Per accenderlo basta aggiungere alla ConfigMap `[BEVIBE]` con `smplx-model = /opt/smplx/SMPLX_NEUTRAL.npz`; testa e piedi orientati servono le Jetson in `format=both`.
- **Build** (il modello da un contesto a parte, mai dal repo):
  ```bash
  S=$(mktemp -d); cp ~/nas/HUMAN_MODEL/SMPL_MODELS/SMPLX_NEUTRAL.npz $S/
  docker build -f Dockerfile.bevibe --build-context smplx=$S \
      -t registry.gitlab.com/ice_laboratory/ice-software/data-collection-architecture/opera/befine-images/befine-aggregator:v8 .
  ```
- **Test come sul cluster:** `IMAGE=<immagine> AGGREGATOR=bevibe bench/run.sh ...` (o `bench/panoptic_all.sh`) avvia l'immagine con il suo CMD, la config su `/mnt/nas/config.ini` e i limiti del pod (1 CPU, 2000 MiB). Risultati con SMPL-X acceso, 13-12-2026:

  | Banco | DetRe | IDsw | errore | SMPL-X | CPU (1 core) |
  |---|---|---|---|---|---|
  | 6 sequenze Panoptic (2–7 persone) | 97–99% | 0–2 | 3,2–4,9 cm | tutti i passi | 15–48% |
  | ×3 (21 persone), un processo | 99% | 2 | 6,1 cm | 1 passo saltato | ~100% |

  Memoria massima 235 MiB su 2000. Oltre ~20 persone con SMPL-X serve alzare il limite CPU del pod (con 3 CPU passa da solo a tre processi).
- **Kafka:** provato con un Kafka locale SASL_PLAINTEXT + SCRAM-SHA-512 e una config nello stesso formato della ConfigMap (password fra virgolette, con `#` e `?`): stessi messaggi e stessi punteggi che via MQTT.
- **Deploy** (da concordare con l'utente, come sempre): push dell'immagine nel registry, poi MR su `ice-configuration` che cambia `befine-aggregator:v6` → `v8` in `80_befine_aggregator.yml`. Per tornare indietro basta rimettere `v6`. Il `clientid` della ConfigMap è lo stesso, quindi v6 e v8 non devono girare insieme.

**Immagine di produzione `befine-aggregator:v9`** (`Dockerfile.bevibe`, 16-12-2026; non ancora in produzione):
- **Versioni pubblicate:** GitLab `registry.gitlab.com/ice_laboratory/ice-software/data-collection-architecture/opera/befine-images/befine-aggregator:v9`, digest `sha256:e14acb5792dabe488baacd68fa75dfce47d88dcdff3e02eacf414336d3394c94`. Docker Hub privato `parcolab/images:maeve-mqtt-befine-aggregator-ice2.1-x86`, digest `sha256:e81ef3b0774dc8ed4e24c52433d80d28f592bd5124e0b6e002d28a7b79cb2849`; `ice2.0-x86` resta la v8.
- **Cosa cambia dalla v8:** l'immagine include `SMPLX_NEUTRAL.npz`, `body_prior.npz` e `hand_prior.npz` in `/opt/smplx/`, e carica `/opt/bevibe/defaults.ini` tramite `BEVIBE_DEFAULTS`. I default sono quelli di `deploy/bevibe-ice.ini`: `fusion.method=body`, fit scheletrico SMPL-X, prior di posa AMASS a 16 componenti con peso 0.3, limiti di velocità BSM/COMETH (`body.prior_limits=false`), filtro Kalman sulle coordinate articolari (`q/r=30`) e dita predette dalla posa del corpo. La configurazione conserva `keypoints` e `body_id` in `con[]`; il campo `smplx` aggiuntivo non è letto dal bridge del viewer, che usa solo i primi due. La sezione `[BEVIBE]` della ConfigMap sovrascrive tutti i default: per non inviare il campo `smplx` a OPERA, impostare `smplx-model` vuoto in questa sezione.
- **Build:** i tre file del contesto `smplx` non sono nel repo. `SMPLX_NEUTRAL.npz` viene da `~/nas/HUMAN_MODEL/SMPL_MODELS/`; i prior si generano come descritto sotto. L'immagine con i modelli va pubblicata solo su registry privati.
  ```bash
  docker build -f Dockerfile.bevibe \
      --build-context smplx=<dir con SMPLX_NEUTRAL.npz, body_prior.npz, hand_prior.npz> \
      -t <immagine> .
  ```
- **Fit scheletrico e prior:** i dati AMASS sono in `~/nas/dataset/AMASS` (SMPL-X neutral, stage II). `bevibe_agg/body/prior.py convert` prepara le sequenze del corpo definite in `SUBSETS` (esclude DanceDB, SFU, BMLhandball, MOYO, PosePrior, DFaust, SSM e MoSh); `train` produce il prior di posa a 16 componenti e i limiti appresi, che non sono usati con `body.prior_limits=false`. Per le mani, `hands-convert` e `hands-train` usano `HAND_SUBSETS` (GRAB, TCDHands e `MOYO_smplx_neutral`): in gran parte di AMASS le mani restano in posa rilassata. Le dita risultanti sono plausibili, ma non misurate. Esempio di rigenerazione:
  ```bash
  D=~/.cache/bevibe_edge
  python -m bevibe_agg.body.prior convert --amass ~/nas/dataset/AMASS \
      --smplx-model ~/nas/HUMAN_MODEL/SMPL_MODELS/SMPLX_NEUTRAL.npz --out "$D/body-data"
  python -m bevibe_agg.body.prior train --data "$D/body-data" --out "$D/body_prior.npz"
  python -m bevibe_agg.body.prior hands-convert --amass ~/nas/dataset/AMASS \
      --smplx-model ~/nas/HUMAN_MODEL/SMPL_MODELS/SMPLX_NEUTRAL.npz --out "$D/hand-data"
  python -m bevibe_agg.body.prior hands-train --data "$D/hand-data" --out "$D/hand_prior.npz"
  ```
  SMPL-X e i prior derivati sono concessi solo per ricerca: non committare né i `.npz` né i dati dei banchi o gli intermedi AMASS; conservarli in cache locale e passarli al build context.
- **Verifica a risorse del cluster:** `IMAGE=<immagine> AGGREGATOR=bevibe bench/run.sh ...` (1 CPU, 2000 MiB). Su haggling: DetRe 97%, DetPr 99%, 0 cambi ID, MOTA 96%, MPJPE 4,5 cm. Su `ice_demo_7cam` multi in tempo reale, con 6 camere e la 07 esclusa: coda massima 4, 0 messaggi scartati, 0 fit SMPL-X saltati e circa 88 MiB di memoria massima.
- **Deploy:** solo con l'ok dell'utente, tramite MR su `ice-configuration` per cambiare il tag in `80_befine_aggregator.yml`. Per il rollback, ripristinare `v6` oppure `v8`. Non aggiornare il cluster direttamente.

**Prossimi passi possibili:**
- dare le posizioni delle camere da config, così `ray` funziona anche in `format=legacy`;
- SMPL-X: un filtro sulle rotazioni (il nodo edge usa One Euro) e un fit più accurato (ottimizzazione invece della forma chiusa) se 6,7 cm non bastano;
- take multi-persona più difficili;
- se le Jetson hanno orologi sballati, sistemarli con Chrony (sezione Time synchronization del README del nodo edge) invece di contare sulla correzione.

---

## 9. Regole
- Non committare né pushare i dati dei banchi (`bench/*/data/`, esclusi dal `.gitignore`).
- Mai scrivere password o token in file, commit, memorie o messaggi. `ice-configuration` contiene credenziali in chiaro: non citarle.
- Il modello SMPL-X è sotto licenza (solo ricerca): può stare in immagini su registry privati dell'università, non va pubblicato.
- Cambi alla produzione (manifest, tag, config delle Jetson) solo con l'ok esplicito dell'utente.
- Chiedere prima di modifiche di sistema su parco06 o sulle Jetson (sudo, servizi, rete).

## 10. Informazioni ancora mancanti
- Stato attuale del cluster K3s (dopo il blackout del 2025, da chiedere al team ICE) e se la MR !1 (`befine-edge` v5 → v6) è stata approvata e applicata. L'11-12-2026 era aperta, non ancora approvata. Punta ancora a v6: per avere il fix va portata a v7.
- `config.ini` reali delle Jetson (`/home/jetson/parco/configuration`), dove aggiungere `format=both`.
- Altri consumatori Kafka di `opera_data_human_pose_aggregator`, oltre al viewer.
- CPU dei nodi del cluster ICE su cui gira l'aggregatore (per capire se COMETH regge il tempo reale con più persone).
