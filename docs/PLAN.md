# F1 Energy Lab — Piano di progetto

## Obiettivo

Studiare come il regolamento 2026 (nuove power unit con split 50/50 tra motore termico ed elettrico) ha cambiato la gestione dell'energia in F1, e costruire un agente di reinforcement learning che trova la strategia di deployment ottimale per confrontarla con quella reale dei piloti.

Domanda guida: **i piloti e le squadre gestiscono l'energia in modo ottimale? Dove si perde tempo?**

Il progetto ha tre parti:

1. **Analisi**: confronto 2025 vs 2026 della telemetria, con individuazione di lift-and-coast, clipping (calo di velocità a gas pieno in rettilineo) e zone di ricarica.
2. **Modello self-supervised**: un transformer allenato sui giri per ottenere embedding e anomaly score, usati per individuare i pattern energetici in modo più robusto delle euristiche.
3. **Reinforcement learning**: simulatore longitudinale semplificato più agente RL che decide dove usare e dove ricaricare l'energia per minimizzare il tempo sul giro.

Hardware: una GPU NVIDIA RTX 5070 Ti (Blackwell, sm_120, 16 GB VRAM; verificata con `check_gpu.py`: ~99 TFLOPS bf16).

---

## Come lavorare (istruzioni per Claude Code)

- Procedi **una fase alla volta**, nell'ordine. Prima di iniziare una fase, proponi un piano dettagliato e aspetta la mia conferma.
- A fine fase, verifica i **criteri di accettazione**: esegui i test, mostra i numeri e i grafici chiave. Poi fermati e riassumi cosa è stato fatto e cosa resta aperto.
- Non inventare valori del regolamento FIA: mettili in un file di configurazione con un commento `# TODO: verificare nel regolamento tecnico FIA 2026` se non sono confermati.
- Se un'ipotesi sui dati si rivela sbagliata (colonne mancanti, sessioni vuote, frequenza diversa), fermati e dimmelo invece di aggirarla in silenzio.
- Commit piccoli e frequenti, con messaggi in inglese in stile Conventional Commits.

---

## Fase 0 — Setup del repository

- Python 3.12, gestione dipendenze con `uv`.
- PyTorch con build per **CUDA 12.8 o successivo** (necessaria per le GPU Blackwell). Script `scripts/check_gpu.py` che stampa dispositivo, VRAM e fa un piccolo matmul in bf16.
- Strumenti: `ruff` (lint e format), `pytest`, `pre-commit`, `mypy` (in modalità non rigida all'inizio).
- CI su GitHub Actions: lint e test (solo CPU).
- Struttura:

```
f1-energy-lab/
├── src/f1el/
│   ├── data/          # download, cache, pulizia, ricampionamento
│   ├── track/         # segmentazione del circuito (rettilinei, curve, zone di frenata)
│   ├── analysis/      # euristiche energetiche, confronto 2025 vs 2026
│   ├── models/        # modello self-supervised
│   ├── sim/           # simulatore del veicolo + ambiente Gymnasium
│   ├── rl/            # training e valutazione degli agenti
│   └── viz/           # grafici riutilizzabili (Plotly)
├── configs/           # YAML: sessioni, iperparametri, parametri regolamento
├── notebooks/         # solo esplorazione; la logica sta in src/
├── scripts/           # entry point CLI
├── tests/
├── reports/           # figure e risultati esportati per il sito
└── data/              # ignorata da git (raw/, interim/, processed/)
```

**Criteri di accettazione:** `uv sync` funziona, `check_gpu.py` vede la 5070 Ti, la CI è verde.

---

## Fase 1 — Pipeline dati

- Sorgente principale: **FastF1** (telemetria, giri, gomme, meteo). **Jolpica** per i risultati e i calendari. **OpenF1** solo dove serve qualcosa che FastF1 non dà.
- Sessioni: Qualifiche e Gara, stagioni **2025 e 2026**. Lista configurabile in `configs/sessions.yaml`.
- Cache locale di FastF1 abilitata, con download che rispettano i limiti di richiesta e riprendono da dove si erano fermati.
- Salvataggio in **Parquet**, partizionato per `season/event/session`.
- **Ricampionamento sulla distanza**: la telemetria pubblica è a circa 3,7 Hz. Allinea ogni giro su una griglia di distanza fissa (default ogni 10 m, configurabile), con interpolazione documentata. Tieni anche una colonna che indica quanto è lontano il campione reale più vicino, per sapere quanto è affidabile ogni punto.
- Filtri di qualità: escludi giri di uscita e rientro ai box, giri con Safety Car o VSC, giri incompleti. Ogni esclusione va registrata con il motivo.
- Validazione con `pandera` o simile: range plausibili di velocità, giri motore, marcia.

**Criteri di accettazione:** un comando `python -m f1el.data build --season 2025 2026` costruisce il dataset completo; report con il numero di giri validi per evento; test sul ricampionamento (la lunghezza del giro ricampionato è coerente con la lunghezza del circuito entro l'1%).

> **Aggiornato (2026-12-21, vedi `docs/decisions.md`):** il confronto diretto con la lunghezza ufficiale (linea centrale) non regge, perché le auto percorrono la traiettoria di gara. Il criterio è ora di coerenza: per ogni circuito le mediane delle sessioni (Q/R, 2025/2026) entro lo 0,5% tra loro e la mediana del circuito entro il 3% dalla lunghezza ufficiale.

---

## Fase 2 — Segmentazione del circuito ed euristiche energetiche

- **Segmentazione**: dai dati X/Y e dalla velocità, individua automaticamente rettilinei, zone di frenata e curve per ogni circuito. Il risultato è una mappa del circuito riutilizzata nelle fasi successive.
- **Euristiche** (prima versione, interpretabile):
  - *Lift-and-coast*: acceleratore ~0 e freno 0 prima di una zona di frenata, con durata minima configurabile.
  - *Clipping / derating*: gas pieno in rettilineo ma accelerazione longitudinale che crolla o velocità che cala.
  - *Zone di ricarica*: frenate e tratti a gas parziale.
- **Analisi 2025 vs 2026**: per circuito, squadra e pilota: metri di lift-and-coast per giro, frequenza e posizione del clipping, velocità massima e minima, profilo di velocità medio sovrapposto.
- Grafici Plotly: mappe del circuito colorate per evento energetico, profili di velocità sovrapposti 2025 vs 2026.

**Criteri di accettazione:** notebook `02_energy_heuristics` che produce le figure principali; almeno tre circuiti presenti in entrambe le stagioni analizzati; un breve testo in `reports/findings_v1.md` con le osservazioni, distinguendo ciò che è certo da ciò che è un'ipotesi.

---

## Fase 3 — Modello self-supervised sulla telemetria

- Input: finestre di telemetria ricampionata sulla distanza (velocità, acceleratore, freno, marcia, giri motore, accelerazione derivata), normalizzate per circuito.
- Modello: piccolo **transformer encoder** con obiettivo di **masked reconstruction** (stile MAE), più un embedding per giro e per segmento. Dimensioni pensate per 16 GB di VRAM: mixed precision bf16, gradient checkpointing solo se serve.
- Split: per evento, mai casuale per giro (evita il leakage tra giri della stessa gara). Tieni da parte alcuni circuiti interi come test.
- Uso del modello:
  - **anomaly score** = errore di ricostruzione locale, per individuare tratti anomali che le euristiche non vedono;
  - **probing lineare** sugli embedding usando le etichette euristiche della Fase 2, per vedere se il modello ha imparato i pattern energetici;
  - **ricerca di giri simili** per pilota o circuito.
- Tracciamento degli esperimenti con TensorBoard o MLflow (locale, niente account esterni obbligatori).

**Criteri di accettazione:** curva di loss stabile; errore di ricostruzione sui circuiti di test confrontato con una baseline semplice (interpolazione lineare sulle parti mascherate); probing che batte una baseline sulle feature grezze; figure con esempi di anomalie individuate.

---

## Fase 4 — Simulatore del veicolo e ambiente RL

- **Simulatore longitudinale** semplificato, per circuito:
  - profilo di velocità massima in curva ricavato dai dati reali (limite di aderenza per segmento);
  - potenza del motore termico e del motore elettrico, resistenza aerodinamica, frenata;
  - batteria con stato di carica, limiti di energia recuperabile e utilizzabile per giro;
  - tutti i parametri in `configs/regs_2026.yaml`, da verificare nel regolamento tecnico FIA 2026.
- **Calibrazione**: con una strategia di deployment presa dai dati reali, il simulatore deve riprodurre il tempo sul giro reale con un errore piccolo (obiettivo: sotto l'1,5%). Documenta i parametri stimati e il metodo.
- **Ambiente Gymnasium**: lo stato comprende posizione sul giro, velocità, stato di carica e segmento corrente; l'azione è il livello di deployment o di ricarica; la ricompensa è legata al tempo sul giro, con un vincolo sullo stato di carica a fine giro (o su più giri consecutivi).
- Versione **vettorizzata** per simulare molti episodi in parallelo su GPU (PyTorch o JAX, scegli e motiva).

**Criteri di accettazione:** test di coerenza fisica (energia conservata, nessuna velocità oltre i limiti di curva); errore di calibrazione riportato per ogni circuito; l'ambiente supera `gymnasium.utils.env_checker`.

---

## Fase 5 — Agente RL e confronto con la realtà

- Baseline: strategie a regole (deployment uniforme, tutto in rettilineo, imitazione della strategia reale media).
- Agente: **PPO** (CleanRL o implementazione propria leggibile), poi eventualmente **SAC** per azioni continue. Più seed per ogni esperimento, con media e deviazione standard.
- Generalizzazione: allenamento su alcuni circuiti e test su circuiti mai visti.
- **Confronto con i dati reali**: per ogni circuito, quanto tempo sul giro guadagna l'agente rispetto alla strategia reale ricostruita? Dove usa l'energia in modo diverso? Mappe del circuito affiancate (reale vs agente).
- Discussione onesta dei limiti: modello semplificato, assenza di traffico, gomme e strategia di gara non modellate, dati pubblici a bassa frequenza.

**Criteri di accettazione:** l'agente batte tutte le baseline a regole nel simulatore; tabella dei risultati per circuito con più seed; `reports/findings_v2.md` con le conclusioni.

---

## Fase 6 — Portfolio e pubblicazione

- **Demo** per filippovicentini.dev: pagina statica con grafici Plotly interattivi esportati da `reports/` (scelta del circuito, confronto 2025 vs 2026, reale vs agente). Niente backend obbligatorio.
- **README** curato: domanda, risultati principali con 2–3 immagini, come riprodurre, limiti.
- **Articolo** (in `reports/article.md`) che racconta le scoperte, non il codice.
- **Model card** per il modello self-supervised e per l'agente.
- Workflow di GitHub Actions che, dalla stagione 2027, aggiorna i dati e le figure dopo ogni GP.
- Dati: non ripubblicare la telemetria grezza nel repository; pubblica solo dati derivati e aggregati, e cita le sorgenti (FastF1, Jolpica, OpenF1). Uso non commerciale.

**Criteri di accettazione:** la demo si apre in locale da una pagina statica; un clone pulito del repository riproduce le figure principali seguendo il README.
