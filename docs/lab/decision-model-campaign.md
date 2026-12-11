# Campagna decision model EN — implementazione e primo test reale

Consegna 7 ottobre 2026, branch `benchmark-lab`. Campagna preparata; **nessun benchmark reale avviato, nessun nuovo dataset/peso scaricato, nessun modello pesante caricato**. Nessun commit/push.

Manifest validato: [decision-model-en.manifest.json](decision-model-en.manifest.json). 12 audio esistenti × 55,5 secondi = 666 secondi / 11,1 minuti. Due canali per intervallo, stesso gold verificato. Calibrazione ES2002a: 60–115,5; 226,5–282; 282–337,5. Valutazione ES2003a: 60–115,5; 226,5–282; 393–448,5. Canali correlati; un solo meeting di valutazione, risultati esplorativi.

Hash audio/reference verificati; reference della coppia identiche. Intervalli valutazione assenti dai precedenti risultati smoke pubblici. Vecchio run parziale aveva selezionato Array1-01 4 ma non prodotto risultati né preparazioni: controllo esposizione ora distingue selezione da elaborazione. Avvio rivalida anche metadati/hash rispetto manifest preparato.

Campagna locale eseguita il 8 ottobre 2026: `d6a717214d5f4b8dbda54716464fa387`, record in `lab-data/campaigns/`. Audio canonici riutilizzati; nessuna duplicazione audio per manifest. Suite locale complessiva circa 126,5 MB, limite 2 GB.

## Risultati reali — 8 ottobre 2026

Campagna `d6a717214d5f4b8dbda54716464fa387` avviata dalla chat tramite API e conclusa in **14 min 33 s**, inclusi completamento diagnostico e tempo fra interventi; esecuzione principale 12 min 53 s. Limite 2 ore non esaurito. Nessun nuovo dataset/peso scaricato. Whisper/Community-1/Laya locali verificati prima dell'avvio. Nessun commit/push.

**Esito: questa configurazione non supporta introduzione di Laya live.** Valutazione held-out: nessuna correzione speaker, stesso WDER/DER, costo aggiunto. Calibrazione default: Laya aggiunge 8 errori su parole allineate; tra le sole parole modificate con gold temporale utilizzabile, 0 corrette su 2. Contesto 5 o soglia 0,95 eliminano queste modifiche ma non producono guadagno. Tutti sei sweep completati; default contesto 2/soglia 0,90 conservato, finalista assente, nessuna conferma completa da audio o promozione.

Valutazione: 6/6 clip abbinati, 333 s audio, 834 parole reference, 236 errori testo, 613 parole correttamente allineate e 12 errori speaker. WER **28,30%**, DER grezzo Pyannote **15,95%**, DER prodotto **28,21%**. WDER condizionale alle corrispondenze lessicali esatte.

| Variante | WDER | DER prodotto | Secondi equivalenti | RTF equivalente | Peak RSS osservato |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,96% | 28,21% | 97,67 | 0,293 | 1,81 GiB |
| Acoustic | 1,96% | 28,21% | 97,68 | 0,293 | 1,81 GiB |
| Laya temporale | 1,96% | 28,21% | 136,53 | 0,410 | 2,15 GiB |
| Acoustic + Laya | 1,96% | 28,21% | 132,56 | 0,398 | 1,81 GiB |

Tempi equivalenti includono preparazione e inferenze originali recuperate dalla cache; tempi reali/replay distinti nell'export. Cache calda riduce RSS/replay della combinazione: tabella non rappresenta prova completa a freddo. RSS non comprende tutta memoria GPU/unificata. Valutazione Laya: 3 conferme, 22 astensioni, 0 modifiche, 0 nuovi errori. Proposte raw valutabili: 9 corrette, 0 errate; 8 UNKNOWN, 0 unavailable. Conteggi hanno coperture diverse e non sono una singola distribuzione di probabilità. Blocchi: 13 soglia, 1 margine, 1 veto.

**Limiti decisivi:** controllo deterministico per parola disponibile soltanto su 1/6 clip, per timestamp non coerenti negli altri. 302/613 parole hanno gold temporale utilizzabile per diagnostica; 15 segmenti misti/overlap e 8 casi con reference insufficiente. Limite teorico locale di correzioni segmentali valutabili: 0; non significa assenza di errori nella baseline. Con soli 12 errori speaker allineati, campione non può dimostrare 18 recuperi richiesti da precisione 90% su almeno 20 parole cambiate. Nessuna generalizzazione statistica: un meeting held-out, canali correlati.

Controllo etichette: primi 10 trigger di calibrazione ordinati per chiave; 5 con almeno due candidati, 10 permutazioni eseguibili. **1/10 cambia proposta e accettazione**; score delta massimo 0,668. Sensibilità a etichette/ordine da chiarire prima di uso live. Primo tentativo fallito per interprete privo di Laya; launcher corretto per usare ambiente semantico isolato e diagnostica ripetuta entro budget originale, dopo conclusione degli altri worker. Nessun tuning o riscrittura dei risultati held-out. Pyannote 3.1 non disponibile offline; controlli esplicitamente `unavailable`.

Tre consulti della campagna ricevuti in plan+sandbox: Pro protocollo 30,08 s, Flash calibrazione 37,35 s, Pro finale 23,31 s. Solo domande metodologiche generali, nessun codice/dato privato trasmesso. Modello effettivo non esposto dal CLI; modelli richiesti e risposte complete conservati. Accettati mapping fisso, freeze, campioni abbinati e costi separati; scartati cascata fra varianti, nuovo denominatore WDER, soglie dinamiche/significatività su un solo meeting e reference sintetiche. Motivazioni nei record advisor.

Lab: polling reale ogni 3 s, fase/attività/clip/variante/RSS, tempo trascorso e budget residuo, stato terminale, grafici paired, dettaglio audio/reference/baseline/risultato, export JSON/CSV. Apertura pagina/startup non avvia inferenza. Server riavviato soltanto a worker inattivi.

[Summary verificabile](decision-model-en.results.json). [Stato finale](campaign-final-status.jpg), [grafici finali](campaign-final-charts.jpg). Export completo locale: `lab-data/campaigns/d6a717214d5f4b8dbda54716464fa387/export.json` e `export.csv`, disponibili anche nel Lab. Verifiche aggiornate: 128 test Python, 6 frontend, build; preflight offline e controllo gate; ascolto/player e pannello reale.

Prossimo esperimento consigliato: timestamp affidabili e controllo per parola, detector/candidati su errori realmente correggibili, più meeting con speaker gold e sufficiente numero di errori baseline. Mantenere default attuale finché evidenza non migliora; nessun nuovo esperimento avviato automaticamente.

## Comandi

Preparazione/validazione, senza inferenza:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/prepare_lab_campaign.sh
```

Lettura/export campagna salvata, senza inferenza:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/prepare_lab_campaign.sh --id d6a717214d5f4b8dbda54716464fa387 --output /tmp/decision-model-en.json
```

**Per un nuovo test**, preparare un nuovo record e sostituire `NUOVO_ID` con ID restituito; campagna qui documentata è già conclusa. Avvio esplicito:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/benchmark_lab_campaign.sh --execute NUOVO_ID
```

Cancellazione da altro terminale:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/prepare_lab_campaign.sh --id d6a717214d5f4b8dbda54716464fa387 --cancel
```

Riavvio sviluppo:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/restart_lab.sh
```

Riavvio rifiutato se gate pesante occupato, job attivo/in coda o controlli locali non disponibili. Script preparazione rifiuta `--execute`. CLI equivalente: `python -m backend.lab_cli campaign decision-model-en`; inferenza richiede `--execute` esplicito. Per ripetere campagna terminata, preparare nuovo record; precedenti risultati restano leggibili.

## Contratti sperimentali

ASR iniziale: large-v3-turbo / whisper.cpp / Balanced / EN / glossario vuoto / speaker automatici / Community-1. Large-v3 e Qwen registrati come futuri confronti. Lab consente Community-1/3.1 e glossario esplicito; campagna mantiene configurazione iniziale fissata.

Origine ASR sigillata separatamente da snapshot diarizzazione/acustica. Controllo 3.1 riusa testo, parole e timestamp raw ASR. Solo pesi offline completi; assenza marcata `unavailable`, senza tentare inferenza/download.

Quattro varianti: baseline, acoustic, Laya con supporto temporale, acoustic + Laya. Tutte leggono contesto originale. Semantica isolata conserva candidati, soglie, margine e astensione; nessuna assegnazione senza supporto temporale. Combinazione conserva decisioni acustiche accettate, ma acquisisce comunque predizioni semantiche grezze di tutti trigger. Gold entra solo in scoring/diagnostica.

Cache raw sigillata con SHA-256 e lock per chiave. Origine, audio hash, candidati/etichette, contesto, prompt/adapter, asset modello/tokenizer, SDK e parametri inferenza identificano predizione. Soglie accettazione escluse. UNKNOWN valido; fallimenti espliciti non sigillati come predizioni riutilizzabili. Sweep cache-only non invoca modello su miss. Prove complete usano scope nuovo per realizzazione, evitando riuso di inferenza semantica fra ripetizioni.

WDER condizionale alle corrispondenze lessicali esatte, con mapping baseline fisso. DER prodotto distinto da DER Pyannote grezzo. Controllo deterministico per parola richiede timestamp reali coerenti e stesso mapping. Diagnostica precisione correzioni usa gold speaker unico e midpoint predetto dentro parola gold ±250 ms. Segmenti misti/overlap e reference insufficienti restano separati. Conferme non contano come correzioni. Raw unavailable distinto da UNKNOWN; metriche mancanti restano null.

Conteggi: errori saltati dal detector, candidati non rappresentabili, proposta corretta/errata/UNKNOWN/unavailable, blocchi soglia/margine/veto, conferme, correzioni, nuovi errori, astensioni. Limite teorico correzioni solo nello scoring. Dettagli audio/reference/baseline/risultato ascoltabili; export include conteggi, denominatori, copertura, configurazione/provenienza e tempi.

Costi originali load/predict e replay distinti. RTF equivalente include predizioni originali e overhead reale dei worker, normalizzando un singolo caricamento modello quando cache mescola batch diversi; costo originale dei batch resta registrato. Tempo effettivo supervisionato separato. Acustica estratta durante preparazione conteggiata nelle varianti che la usano. RSS processo/tree, esclusa parte memoria GPU/unificata.

## Fasi future

1. Calibrazione default, quattro varianti.
2. Contesto 2/5; soglia semantica 0,85/0,90/0,95, margine 0,15 e change confidence 0,85. Raw cache riusata negli sweep; permutazioni su primi dieci trigger ordinati per chiave stabile; eventuale controllo 3.1 offline.
3. Valutazione con parametri **e identità finalista congelati sulla calibrazione**. Nessuna scelta del vincitore usando valutazione; sei clip abbinate richieste per selezione.
4. Conferma completa finalista oppure audit diagnostico da risultati salvati e controllo 3.1 disponibile.

Budget 7200 secondi globali, massimo 1800 per fase, un worker pesante, 2 thread/8 GiB RSS. Consulenze, caricamento, inferenza e scoring inclusi. Cancellazione/deadline terminano processi e preservano completati; prelaunch oltre deadline vietato. Confronti abbinati per clip **e ripetizione**. JSON atomici verificano spazio temporaneo sotto lock disco.

Criteri esplorativi: guadagno WDER ≥1 punto rispetto baseline/acoustic; precisione ≥90% su ≥20 parole modificate valutabili; nuovi errori ≤1/100 parole allineate; aumento DER prodotto ≤1 punto. Controllo per parola mancante o sufficiente a spiegare vantaggio impedisce giudizio promettente. Evidenza insufficiente conserva default; nessuna promozione automatica.

## API/UI

`GET/POST /api/lab/campaigns`, `GET /{id}`, `POST /{id}/start`, `POST /{id}/cancel`, `GET /{id}/export?format=json|csv`, `GET /{id}/sweeps/{context}-{threshold}` sotto prefisso campagne. Preparazione e pagina non avviano inferenza. Lab mostra “pronta, non eseguita”, scelta fase/configurazione/sweep, grafici e diagnostica. Vecchi run non riscritti.

## Verifica

`scripts/check_quality.sh`: **128 test Python, 6 test frontend, build Vite passati**. Fixture coprono isolamento gold/origine, varianti/supporto, cache/UNKNOWN/hash/policy/costi batch misti, ASR riuso, mapping/permutazioni, timestamp/overlap, paired repetitions, soglie/guardrail, finalista congelato, budget/cancel/prelaunch, disco, API/export/assenza inferenza in preparazione. Suite esistente conservata; test timeout aggiornato per distinguere rifiuto prima avvio da cleanup dopo avvio.

UI manuale: preparazione dal pulsante produce ready; selezione configurazione, grafici, dettaglio diagnostico su fixture isolata ricavata da smoke già salvato; player AMI riproduce audio, poi fermato. Fixture temporanea rimossa senza alterare run precedenti. [UI pronta](campaign-ready.png), [diagnostica fixture](campaign-diagnostics-fixture.png). Benchmark reale successivo completato come riportato sopra; nessun miglioramento dimostrato nella configurazione valutata.

## Consulenze Gemini della consegna 7 ottobre

Record in [advisors/](advisors/). Tre checkpoint obbligatori tentati; indisponibilità finale non blocca verifiche locali, come piano.

| Checkpoint | Modello richiesto | Esito |
|---|---|---|
| Prima modifiche | gemini-3.1-pro-high | Risposta ricevuta nella prima parte sessione; prompt e estratto recuperati dal passaggio di contesto |
| Dopo motore/diagnostica | gemini-3.8-flash-high | Risposta ricevuta; prompt/estratto recuperati. Replica per stdout completo: timeout 120 s |
| Finale, plan + sandbox | gemini-3.1-pro-high | Timeout 120 s; prompt/stato registrati. Revisione supplementare ricevuta in 42 s, esclusa da attestazione plan perché CLI segnalava flag incompatibile; flag rimosso prima tentativo finale |

CLI testuale non espone modello effettivo: campo `effective_model` null; modello richiesto esplicito, nessun fallback inventato. Prime due risposte archiviate come estratti dichiarati, non trascrizioni complete. Review supplementare completa preservata. Nessuna modifica delegata; solo estratti verificati, senza config personali, credenziali o storico estraneo. Future campagne hanno stessi hook protocollo/calibrazione/finale, massimo 120 secondi ciascuno, nessun tuning dei criteri dopo valutazione.

Accettati: scope audio cache, lock scrittori, cache-only senza fallback, abbinamenti completi e budget scritture atomiche. Scartati con motivazione nei JSON: non salvare UNKNOWN, escludere load/overhead dal costo, cambiare denominatore WDER, rimuovere clip prive di controllo per parola per favorire subset, ipotetiche race già coperte da gate/supervisore e premessa Community-1 senza autenticazione. Confronto utile per contratti e checklist; rilievi specifici verificati localmente prima di applicarli.
