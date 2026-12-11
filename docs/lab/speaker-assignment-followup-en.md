# Followup speaker: risultati e consegna

Campagna `fb0c9f6c2dd54e99a3a57bddad75572b`, completata. 72 replay salvati, 24 inferenze nuove di diarizzazione, 96 replay abbinati, un file continuo da 600 secondi. Nessun ASR rieseguito, Laya escluso. Community-1 resta default.

Lab: http://localhost:5173/lab?campaign=fb0c9f6c2dd54e99a3a57bddad75572b

## Risposta alle tre domande

1. **Qwen per parola funziona dopo correzione dell'adattatore.** Con Nemotron, errori speaker scendono da 61/648 (9,41%) a 31/648 (4,78%). 47 correzioni corrette e 17 nuovi errori; altri 14 cambi restano errati. WER invariato al 23,74%. Sottoinsieme comune con tempi validi: 52/496 → 23/496, copertura 496/834 parole gold (59,47%). Conteggi assegnazione: 553 dirette, 79 ereditate, 89 fallback. Beneficio del collegamento deterministico, non evidenza per Laya.
2. **Community-1 CPU completa tutti 12 clip entro limite osservato di 4 GiB.** Picco RSS 2,533 GiB e footprint 3,573 GiB su intera prova breve; 2 thread. Nemotron Metal: RSS 0,256 GiB e footprint 0,229 GiB; 4 thread nativi. Dispositivi e thread diversi: tempi riferiti alle configurazioni intere, nessuna equivalenza hardware.
3. **Nemotron completa 600 secondi continui in 9,86 secondi worker.** Picchi osservati RSS 0,4111 GiB, footprint 0,4114 GiB. Unico passaggio stateful `v3-offline`, mapping unico sull'intero file. DER variabile tra finestre: non certifica stabilità perfetta delle identità né produzione su audio arbitrario.

## Valutazione ES2003a, sei clip abbinati

DER include overlap. Denominatori DER speaker-secondi, distinti dalle parole WDER.

| Configurazione | DER turni collar 250 ms | DER parole collar 250 ms | DER turni collar zero | Tempo diarizzazione |
|---|---:|---:|---:|---:|
| Community-1 CPU, 2 thread | 15,95% | 13,80% | 19,79% | 389,56 s |
| Nemotron Metal, 4 thread | 18,46% | 16,51% | 21,77% | 3,63 s |

Nemotron +2,51 punti DER turni, +2,70 punti DER parole. Nemotron perde più parlato (46,86 vs 32,15 speaker-secondi), ma ha meno confusione (0,006 vs 5,40) e falsi allarmi (0,75 vs 3,58). Conteggio speaker corretto: 5/6 Nemotron, 3/6 Community-1. Nessuna promozione: criterio DER migliore di almeno un punto non soddisfatto.

| ASR congelato | Diarizzatore | WDER segmento | WDER parola corretta | Correzioni corrette / nuovi errori |
|---|---|---:|---:|---:|
| Qwen | Community-1 CPU | 76/648 = 11,73% | 17/648 = 2,62% | 65 / 6 |
| Qwen | Nemotron Metal | 61/648 = 9,41% | 31/648 = 4,78% | 47 / 17 |
| Turbo | Community-1 CPU | 12/613 = 1,96% | 48/613 = 7,83% | 5 / 41 |
| Turbo | Nemotron Metal | 2/613 = 0,33% | 70/613 = 11,42% | 0 / 68 |

Parole comuni fra modalità e diarizzatori per ciascun ASR. Denominatori Turbo/Qwen diversi: non confrontare direttamente percentuali come se avessero identica copertura. Sottoinsiemi temporali: Qwen 496/834 gold; Turbo 587/834. Testo, parole native e timestamp conservati. Turbo peggiora per parola: correzione del fallback Qwen non rende buoni timestamp di ogni backend.

## Continuità 60–660 secondi, ES2003a Array1-01

| Finestra relativa audio | Speaker previsti | DER turni collar 250 ms |
|---|---:|---:|
| 0–120 s | 2 | 24,35% |
| 120–240 s | 3 | 31,72% |
| 240–360 s | 3 | 24,17% |
| 360–480 s | 2 | 46,14% |
| 480–600 s | 2 | 16,53% |

Mapping gold globale congelato per tutte finestre. Nessun reset stato fra chunk interni. Nessuna nuova trascrizione lunga. Numero speaker locale variabile non prova, da solo, perdita di identità.

## Risorse e tempi: limiti osservati

Watchdog campionato, non quota rigida; pagine condivise possono essere contate conservativamente. RSS e footprint controllati separatamente. Intervallo obiettivo 250 ms, senza garanzia contro picchi fra campioni. Prova lunga: monitor nativo 23 campioni completi, traccia esterna solo 2 campioni; grafico esterno parziale. Riepilogo usa massimo dei picchi nativo/esterno senza riscrivere output sigillati. Nessun arresto per memoria nella campagna.

Timer monotono registrato 915,24 s; differenza fra timestamp UTC inizio/fine 1168,79 s (19m29s). Causa discrepanza non verificata. Entrambi sotto budget globale 1800 s. Non dimostrato rispetto rigido del limite di fase in tempo di orologio: fase 2 supera 900 s secondo orologio mentre rientra secondo timer monotono. Per produzione verificare comportamento durante sospensione/cambi orologio.

AMI già esaminato e incluso nelle partizioni di addestramento dichiarate; canali headset/array correlati. Un solo meeting valutazione. Risultati esplorativi; file lungo verifica quel file, non generalizzazione o memoria di sessioni molto più lunghe. Tempi diarizzazione separati da ASR originale e replay.

## Verifiche e artefatti

183 test Python, 9 test frontend, build Vite e `git diff --check` passati. Fixture includono testo/tempi invarianti, punteggiatura, ambiguità lessicali, fallback, mapping globale, timeout/cancel, cache, download limitato, blocco memoria Nemotron che esclude ulteriori inferenze, export continuo e picchi derivati. Verificata integrità di 3 campagne precedenti, 24 origini ASR e 24 output nuovi con hash. Benchmark non rilanciato dopo correzioni di consegna.

Export API JSON verificato: 168 dettagli assegnazione, 24 output diarizzazione, output nativo continuo e reference. CSV: 193 righe (24 native +168 assegnazioni +1 continua). Export locali in `lab-data/campaigns/fb0c9f6c2dd54e99a3a57bddad75572b/export.json` e `export.csv`. Manifest, readiness e riepilogo versionati in `docs/lab/`.

Preparazione futura: `bash scripts/prepare_speaker_followup.sh`; avvio esplicito: `bash scripts/benchmark_speaker_followup.sh --execute NUOVO_ID`. Riavvio protetto: `bash scripts/restart_lab.sh`. Non rilanciare ID completato. Nessuna inferenza da caricamento pagina o startup.

## Gemini tramite agy

Consulto preparatorio Flash riuscito in 42,41 s; audit finale in 32,50 s, incluso budget. Modello richiesto `Gemini 3.8 Flash (High)`, modello effettivo non esposto. Domande generali in plan/sandbox, strumenti vietati, nessun codice o dato privato. Prompt e risposte in `docs/lab/advisors/speaker-followup/`.

Accettati: separare qualità/costo/copertura, dichiarare hardware diverso e contaminazione, mantenere analisi per finestre e denominatori. Scartati: sostituire mapping globale con rimapping indipendente per finestra (nasconderebbe scambi identità), tuning temporale su valutazione, requisiti arbitrari sulla durata parole. Matrice hardware incrociata, nuovo corpus indipendente, latenze sotto carico e cpWER restano future prove, senza ampliare ciclo corrente o cambiare criteri dopo risultati.
