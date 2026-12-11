# Confronto ASR e attribuzione speaker — 8 ottobre 2026

Campagna `7af096132cd84c6d97415cdf5e8a403f` completata. Qwen selezionato su calibrazione, poi migliore WER anche su valutazione; attribuzione speaker baseline peggiore. Default large-v3-turbo invariato. Laya non eseguito: nessuno dei sei clip Qwen ha word control pienamente valutabile. Nessuna conclusione positiva o negativa sul beneficio Laya da questo ciclo.

[Apri Lab](http://localhost:5173/lab?campaign=7af096132cd84c6d97415cdf5e8a403f). Export completi JSON/CSV in `lab-data/campaigns/7af096132cd84c6d97415cdf5e8a403f/`; riepilogo strutturato in `docs/lab/asr-comparison-en.results.json`.

Valutazione ES2003a: sei clip, 333 secondi, 834 parole gold contando entrambi i canali. WER microaggregato, WDER ordinario con proprio denominatore. WDER comune: stessa intersezione di 568 parole correttamente trascritte da tutti i sistemi (68,11% del gold). Nessuna metrica assente sostituita con zero.

| ASR | WER errori/gold | WDER errori/allineate | WDER comune | DER prodotto | Timestamp validi | Tempo equivalente | RTF | RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| turbo | 28.30% (236/834) | 1.96% (12/613) | 1.76% | 28.21% | 95.43% | 91.10s | 0.274 | 1.83 |
| v3 | 25.78% (215/834) | 1.72% (11/638) | 1.76% | 31.60% | 95.66% | 134.56s | 0.404 | 3.69 |
| qwen | 23.74% (198/834) | 11.73% (76/648) | 10.56% | 48.24% | 76.70% | 118.49s | 0.356 | 1.53 |

Qwen riduce WER di 4,56 punti rispetto Turbo (38 errori in meno); large-v3 di 2,52 punti (21 errori in meno). Sul subset speaker comune, Turbo e v3: 10/568 errori; Qwen: 60/568. Community-1 grezzo identico per tutti: DER 15,95%. DER prodotto comprende confini ASR e attribuzione, quindi non misura soltanto diarizzatore. Qwen conserva chunk nativi da 30s: assegnazione per segmento attraversa cambi speaker.

| ASR | WER calibrazione ES2002a | WER headset valutazione | WER array valutazione |
|---|---:|---:|---:|
| turbo | 28.42% | 26.14% | 30.46% |
| v3 | 39.68% | 20.86% | 30.70% |
| qwen | 21.98% | 19.90% | 27.58% |

Controllo deterministico per parola: valutabile su 1/6 clip Turbo e 2/6 v3, 0/6 Qwen. Sugli stessi clip, Turbo WDER 12/84 → 14/84 (14,29% → 16,67%); v3 10/172 → 27/172 (5,81% → 15,70%). DER prodotto migliora su questi subset, ma WDER peggiora. Copertura piccola e diversa: nessun confronto causale generale, nessuna promozione. Intersezione word control tra tutti ASR vuota; metriche comuni controllo assenti.

Validità timestamp indica coerenza tecnica, non accuratezza temporale. Diagnostica conserva intervalli nativi, punti a durata zero, offset, tokenizzazione e mismatch; nessun repair guidato da gold. Nessun offset errato verificato da correggere. Whisper Balanced senza DTW; Qwen con forced aligner locale. Copertura Qwen conservativa: mismatch tra testo e parole native penalizzano diagnostica anche quando mascheramento lessicale può verificare conversione del trattino.

Correzione scoring durante esecuzione: primo tentativo `cc48ac8675df45459adada929a69d5f2` annullato e preservato, escluso dalle conclusioni. Vecchio scorer scartava intero chunk attraversante UEM quando una parola aveva durata zero: WER Qwen 100% artefatto, non risultato modello. Nuovo scorer usa esclusivamente anchor nativi finiti (anche punti) per mascherare testo; conserva normalizzazione testo e converte solo identità verificata come user-friendly → userfriendly dell’allineatore. Punti non diventano intervalli per word control. Testo di confine senza anchor o corrispondenza verificabile rende WER/WDER non disponibili, non cancellazioni. Stesso scorer per tutti ASR, gold confinato a scoring.

Costi valutazione (secondi misurati backend; timer interni e wall non necessariamente additivi):

| ASR | Conversione | Caricamento | ASR | Alignment | Diarizzazione equivalente |
|---|---:|---:|---:|---:|---:|
| turbo | 0.24 | 4.76 | 26.64 | 0.00 | 61.51 |
| v3 | 0.29 | 11.92 | 69.01 | 0.00 | 61.51 |
| qwen | 0.24 | 12.71 | 30.29 | 7.66 | 61.51 |

Turni Community-1 preparati una volta per ciascuno dei 12 clip; costo fisico contato una volta nel budget. Tempo equivalente tabella attribuisce stessi turni ad ogni ASR. Modelli caricati in processi separati per clip; filesystem cache OS non controllata. Refiner/replay non eseguiti, nessun costo Laya. RSS campionato albero processi esclude parte Metal: Qwen peak process footprint 3,19 GiB e MLX peak 3,40 GiB salvati separatamente, watchdog Qwen 4 GiB mantenuto. Limite campagna 8 GiB/2 thread/un worker. Nessun download.

Nuova campagna 584,55s (9m45s); tentativo annullato 343,20s; totale benchmark 927,75s (15m28s), incluso audit finale 30,73s. Budget residuo ridotto dal primo tentativo: 6856,80s; massimo autorizzato complessivo 7200s, massimo fase 1800s. Pro/Flash sviluppo esclusi dal benchmark. Nessun altro lavoro interrotto.

Casi ascoltabili (titoli catalogo, intervalli originali; dettaglio Lab mostra reference, testo, parole native, turni e problemi):

| Partizione / ASR | Caso | Intervallo sorgente | WER |
|---|---|---|---:|
| calibration / turbo / migliore | ES2002a Mix-Headset 1 | 60–115.5s | 16.00% |
| calibration / turbo / peggiore | ES2002a Array1-01 4 | 226.5–282s | 55.71% |
| calibration / v3 / migliore | ES2002a Array1-01 1 | 60–115.5s | 23.33% |
| calibration / v3 / peggiore | ES2002a Array1-01 5 | 282–337.5s | 84.31% |
| calibration / qwen / migliore | ES2002a Mix-Headset 1 | 60–115.5s | 16.00% |
| calibration / qwen / peggiore | ES2002a Array1-01 4 | 226.5–282s | 54.29% |
| evaluation / turbo / migliore | ES2003a Mix-Headset 1 | 60–115.5s | 16.45% |
| evaluation / turbo / peggiore | ES2003a Array1-01 4 | 226.5–282s | 38.97% |
| evaluation / v3 / migliore | ES2003a Mix-Headset 7 | 393–448.5s | 12.40% |
| evaluation / v3 / peggiore | ES2003a Array1-01 4 | 226.5–282s | 42.65% |
| evaluation / qwen / migliore | ES2003a Mix-Headset 1 | 60–115.5s | 14.47% |
| evaluation / qwen / peggiore | ES2003a Array1-01 4 | 226.5–282s | 38.97% |

Gemini tramite agy: tre consulti metodologici generali, modalità plan/sandbox, strumenti vietati, nessun codice/dato privato inviato. Pro richiesto gemini-3.1-pro-high prima sviluppo (28,77s); Flash richiesto gemini-3.8-flash-high dopo adattatore (30,79s); Pro richiesto gemini-3.1-pro-high audit finale (30,73s). Tutti done; CLI non espone modello effettivo. Prompt, risposta e decisioni conservati in docs/lab/advisors/asr-comparison e advisor della campagna.

Accettati confronti abbinati, copertura comune esplicita, preservazione timestamp, selezione congelata e necessità futura di meeting nuovi. Scartati cambi denominatore WDER, timing artificiali, nuove soglie/criteri post valutazione, significatività su un meeting e deduzione non supportata che modelli abbiano imparato questo meeting. Nuovi stress test overlap/parole rare/accenti rinviati. Nessun tuning dopo valutazione.

Verifiche: 145 test Python suite completa passati; 17 test ASR mirati ripassati dopo reset contatori fase. Test frontend e build passati. UI con fixture prima avvio, fixture rimossa; UI reale finale con grafici, filtri, dettaglio audio/reference ed export. 36 risultati verificati: hash audio/reference, 12 seal turni, turni identici tra ASR e mapping fisso. Campagna precedente d6a717214d5f4b8dbda54716464fa387 record hash e09dd78651845ad0c149a8a6574dc56f258daed7f798c968055597f276c5a994 invariato. Lab circa 257,5 MB contro budget 2 GB. Nessun commit/push.

Limiti: due meeting, tre intervalli per meeting, canali correlati; ES2003a già esaminato. Gold AMI manuale v1.6.2 (CC BY 4.0), turni di trascrizione con pause interne, non scoring SAD ufficiale. Italiano e Pyannote 3.1 esclusi. Dataset non dimostra generalizzazione. Laya non ha nuove correzioni/astensioni da questo ciclo: metriche refiner assenti, non zero. Criteri Laya precedenti invariati (≥1 punto WDER, ≥90% precisione su ≥20 parole modificate, ≤1 nuovo errore/100 allineate, DER prodotto +≤1 punto), non valutabili qui.

Passo successivo consigliato: audit anchor Qwen su casi reali e controllo per parola con copertura esplicita; quindi ripetere confronto su nuovi meeting non esaminati. Qwen candidato esplorativo ASR, Turbo resta default. Benchmark aggiuntivi non avviati.

Comandi (preparazione senza inferenza, esecuzione esplicita API, riavvio protetto):

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/prepare_asr_campaign.sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/benchmark_asr_campaign.sh --execute CAMPAIGN_ID
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/restart_lab.sh
```

Non rieseguire ID completato: preparare nuova campagna. Startup e caricamento pagina non avviano inferenza.
