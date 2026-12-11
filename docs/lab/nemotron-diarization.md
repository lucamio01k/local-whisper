# Nemotron 3 integrazione e avvio campagna

Campagna `bad83cfaa4804349b7c48dca8354aafb` conclusa parziale in **87,27 secondi**, audit Flash incluso. Nemotron completati 12 clip e 48 replay ASR entro watchdog 4 GiB. Community-1 arrestato sul primo clip a 4.307.502.904 byte footprint (4,012 GiB), RSS 459.505.664 byte (0,428 GiB); altri 11 clip saltati. Nessun confronto abbinato, nessun aumento memoria. Default Community-1 invariato.

## Risultati reali con 4 GiB

Picchi campionati sull’intero worker, usando massimo fra monitor supervisore/runtime senza sommare RSS e footprint. Output originali sigillati conservati; riepilogo corretto per processi brevi che possono sfuggire a uno dei campionatori. Nemotron: RSS massimo 0,257 GiB e footprint massimo 0,232 GiB sui 12 clip. Totale timer worker 7,65 s su 666 s audio; wall supervisore 15,96 s (include avvio processi). Caricamento/inferenza separati restano assenti se runtime non fornisce misura verificabile. Costi descrivono Nemotron 4 thread e Community-1 2 thread, senza parità di risorse.

| Nemotron, gold | Calibrazione ES2002a | Valutazione ES2003a |
|---|---:|---:|
| DER turni, collar 250 ms | 33,01% | 18,46% |
| DER turni, collar zero | 39,33% | 21,77% |
| DER intervalli parola, collar 250 ms | 21,48% | 16,51% |
| DER intervalli parola, collar zero | 26,52% | 19,43% |
| Conteggio speaker corretto | 2/6 clip | 5/6 clip |

DER valutazione turni 250 ms: 47,613 / 257,956 secondi speaker; confusione 0,006 s, parlato perso 46,859 s, falsi allarmi 0,748 s. Reference con pause e reference parola producono risultati diversi, senza modifiche al gold.

| ASR salvato, valutazione | WER invariato | WDER segmento | WDER parola | Assegnazioni parola dirette / ereditate / fallback |
|---|---:|---:|---:|---:|
| Turbo | 28,30% (236/834) | 0,33% (2/613) | 11,42% (70/613) | 668 / 32 / 0 |
| Qwen | 23,74% (198/834) | 9,41% (61/648) | 9,41% (61/648) | 0 / 0 / 721 |

WDER tabella usa denominatori ordinari propri; nessun confronto comune fra diarizzatori disponibile. Qwen in modalità parola ricade interamente su segmento: contratto testo/parole non corrispondente richiesto dalla funzione applicativa. Non dimostra efficacia dell’assegnazione per parola Qwen. Turbo parola peggiora rispetto segmento su questo campione; timestamp tecnicamente validi non garantiscono confini accurati. Testo, ordine e tempi nativi non corretti né inventati.

Miglior caso Nemotron valutazione: ES2003a Mix-Headset 1, sorgente 60–115,5 s, DER 11,87%. Peggior caso: ES2003a Mix-Headset 4, 226,5–282 s, DER 26,34%. Casi ascoltabili nel Lab.

**Giudizio:** Nemotron leggero e operativo sui clip brevi del campione. Superiorità rispetto Community-1 non valutabile: zero clip abbinati al limite scelto. Nessuna promozione. Registrazioni lunghe e meeting indipendenti restano prove successive; mancato rispetto 4 GiB di questa configurazione Community-1 non è misura universale del modello.

[Lab della campagna](http://localhost:5173/lab?campaign=bad83cfaa4804349b7c48dca8354aafb).

## Asset e vincolo risorse

Runtime ufficiale NeMo-Speech.cpp v0.2.0, archivio macOS ARM64 Metal; checkpoint `nvidia/Nemotron-3-Diarization`, GGUF Q8_0. Revisioni e checksum fissati in `backend/nemotron_assets.py`, ricevuta locale in `models_cache/nemotron-3/installed.json`. Download riprendibili, controllo hash, budget aggiuntivo 1 GB inclusi intermedi. Installazione attuale circa 138 MB. Nessun NeMo/PyTorch aggiunto.

- Modello revisione `f667ed73aee57d40cc39428eb768b4fd87a0a29e`, SHA256 `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`.
- Archivio v0.2.0 SHA256 `5cb02ba7c04f0b5585ce5cde9c830be5f0b7dfb4c83083c500109c381b4f2da9`.
- Binario installato SHA256 `be11c8abb3eb17c891489e7058a61bf764035d471cdb78f6bf413fb181144b73`.

Doctor senza caricamento modello: Metal disponibile, Apple M5, memoria 16 GiB. Preset stateful `v3-offline`, processo nuovo per ogni file, stato mantenuto fra chunk interni. Nessun `--offline` full-attention. Percorsi modello locali espliciti, un worker, limite RSS/footprint 4 GiB. Turni sovrapposti conservati, exclusive assente, massimo 8 speaker automatici; conteggi manuali e acoustic refiner rifiutati.

Nel sorgente NVIDIA v0.2.0, `src/runtime/ggml/runtime.h` imposta `n_threads = 4`; `src/asr/diar/diarizer.cpp` e CLI standalone non espongono override. Variabili OMP/VECLIB non cambiano questo pool GGML. Autorizzazione esplicita a 4 thread registrata nel manifest e in `scripts/lab_resources.sh`, ereditata dal server tramite riavvio protetto. Tempi tra runtime con thread diversi descrivono costo sul Mac, non parità di risorse.

## Comandi

Preparazione e verifica non avviano inferenza:

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/setup_nemotron.sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/prepare_diarization_campaign.sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/restart_lab.sh
```

Comando usato per avvio esplicito tramite API server (ID già eseguito, non rilanciare):

```sh
/Users/lucamiotti/scripts/_luca/local-whisper/scripts/benchmark_diarization_campaign.sh --execute bad83cfaa4804349b7c48dca8354aafb
```

Il server deve ereditare eventuale eccezione autorizzata tramite `LOCAL_WHISPER_NEMOTRON_CPU_THREADS`. Valore 4 autorizzato attivato nella sola configurazione locale progetto. Script riavvio verifica inattività e non interrompe lavori esterni. Startup e caricamento pagina non avviano modelli.

## Protocollo e interpretazione

Dodici clip AMI esistenti, 666 secondi; 24 origini ASR Turbo/Qwen verificate tramite seal e hash. Smoke Nemotron fino a 180 s; confronto senza ASR fino a 1200 s; replay e audit entro residuo budget globale di 1800 s. Se scade fase diarizzazione, replay conserva clip completati entro deadline globale. Cancellazione termina processi e preserva completati. Origine ASR assente o non verificabile salta replay, non confronto DER.

DER turni separato da DER su intervalli parola gold, collar 0,25 e zero, overlap incluso. Parole gold sovrapposte stesso speaker unite senza riempire pause. Assegnazione segmento/parola usa funzione applicativa, senza cambiare sequenza o tempi nativi; scoring conserva confini ASR originali. Mapping separato per diarizzatore, congelato fra modalità. WDER comune usa stessa intersezione di token gold, copertura temporale distinta da fallback/ereditarietà. Laya escluso.

Partizioni ufficiali AMI: ES2002 scenario train, ES2003 scenario development; entrambi train nella partizione ASR. Nemotron dichiara uso AMI train/development in addestramento: questa valutazione non è indipendente. Canali correlati e due meeting limitano conclusioni. Nessun confronto diretto con numeri NVIDIA su reference differenti. Criteri promettenti esplorativi: DER almeno 1 punto migliore, WDER comune senza regressioni, almeno 100 parole valutabili; gold discordante/copertura debole impediscono giudizio. Nessuna promozione automatica.

## Verifiche e consulenza

Fixture coprono output nativi, silenzio/overlap/8 speaker, thread gate senza spawn, parametri non supportati, integrità e assenza asset, cache distinta, cleanup e footprint, timestamp parziali, mutazioni ASR rifiutate, gold con pause, mapping, replay abbinati, API/storico, timeout globale/fase, cancellazione ed export. UI verificata con fixture esplicita poi rimossa: filtri, grafici, dettaglio audio e riproduzione; Settings mostra Nemotron indisponibile con motivo. Fixture non costituisce confronto reale.

Consulenza Flash tramite agy dopo adattatore salvata in `docs/lab/advisors/nemotron3/adapter.json`; prompt generale senza codice/dati privati, strumenti vietati, plan/sandbox. Modello richiesto Gemini 3.8 Flash (High), effettivo non esposto. Suggerimenti e decisioni in `decisions.json`. Consulto preparatorio riportato nella pianificazione; prompt/risposta integrali non recuperabili, nessuna ricostruzione presentata come originale. Audit finale Flash riuscito in 33,82 s, incluso negli 87,27 s; risposta integrale `final.json`, decisioni aggiornate. Modello effettivo non esposto. Nessun codice/dato privato inviato.

Verifiche finali: 169 test Python e 8 frontend passati, build riuscita, `git diff --check` pulito. Dopo ultima estensione export, 24 test risorse/Nemotron ripassati. Asset e campagne precedenti preservati; record storico decision-model conserva hash iniziale. Nessun commit/push. Riepilogo macchina in `diarization-comparison-en.results.json`, stato UI iniziale in `nemotron-ready-blocked.png`, risultato reale finale in `nemotron-final.png`.

## Fonti

- [Modello ufficiale](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- [Runtime ufficiale v0.2.0](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/v0.2.0)
- [CLI ufficiale](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.2.0/docs/cli.md)
- [Thread runtime](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.2.0/src/runtime/ggml/runtime.h)
- [Adapter diarizzatore](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.2.0/src/asr/diar/diarizer.cpp)
- [Partizioni AMI](https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml)
