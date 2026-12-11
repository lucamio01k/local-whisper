# Audit replay: Qwen, Turbo e large-v3 con Nemotron e Community-1

Campagna `7677533069b74a179be0a12828b43a25` completata in 121.97 s: **144/144 confronti, 24/24 controlli umani, zero esclusioni**. Nessun modello caricato, nessuna nuova trascrizione, diarizzazione o download. Un worker scoring alla volta, 2 thread, watchdog RSS/footprint 4 GiB.

Lab: http://localhost:5173/lab?campaign=7677533069b74a179be0a12828b43a25

## Indicazioni applicative

**Qwen: per parola. Turbo e large-v3: per segmento.** Direzione concorde fra entrambi diarizzatori sui sei clip di valutazione; indicazioni sperimentali, nessun cambio automatico delle preferenze. Note aggiornate in selettore e Impostazioni.

## Dodici combinazioni, valutazione ES2003a

WDER ordinario condizionato alle parole correttamente trascritte/allineate. Le ultime colonne usano identiche 568 parole gold comuni a tutti tre ASR e a tutte modalità/diarizzatori: copertura 568/834 = 68,11%. Sottoinsieme comune con tempi validi: 427/834 = 51,20%. Non rappresenta intera accuratezza end-to-end; mostrare WER e DER nativo accanto.

| ASR | Diarizzatore | Assegnazione | WER | Errori speaker / parole ASR valutabili | WDER ordinario | Errori / 568 comuni | WDER comune |
|---|---|---|---:|---:|---:|---:|---:|
| turbo | community-1 | segments | 28,30% | 12/613 | 1,96% | 10/568 | 1,76% |
| turbo | community-1 | words | 28,30% | 48/613 | 7,83% | 40/568 | 7,04% |
| turbo | nemotron-3 | segments | 28,30% | 2/613 | 0,33% | 1/568 | 0,18% |
| turbo | nemotron-3 | words | 28,30% | 70/613 | 11,42% | 60/568 | 10,56% |
| v3 | community-1 | segments | 25,78% | 11/638 | 1,72% | 10/568 | 1,76% |
| v3 | community-1 | words | 25,78% | 59/638 | 9,25% | 49/568 | 8,63% |
| v3 | nemotron-3 | segments | 25,78% | 2/638 | 0,31% | 1/568 | 0,18% |
| v3 | nemotron-3 | words | 25,78% | 72/638 | 11,29% | 62/568 | 10,92% |
| qwen | community-1 | segments | 23,74% | 76/648 | 11,73% | 60/568 | 10,56% |
| qwen | community-1 | words | 23,74% | 17/648 | 2,62% | 11/568 | 1,94% |
| qwen | nemotron-3 | segments | 23,74% | 61/648 | 9,41% | 52/568 | 9,15% |
| qwen | nemotron-3 | words | 23,74% | 31/648 | 4,78% | 24/568 | 4,23% |

WER invariato fra tutte quattro attribuzioni di ogni ASR. Non sostituite parole o tempi. Qwen/Turbo riproducono risultati del followup precedente; large-v3 aggiunto da snapshot Balanced già salvati. Assegnazione parola riguarda configurazioni native provate: non equivale a testare un nuovo forced aligner o profilo Quality.

## Controllo diagnostico con tempi umani

Ogni parola gold con intervallo valido attraversa funzione applicativa come sonda indipendente; nessuno speaker gold in input. Speaker corretto conservato separatamente nello scoring. Mapping ottimale per clip/diarizzatore da turni, congelato fra tutte modalità e sonde. Non configurazione di produzione, non limite teorico garantito. Non sottrarre punteggi dalle metriche ASR.

| Diarizzatore | Errori / parole | WDER diagnostico | Copertura | Senza assegnazione | Overlap | Senza overlap | Confine cambio | Intervento ≤1 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| community-1 | 53/834 | 6,35% | 100,00% | 1 | 45/82 | 8/752 | 30/50 | 11/12 |
| nemotron-3 | 50/834 | 6,00% | 100,00% | 34 | 49/82 | 1/752 | 35/50 | 8/12 |

**Nemotron: 49 dei 50 errori diagnostici ricadono su parole in overlap; soltanto 1/752 fuori overlap.** 34 parole senza assegnazione contro 1 Community-1. Evidenza di criticità dell’insieme turni+collegamento in sovrapposizione, non prova causale che tutti errori dipendano dal solo modello. Il collegamento restituisce un singolo speaker per parola; turni possono sovrapporsi.

Overlap = intersezione positiva con parola gold di speaker diverso; confine = inizio di parola di altro speaker dentro intervallo della sonda. Interventi brevi da turni gold ≤1 s. Categorie confine/breve/overlap possono sovrapporsi: non sommarne conteggi. Intervalli AMI possono includere pause; nessuna riparazione inventata.

## DER nativo storico, indipendente dal replay

| Diarizzatore | DER turni 250 ms / zero | DER parole 250 ms / zero | Confusione / perso / falso allarme, secondi (turni 250 ms) |
|---|---:|---:|---:|
| community-1 | 15,95% / 19,79% | 13,80% / 16,59% | 5.40 / 32.15 / 3.58 |
| nemotron-3 | 18,46% / 21,77% | 16,51% / 19,43% | 0.01 / 46.86 / 0.75 |

Valori DER riutilizzati, non nuove misure di inferenza. Overlap incluso. Nemotron non soddisfa precedente criterio di guadagno DER ≥1 punto: default Community-1 invariato. DER dei segmenti attribuiti resta distinto, incluso nelle metriche per caso/export.

## Casi ascoltabili migliori e peggiori

Delta = errori parola meno errori segmento sulle stesse parole. Fino a cinque per gruppo, ordinati deterministicamente per delta, ID clip, diarizzatore; nessun miglioramento reale → lista migliori vuota.

### turbo

Migliori:
- Nessun caso con delta del segno richiesto.
Peggiori:
- ES2003a Mix-Headset 1, nemotron-3: +18/132; caso `27c8d3bac1bb85c4a91a1d90dfc1599e-nemotron-3-turbo-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 1, nemotron-3: +17/132; caso `368f9015f1e9fc312257a6547dcec057-nemotron-3-turbo-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 4, nemotron-3: +16/84; caso `5f9e57f767819da7efed3360a8985859-nemotron-3-turbo-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 1, community-1: +13/132; caso `368f9015f1e9fc312257a6547dcec057-community-1-turbo-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Mix-Headset 1, community-1: +10/132; caso `27c8d3bac1bb85c4a91a1d90dfc1599e-community-1-turbo-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.

### v3

Migliori:
- Nessun caso con delta del segno richiesto.
Peggiori:
- ES2003a Array1-01 4, nemotron-3: +18/79; caso `5f9e57f767819da7efed3360a8985859-nemotron-3-v3-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 1, nemotron-3: +15/129; caso `368f9015f1e9fc312257a6547dcec057-nemotron-3-v3-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 1, community-1: +14/129; caso `368f9015f1e9fc312257a6547dcec057-community-1-v3-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 7, nemotron-3: +10/93; caso `19da34656c0f88561b013da5a42ed4b4-nemotron-3-v3-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 7, community-1: +9/93; caso `19da34656c0f88561b013da5a42ed4b4-community-1-v3-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.

### qwen

Migliori:
- ES2003a Mix-Headset 4, community-1: -36/95; caso `d704e862f414938baf9481d3840839a5-community-1-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 4, community-1: -22/83; caso `5f9e57f767819da7efed3360a8985859-community-1-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Mix-Headset 4, nemotron-3: -21/95; caso `d704e862f414938baf9481d3840839a5-nemotron-3-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 4, nemotron-3: -8/83; caso `5f9e57f767819da7efed3360a8985859-nemotron-3-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Mix-Headset 7, community-1: -6/111; caso `62eb00d3aee0408ddd3d2c90e5492e45-community-1-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
Peggiori:
- ES2003a Array1-01 7, community-1: +5/98; caso `19da34656c0f88561b013da5a42ed4b4-community-1-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.
- ES2003a Array1-01 7, nemotron-3: +5/98; caso `19da34656c0f88561b013da5a42ed4b4-nemotron-3-qwen-words`. Ascolto dal Lab; dettaglio audio/ref/turni/parole/fallback via API casi.

## Verifiche, costi e riproducibilità

24 worker di scoring: picchi RSS 0.160 GiB, footprint 0.129 GiB. Costo originale ASR/diarizzazione conservato nei dettagli con provenance; non sommato come nuova inferenza o nuova prova del limite 4 GiB. Watchdog campionato, intervallo obiettivo 250 ms, possibili picchi intermedi non osservati; memoria condivisa contata conservativamente.

Timer massimo fra monotono e orologio: 121.975 s; timer monotono 121.921 s. Budget globale 900 s, massimo 300 s per fase. Monitor e cancellazione del supervisore riusati; righe completate recuperate anche se worker interrotto.

193 test Python, 9 test frontend, build Vite e git diff --check passati. Fixture: input gold ripulito, invarianti testo/tempi, riuso v3, mapping e permutazioni, timestamp nulli/overlap, hash alterati senza rigenerazione, denominatori assenti/comuni, risultati parziali, doppia deadline, cancellazione e recupero dei completati; dispatch scoring funziona con moduli main/engine/runner bloccati.

Verificata integrità di 4 record sorgente, 36 origini ASR e 24 output diarizzazione. JSON export include 168 dettagli; CSV 168 righe. Correzione di consegna rende DER storico abbinato anche per campagne parziali; non cambia alcun punteggio della campagna completa e non rilancia scoring/inferenza. Reporting version paired-native-v1, identità originale del worker conservata nel manifest.

Preparazione: `bash scripts/prepare_replay_audit.sh`. Avvio esplicito tramite API: `bash scripts/benchmark_replay_audit.sh --execute NUOVO_ID`. Riavvio protetto: `bash scripts/restart_lab.sh`. Non rilanciare ID completato; preparazione e caricamento pagina non avviano lavoro.

Export locali: `lab-data/campaigns/7677533069b74a179be0a12828b43a25/export.json` e `export.csv`. Manifest, readiness e riepilogo in `docs/lab/diarization-replay-audit-en.*`.

## Gemini e limiti interpretativi

Flash tramite agy, plan/sandbox, sole domande metodologiche generali: preparatorio 43,09 s fuori budget; audit finale 38,48 s incluso. Modello richiesto Gemini 3.8 Flash (High), effettivo non esposto. Prompt/risposte e decisioni accettate/scartate archiviati in docs/lab/advisors/replay-audit/.

Accettati: copertura e selezione condizionale, separazione sonde/costi/fallback e assenza di inferenze causali ingiustificate. Scartati cambi metriche/soglie dopo valutazione e assunzioni del consulente incompatibili col protocollo: gold speaker assente solo dall’input, presente nello scoring; ASR già congelato e non ritagliato dai diarizzatori.

Un meeting di valutazione già esaminato, canali correlati e AMI nelle partizioni di addestramento dichiarate. Nessuna significatività o generalizzazione di produzione. Nuovi meeting, italiano, audio lungo con ASR e altri aligner restano prove successive. Laya escluso.
