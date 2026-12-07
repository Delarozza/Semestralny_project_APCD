# Spolocny format dat pre ConvLSTM a GConvLSTM

Pripravu spustite z korena repozitara:

```bash
python3 -m pip install -r requirements-data.txt
python3 scripts/prepare_data.py
```

Skript cita CSV po castiach. Predvolene cesty su `Wildfire_Dataset.csv/Wildfire_Dataset.csv` a `wildlife_all_mammals_observations.csv/wildlife_all_mammals_observations.csv`. Vstupne a vystupne cesty mozno zmenit cez `--fire`, `--wildlife` a `--output`. Predvoleny vystup je `artifacts/data/`.

## Jednotka pozorovania

Bunka ma rozmer 0,5° × 0,5° v oblasti 42–49° s. s. a 125–116° z. d. Mriezka ma 14 riadkov od juhu na sever a 18 stlpcov od zapadu na vychod. Dolne hranice su zahrnute, horne su otvorene. Tyzden trva od pondelka do nedele. Plocha buniek v km² sa meni so zemepisnou sirkou. Ciel preto uvadzame ako pocet zaznamov na bunku a tyzden.

Cielom je pocet zaznamov o cicavcoch v nasledujucom tyzdni. Nula znamena, ze v dodanom CSV pre danu bunku a tyzden chyba vyhovujuci zaznam. Maska zahrna bunky a tyzdne pokryte poziarnym zdrojom. Samotne poziarne pokrytie nepotvrdzuje, ze v danom case prebiehalo pozorovanie zvierat.

## Vstup a vystup

| Subor alebo kluc | Format |
| --- | --- |
| `dataset.npz / inputs` | `[W, C, H, W_grid]`, spolocne casove indexy pre vsetky polia, nazvy kanalov v `feature_names`. |
| `target`, `target_mask` | `[W, H, W_grid]`, pocet zaznamov v povodnych jednotkach a booleovska maska pre vypocet metrik. |
| `fire`, `weather` | `[W, H, W_grid]` a `[W, 6, H, W_grid]`. Hodnoty z cieloveho tyzdna sluzia na spatne zoskupenie vysledkov. Chybajuce hodnoty su `NaN`. |
| `cell_ids`, `grid.csv` | Identifikator `cell_id = row * 18 + col`, riadok, stlpec a suradnice stredu. Graf pouziva rovnake poradie uzlov. |
| `splits.csv` | Jeden riadok na predikovany tyzden. Obsahuje `sample_id`, `split`, `input_start_index`, `target_index`, datumy a horizont. |
| `weekly_cells.csv` | Tabulka buniek a tyzdnov s agregatmi pred normalizaciou vratane chybajucich poziarnych udajov. |

Pre jeden riadok manifestu dostane ConvLSTM `inputs[input_start_index:target_index]` s rozmerom `[4, C, 14, 18]`. Pre GConvLSTM usporiadajte osi ako `[4, 14, 18, C]` a zlucenim priestorovych osi vytvorte `[4, 252, C]`. Ciel a maska pouzivaju index `target_index`. Referencna predikcia je `target[target_index - 1]`. Spolocny export obsahuje `sample_id, target_time, cell_id, horizon, y_true, y_pred, mask`. Horizont je v tyzdnoch.

Historicke priznaky zahrnaju pocet zaznamov, priznak a dostupnost poziaru, pocet jedinecnych kombinacii suradnic a datumu, meteorologicke priemery a ich masky dostupnosti. Priznak `fire = 1` znamena aspon jedno `Yes`. Hodnota 0 pri dostupnych datach znamena iba `No`. Pri chybajucich poziarnych datach je vstupny priznak vyplneny nulou a dostupnost oznacena samostatne. Spojite priznaky standardizujeme podla vstupnych tyzdnov trenovacej mnoziny. Chybajuce meteorologicke vstupy po standardizacii vyplname nulou. Parametre prvych desiatich kanalov su v `means` a `scales`. Booleovske kanaly sa nestandardizuju.

| Mnozina | Rozsah pondelkov vratane vstupnych tyzdnov |
| --- | --- |
| Trenovacia | 06.05.2019–28.06.2021 |
| Validacna | 05.07.2021–27.12.2021 |
| Testovacia | 03.01.2022–19.12.2022 |

Prve styri tyzdne kazdeho bloku tvoria historiu. Vstupne ani cielove tyzdne sa medzi blokmi neprekryvaju. Priznaky z cieloveho tyzdna sa pouzivaju iba na spatne zoskupenie metrik. Cielova hodnota ostava v povodnych jednotkach.

## Kontrola pripravenych dat

Po vytvoreni predvolenych vystupov spustite:

```bash
python3 -m unittest discover -s tests -v
```

Testy overia identifikatory a suradnice buniek, hranice a neprekryvanie casovych blokov, masky chybajucich hodnot a parametre standardizacie vypocitane iba zo vstupnych tyzdnov trenovacej mnoziny.
