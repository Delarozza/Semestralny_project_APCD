# APCD — semestralny projekt

Skumame suvislost lesnych poziarov s priestorovym rozlozenim a zaznamenanou aktivitou cicavcov na pacifickom severozapade. Porovnavame ConvLSTM a GConvLSTM pri roznych poveternostnych a poziarnych podmienkach.

## Rozdelenie prace

| Rola | Ulohy na GitHube | Vystup |
| --- | --- | --- |
| A · Data a analyza | [APCD-01](https://github.com/Delarozza/Semestralny_project_APCD/issues/1), [APCD-02](https://github.com/Delarozza/Semestralny_project_APCD/issues/3), [APCD-03](https://github.com/Delarozza/Semestralny_project_APCD/issues/4) | Audit CSV, navrh cielovej premennej, spolocna mriezka, casove rozdelenie dat, mapa pokrytia a casove grafy |
| B · ConvLSTM a trenovanie | [APCD-04](https://github.com/Delarozza/Semestralny_project_APCD/issues/2), [APCD-05](https://github.com/Delarozza/Semestralny_project_APCD/issues/5), [APCD-06](https://github.com/Delarozza/Semestralny_project_APCD/issues/6) | Spolocny format dat a predikcii, referencna predikcia, ConvLSTM, konfiguracie a navod na spustenie |
| C · GConvLSTM a vyhodnotenie | [APCD-07](https://github.com/Delarozza/Semestralny_project_APCD/issues/7), [APCD-08](https://github.com/Delarozza/Semestralny_project_APCD/issues/8), [APCD-09](https://github.com/Delarozza/Semestralny_project_APCD/issues/9) | Graf buniek, GConvLSTM, porovnanie modelov a zostavenie zaverecnej spravy |

Tim si priradi konkretne roly. Kazdy napise cast spravy za svoju oblast. Zmeny prepajame s ulohami na GitHube a pred zlucenim ich overi dalsi clen timu.

## Harmonogram

| Termin | Vystup |
| --- | --- |
| 6.–8. decembra | Rozdelit roly. A overi priestorovy a casovy prekryv dat. B a C dohodnu format a overia spustenie na syntetickych datach. Po audite tim potvrdi ciel, mriezku, casovy krok a horizont predikcie. |
| 9.–10. decembra | Pripravit spolocnu vzorku a rozdelenie. Spustit referencnu predikciu, ConvLSTM aj GConvLSTM na malej vzorke realnych dat. |
| 11.–13. decembra | Dokoncit analyzu a trenovanie. Porovnat modely na rovnakych testovacich prikladoch a pripravit grafy. |
| 14.–15. decembra | Spojit casti spravy, overit spustenie z cistej kopie repozitara a pripravit odovzdanie. |
| 16. decembra | Rezerva na nahratie a kontrolu odovzdania. |

## Struktura repozitara

```
configs/        konfiguracie behov (YAML)
docs/           audit dat, format dat a predikcii
scripts/        prepare_data.py (realne data), smoke_cpu.py (kontrola spustenia),
                train_convlstm.py (ConvLSTM + referencia), package_experiment.py (ZIP experimentu)
src/apcd/       data.py (okna), export.py (spolocny export a kontrola), synthetic.py,
                convlstm.py (model), training.py (maskovana strata, kontroly, trenovanie)
tests/          testy formatu a pripravenych dat
artifacts/      generovane vystupy (nie su v Gite)
```

Surove CSV, `artifacts/`, vahy modelov (`*.pt`, `*.pth`, `*.ckpt`) a subory `*.npz` sa do Gitu neukladaju. Vstupne CSV sa umiestnia do korena repozitara (pozri nizsie).

## Instalacia

Python 3.10 alebo novsi.

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt          # data, export, testy
python3 -m pip install -r requirements-models.txt   # navyse modely (torch)
```

## Priprava dat

```bash
python3 scripts/prepare_data.py
```

Skript spracuje lokalne CSV `Wildfire_Dataset.csv` a `wildlife_all_mammals_observations.csv`. V adresari `artifacts/data/` vytvori spolocny subor pre oba modely, casove rozdelenie, tabulky a grafy. [Audit a vysledky analyzy](docs/data_audit.md) · [Format dat pre modely](docs/data_contract.md)

## Overenie spustenia na CPU (syntetika)

Bez realnych dat a bez GPU:

```bash
python3 scripts/smoke_cpu.py --config configs/smoke.yaml
python3 -m unittest discover -s tests -v
```

Skript vytvori maly synteticky dataset v rovnakom formate ako `prepare_data.py`, spusti referencnu predikciu (posledny tyzden), zapise `artifacts/smoke/predictions/*.csv` a skontroluje export. Vysledky syntetiky nie su vysledkami experimentu. Pre realne data nastavte v konfiguracii `data.synthetic: false`.

## ConvLSTM a referencna predikcia (APCD-05)

```bash
python3 -m pip install -r requirements-models.txt
python3 scripts/train_convlstm.py --config configs/convlstm_smoke.yaml   # syntetika, CPU, par sekund
python3 scripts/prepare_data.py                                          # realne data
python3 scripts/train_convlstm.py --config configs/convlstm.yaml         # realny experiment
python3 scripts/package_experiment.py --config configs/convlstm.yaml     # artifacts/convlstm/experiment.zip
```

Skript najprv overi rozmery (`[B,4,C,14,18]` -> `[B,14,18]`), maskovanu stratu a jeden krok trenovania, potom trenuje, vyberie epochu podla validacneho MAE a zapise `convlstm_<split>.csv` aj `persistence_last_week_<split>.csv` pre rovnake `sample_id`, bunky a horizont. Podrobnosti: [docs/convlstm.md](docs/convlstm.md).

## Finalne trenovanie a vyber modelu (APCD-06)

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # alebo: pip install torch
python3 -m pip install -r requirements.txt
python3 scripts/prepare_data.py                                                  # raz, vytvori artifacts/data/
python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml
```

Skript natrenuje kandidatov z `configs/convlstm_search.yaml` a vyberie ten s najnizsim validacnym MAE (test sa na vyber nepouziva). Zapise testovacie predikcie `artifacts/predictions/convlstm_test.csv` (a `persistence_last_week_test.csv`), vybranu konfiguraciu `artifacts/convlstm_final/config_selected.yaml`, vahy, metriky a `selection.json` s parametrami, seedom, casom trenovania a udajmi o hardveri. Overenie bez realnych dat: `python3 scripts/select_convlstm.py --config configs/convlstm_search_smoke.yaml`.

Zopakovanie vybraneho modelu: `python3 scripts/train_convlstm.py --config artifacts/convlstm_final/config_selected.yaml` (predikcie sa zapisu do `artifacts/convlstm_final/repro/`).

**Seed a hardver.** Pociatocny seed generatora nahodnych cisel je `seed: 0` v konfiguracii. Pri rovnakych datach, verzii torch a CPU vzniknu rovnake predikcie. Iny pocet vlakien, ina verzia torch alebo GPU mozu zmenit posledne desatinne miesta. Trenovanie je lahke: okolo 110 trenovacich okien `[4, 16, 14, 18]`, bez GPU. Na 2 jadrach CPU trva jedna epocha modelu 32+32 okolo pol sekundy (merane na syntetike rovnakej velkosti), cely vyber styroch kandidatov teda rata v minutach. Nastavenie `device: cuda` je mozne, ale nie je potrebne. Spracovanie CSV v `prepare_data.py` je pomalsie a potrebuje dost RAM pre velke CSV, preto sa cita po castiach.

## Export predikcii

Kazdy model zapise tabulku `sample_id, target_time, cell_id, horizon, y_true, y_pred, mask` cez `apcd.export.build_predictions` a pred odovzdanim ju skontroluje cez `validate_predictions`. Podrobnosti su v [data_contract.md](docs/data_contract.md#export-predikcii).

## Porovnanie modelov

Pre oba modely pouzijeme rovnake priznaky, cielovu premennu, horizont, testovacie priklady a masku. ConvLSTM pracuje s mriezkou a GConvLSTM s grafom z tych istych buniek. Modely vyberame na validacnej mnozine. Vysledky modelov porovname aj s jednoduchou predikciou z posledneho tyzdna. Pre ciselny ciel uvedieme MAE a RMSE celkovo aj podla pocasia a dostupnych poziarnych podmienok. Pri kazdej skupine uvedieme pocet prikladov.

Na odovzdanie pripravime kod, konfiguracie, prikazy na zopakovanie experimentov, tabulky metrik, grafy a spravu so zisteniami a obmedzeniami.

## GConvLSTM, graf a porovnanie (APCD-07 až APCD-09)

Po priprave spolocnych dat:

```bash
python3 scripts/build_graph.py
python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml
python3 scripts/train_gconvlstm.py --config configs/gconvlstm.yaml
python3 scripts/evaluate_models.py
python3 -m unittest discover -s tests -v
```

GConvLSTM pracuje s tymi istymi 252 bunkami (4-susedstvo, 472 neorientovanych hran).
Model je implementovany priamo v PyTorch; PyTorch Geometric nie je potrebny.
Vyber modelu prebieha na validacii. Skript vyhodnotenia kontroluje zhodu testovacich
riadkov a vypocita MAE a RMSE celkovo, podla poziaru, pocasia aj ich krizovych skupin
s poctom platnych buniek. Vystupy a automaticka sprava sa vytvaraju v
`artifacts/evaluation/`.

- [Graf, GConvLSTM, prikazy a smoke test](docs/gconvlstm.md)
- [Zaverecna sprava a realne vysledky](docs/final_report.md)
