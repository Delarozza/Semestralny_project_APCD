# APCD — semestralny projekt

Skumame suvislost medzi lesnymi poziarmi a zaznamenanou aktivitou cicavcov na pacifickom severozapade. Z udajov za styri predchadzajuce tyzdne predikujeme pocet zaznamov o cicavcoch v kazdej bunke mriezky 14 × 18 na nasledujuci tyzden. Porovnavame referencnu metodu Persistence, ConvLSTM a GConvLSTM celkovo aj podla pocasia a poziarnych podmienok.

## Vysledky

Na spolocnej testovacej mnozine s 3 604 dvojicami bunka–tyzden dosiahla GConvLSTM najnizsie MAE a Persistence najnizsie RMSE.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Persistence | 0,9007 | **2,0224** |
| ConvLSTM | 0,8260 | 2,1059 |
| GConvLSTM | **0,8156** | 2,1153 |

[Zaverecna sprava a grafy](docs/final_report.md) · [Metriky podla pocasia a poziarnych podmienok](docs/results/metrics_by_group.csv)

## Spustenie na realnych datach

Prikazy spustajte z korena repozitara v prostredi s Python 3.10 alebo novsim.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-models.txt
```

Skript pripravy dat predvolene hlada CSV na tychto cestach:

```text
Wildfire_Dataset.csv/Wildfire_Dataset.csv
wildlife_all_mammals_observations.csv/wildlife_all_mammals_observations.csv
```

Ak mate CSV subory priamo v koreni alebo v inom adresari, zadajte cesty cez `--fire` a `--wildlife`.

```bash
python3 scripts/prepare_data.py
python3 scripts/build_graph.py
OMP_NUM_THREADS=2 python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml
python3 scripts/train_gconvlstm.py --config configs/gconvlstm.yaml
python3 scripts/evaluate_models.py
```

Podklady vzniknu v `artifacts/data/`, graf v `artifacts/graph/`, predikcie v `artifacts/predictions/` a vyhodnotenie v `artifacts/evaluation/`. Vyber konfiguracie aj epochy prebieha podla MAE na validacnej mnozine. Finalne porovnanie pouziva rovnake testovacie riadky a masky pre vsetky tri metody.

## Rychla kontrola na CPU

Referencnu predikciu a format exportu mozno overit bez zdrojovych CSV a bez GPU.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/smoke_cpu.py --config configs/smoke.yaml
python3 -m unittest discover -s tests -v
```

Testy modelov vyzaduju PyTorch. Testy pripravenych dat sa spustia po vygenerovani `artifacts/data/`.

## Struktura repozitara

| Adresar | Obsah |
| --- | --- |
| `configs/` | Konfiguracie trenovania, vyberu modelov a rychlych kontrol |
| `scripts/` | Priprava dat, tvorba grafu, trenovanie a vyhodnotenie |
| `src/apcd/` | Nacitavanie dat, modely, export predikcii a vypocet metrik |
| `tests/` | Kontroly dat, modelov, grafu a exportu |
| `docs/results/` | Metriky, grafy a vybrane konfiguracie z realneho experimentu |
| `artifacts/` | Lokalne generovane data, vahy, predikcie a vyhodnotenie |

Surove CSV a generovane vystupy v `artifacts/` su vylucene z Gitu.

[Audit dat](docs/data_audit.md) · [Spolocny format dat a predikcii](docs/data_contract.md) · [ConvLSTM](docs/convlstm.md) · [Graf a GConvLSTM](docs/gconvlstm.md)
