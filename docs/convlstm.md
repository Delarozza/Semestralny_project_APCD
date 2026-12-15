# ConvLSTM a referencna predikcia (APCD-05)

## Model

`apcd.convlstm.ConvLSTM`: dve vrstvy ConvLSTM (predvolene 32 kanalov, jadro 3×3, padding zachova mriezku 14 × 18) cez 4 vstupne tyzdne a konvolucia 1×1 na posledny skryty stav.

| | Tvar |
| --- | --- |
| Vstup | `[B, 4, C, 14, 18]` (`Dataset.conv_window`, C = 16) |
| Vystup | `[B, 14, 18]`, standardizovany pocet zaznamov |
| Predikcia | `denormalize`: `vystup * scales[0] + means[0]`, zaporne hodnoty sa orezu na 0 |

Priemer a smerodajna odchylka su z trenovacich tyzdnov (`dataset.npz`), rovnako ako vstupny kanal `observations`.

## Strata s maskou

`apcd.training.masked_loss` je priemer chyby (MSE, alebo Huber podla `train.loss`) iba cez bunky s `target_mask = True`, v standardizovanych jednotkach. Bunky mimo masky nemaju vplyv na hodnotu ani gradient (aj ked tam je `NaN`). Metriky MAE a RMSE sa pocitaju v povodnych jednotkach iba pod maskou.

## Kontroly pred trenovanim

`apcd.training.sanity_check` (spusta ho kazdy beh, samostatne `--sanity-only`) overi: tvar vstupu a vystupu, konecnost vystupu, nezavislost straty od buniek mimo masky, konecny gradient a to, ze jeden krok Adam zmeni vahy. Pracuje na kopii modelu.

## Referencna predikcia

`persistence_last_week`: `target[target_index - 1]` (`Dataset.reference_prediction`), bez trenovania. Exportuje sa rovnakym kodom ako ConvLSTM, takze `check_same_rows` overi rovnake `sample_id`, `target_time`, `cell_id`, `horizon`, `y_true` a `mask`.

## Vystupy

| Cesta (realny beh) | Obsah | V Gite |
| --- | --- | --- |
| `artifacts/predictions/convlstm_<split>.csv` | export ConvLSTM | nie |
| `artifacts/predictions/persistence_last_week_<split>.csv` | export referencie | nie |
| `artifacts/convlstm/convlstm_best.pt` | vahy najlepsej epochy | nie |
| `artifacts/convlstm/metrics.json` | MAE, RMSE, pocet buniek pod maskou | nie |
| `artifacts/convlstm/run.json` | prikaz, seed, historia trenovania, verzie | nie |
| `artifacts/convlstm/config.yaml` | kopia pouzitej konfiguracie | nie |

Konfiguracia, ktora tieto vystupy vytvara, je v `configs/convlstm.yaml` a je v Gite. Vahy sa do Gitu neukladaju; ziskaju sa trenovanim (prikaz nizsie) alebo sa nacitaju z ulozeneho suboru.

## Prikazy

```bash
# 1. zavislosti (torch pre CPU: pozri komentar v requirements-models.txt)
python3 -m pip install -r requirements-models.txt

# 2. rychla kontrola na syntetike, bez realnych dat
python3 scripts/train_convlstm.py --config configs/convlstm_smoke.yaml

# 3. realny experiment
python3 scripts/prepare_data.py
python3 scripts/train_convlstm.py --config configs/convlstm.yaml

# export z ulozenych vah bez trenovania
python3 scripts/train_convlstm.py --config configs/convlstm.yaml --weights artifacts/convlstm/convlstm_best.pt

# zabalenie experimentu (konfiguracia, metriky, predikcie, navod); vahy iba s --with-weights
python3 scripts/package_experiment.py --config configs/convlstm.yaml

# testy
python3 -m unittest discover -s tests -v
```

Pri rovnakom seede, datach a CPU vzniknu rovnake predikcie (overuje `tests/test_convlstm.py`).

## Obmedzenia

- Syntetika overuje iba format a spustenie; jej metriky nie su vysledkom experimentu.
- Hyperparametre v `configs/convlstm.yaml` su vychodzie a nie su vyladene na realnych datach.
- Porovnanie podla pocasia a poziarnych podmienok je ulohou APCD-09, nie tejto.

## Vyber a finalne trenovanie (APCD-06)

`scripts/select_convlstm.py` vezme zaklad konfiguracie a zoznam `candidates` (prepisuju hodnoty zakladu) z `configs/convlstm_search.yaml`. Pre kazdeho kandidata: kontrola, trenovanie s vyberom epochy podla validacneho MAE, validacne MAE a RMSE. Vitaz ma najnizsie validacne MAE, pri zhode mensi pocet parametrov. Testovacia mnozina sa pouzije az na export a metriky vitaza.

| Subor v `artifacts/convlstm_final/` | Obsah |
| --- | --- |
| `selection.json` | vsetci kandidati, pravidlo vyberu, vitaz, seed, uplne parametre, testovacie metriky, cas (`train_seconds` kandidatov, `total_seconds`), hardver a verzie |
| `config_selected.yaml` | uplna konfiguracia vitaza; vstup pre `train_convlstm.py` |
| `convlstm_best.pt` | vahy vitaza (nie v Gite) |
| `metrics.json` | MAE a RMSE ConvLSTM a referencie na validacii a teste |

Testovacie predikcie: `artifacts/predictions/convlstm_test.csv` v rovnakom formate a nad rovnakymi riadkami ako `persistence_last_week_test.csv`.
