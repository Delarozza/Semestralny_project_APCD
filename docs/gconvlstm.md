# Rola C · GConvLSTM a vyhodnotenie (APCD-07 až APCD-09)

## APCD-07: Priestorový graf

Graf reprezentuje rovnaké bunky 0,5° × 0,5° ako raster: 14 × 18, teda 252 uzlov.
Identifikátory uzlov sú `row * 18 + col`, rovnako ako v dátovom kontrakte.
Predvolené 4-susedstvo spája bunky zdieľajúce stranu (472 neorientovaných hrán);
hrany majú váhu 1 a nie sú odvodené od cieľov, požiarov ani testovacej množiny.
Graf neprepája koniec jedného riadku so začiatkom ďalšieho. Konfigurácia podporuje aj 8-susedstvo.

Pri grafovej konvolúcii pridáme self-loops a normalizujeme symetricky:
`S = D^(-1/2) (A + I) D^(-1/2)`, kde D je stupeň po pridaní self-loops.
Samotný export hrán obsahuje každú neorientovanú hranu len raz (bez self-loops).

```bash
python3 scripts/build_graph.py
```

Výstupy v `artifacts/graph/`: `nodes.csv`, `edges.csv`, `graph.npz`.

## APCD-08: GConvLSTM

Vstup z dátového kontraktu `[B, 4, C, 14, 18]` sa permutuje do
`[B, 4, 252, C]`, C = 16. GraphConvLSTM používa pri každom kroku grafovú
konvolúciu pre všetky štyri LSTM brány. Na rozdiel od ConvLSTM neurčuje
susedstvo konvolučné jadro na rastri, ale matica S.

Pre Z = [X_t, H_(t-1)] model skladá `[Z, SZ, ..., S^(K-1) Z]`.
Lineárna projekcia rozdelí výsledok na vstupnú, zabúdaciu, kandidátnu
a výstupnú bránu; sigmoid/tanh a aktualizácia pamäte ostávajú rovnaké ako v LSTM.
K = 2 zahŕňa vlastný uzol a priame grafové susedstvo. Dve vrstvy s výstupným
lineárnym readoutom dávajú jeden štandardizovaný počet pre každý uzol.
Model nevyužíva externú knižnicu PyG; grafové operácie sú priamo v PyTorch.

Výstup sa preformuje na `[B, 14, 18]`, denormalizuje parametrami tréningovej
množiny a orezáva na nezáporné hodnoty. Spoločná maskovaná strata a validačné
MAE sú z `apcd.training`; formát predikcií sa nemení.

### Tréning

```bash
python3 -m pip install -r requirements-models.txt
python3 scripts/prepare_data.py
python3 scripts/train_gconvlstm.py --config configs/gconvlstm.yaml
```

Štyria kandidáti: dve vrstvy 16+16 alebo 32+32, MSE/Huber, dropout 0,2.
Rovnaký seed 0, maximálne 40 epoch, Adam, learning rate 0,001, batch 16,
early stopping po 8 epochách. Výber iba podľa najnižšieho validačného MAE;
pri zhode má prednosť menšia konfigurácia. Test sa nepoužíva na výber.

Výstupy:
- `artifacts/gconvlstm_final/gconvlstm_best.pt`: najlepšie váhy;
- `config_selected.yaml`, `selection.json`, `metrics.json`: konfigurácia, história,
  metriky, seed, čas, zariadenie a verzie;
- `graph/`: graf víťaznej konfigurácie;
- `artifacts/predictions/gconvlstm_validation.csv` a `gconvlstm_test.csv`.

Reprodukcia: `python3 scripts/train_gconvlstm.py --config artifacts/gconvlstm_final/config_selected.yaml`.
Prípadne pridajte `--weights artifacts/gconvlstm_final/gconvlstm_best.pt`. Predikcie reprodukcie
sú uložené samostatne, nie sú prepísané finálne výsledky.

## APCD-09: Spoločné vyhodnotenie

```bash
# po príprave dát
python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml
python3 scripts/train_gconvlstm.py --config configs/gconvlstm.yaml
python3 scripts/evaluate_models.py
```

Vyhodnotenie striktne kontroluje kľúče, horizont, cieľ, masku, počet a usporiadanie
riadkov pre Persistence, ConvLSTM a GConvLSTM. MAE a RMSE počítame v pôvodných
jednotkách len pre spoločnú masku. Skupiny:
- požiar: Yes, No, missing (nula v skupine je prázdna skupina);
- 6 meteorologických premenných: low/medium/high (tercily z tréningových vstupných
  týždňov), missing; a ich kombinácie s príznakom požiaru.

Údaje z cieľového týždňa slúžia výlučne na spätné vyhodnotenie. Pre každú skupinu
uvádzame n; pri n = 0 nie sú MAE ani RMSE definované.
Výstupy (v `artifacts/evaluation/`): `metrics_overall.csv`,
`metrics_by_group.csv`, `weather_thresholds.json`, `evaluation.json`,
grafy celkových/skupinových metrík, priestorovej a časovej chyby a `report.md`.

### Smoke test bez reálnych dát

```bash
python3 scripts/select_convlstm.py --config configs/convlstm_search_smoke.yaml
python3 scripts/train_gconvlstm.py --config configs/gconvlstm_smoke.yaml
python3 scripts/evaluate_models.py --synthetic \
  --data-dir artifacts/gconvlstm_smoke/synthetic_data \
  --predictions-dir artifacts/convlstm_search_smoke/predictions \
  --gconvlstm-dir artifacts/gconvlstm_smoke/predictions \
  --output artifacts/evaluation_smoke
python3 -m unittest discover -s tests -v
```

Syntetické výsledky slúžia výlučne na overenie funkčnosti. Reálne výsledky
sú v [záverečnej správe](final_report.md).
