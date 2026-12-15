# APCD – predikcia zaznamenanej aktivity cicavcov pri lesných požiaroch

**Záverečná správa · reálny experiment · 15. 12. 2026**

## Zhrnutie

Porovnali sme Persistence, ConvLSTM a GConvLSTM na spoločnej priestorovo-časovej
mriežke pacifického severozápadu. Na 3 604 platných testovacích kombináciách
bunka–týždeň dosiahla GConvLSTM najnižšie MAE (0,816); najnižšie RMSE (2,022)
dosiahla Persistence. Grafová architektúra zlepšila priemernú absolútnu chybu,
no nepodarilo sa jej prekonávať jednoduchú referenciu pri veľkých chybách.
Nejde o meranie skutočnej početnosti zvierat ani dôkaz príčinného vplyvu požiarov.

## 1. Dáta, audit a cieľ (rola A)

Zdroje: dodané súbory `Wildfire_Dataset.csv` a
`wildlife_all_mammals_observations.csv`. Počet 9 509 925 a 1 032 896 surových
riadkov sa po výbere oblasti (42–49° s. š., 125–116° z. d.), časového obdobia
(6. 5. 2019 až 25. 12. 2022) a čistení zmenšil na 242 977 unikátnych
kombinácií súradníc/dátumu a 31 795 záznamov cicavcov. Vylúčených bolo 3 990
záznamov s neprijateľnou presnosťou alebo zakrytou polohou. Zdrojové odkazy
a licencie datasetov je ešte potrebné potvrdiť podľa podkladov k zadaniu.

Mriežka 0,5° × 0,5° (14 × 18, 252 buniek) mala najväčší prekryv oboch
zdrojov (3 836 kombinácií bunka–týždeň) zo skúšaných rozlíšení 0,25°, 0,5°
a 1°. Vstup tvoria štyri predchádzajúce týždne, cieľ je počet záznamov
cicavcov v nasledujúcom týždni. Nuly znamenajú chýbajúce vyhovujúce
záznamy, nie neprítomnosť zvierat. Cieľová maska označuje pokrytie požiarneho
zdroja. Základný prieskum na porovnateľných bunkách a mesiacoch ukázal
opisný rozdiel +0,022 záznamu/týždeň medzi týždňami s požiarom a bez neho.

![Pokrytie oboch zdrojov](results/coverage.png)

![Časové pokrytie](results/weekly_coverage.png)

| Množina | Okno cieľa (počet) | Platné bunky × týždne |
| --- | ---: | ---: |
| Tréning 2019–2021 | 109 | 10 574 |
| Validácia 2021 | 22 | 1 537 |
| Test 2022 | 47 | 3 604 |

Časové bloky sa neprekrývajú ani v histórii. Šestnásť vstupných kanálov
obsahuje historické záznamy cicavcov, požiarny príznak, pokrytie a počet
požiarnych bodov, šesť meteorologických atribútov a ich masky dostupnosti.
Parametre štandardizácie sa počítajú iba zo vstupných tréningových týždňov.
Podrobnosti: [audit dát](data_audit.md) a [dátový kontrakt](data_contract.md).

## 2. Referencia a ConvLSTM (rola B)

Persistence predikuje počet z posledného dostupného vstupného týždňa.
ConvLSTM prijíma raster [B, 4, C, 14, 18], kombinuje konvolúcie 3 × 3
s LSTM bránami a predikuje následujúci raster pomocou readoutu 1 × 1.
Podrobnosti: [ConvLSTM](convlstm.md).

## 3. Graf a GConvLSTM (rola C)

Bunkám priradíme uzly v rovnakom poradí ako v rastri. Štyria ortogonálni
susedia tvoria 472 neorientovaných hrán; self-loops slúžia na zachovanie
vlastného signálu. Graf nezávisí od pozorovaní ani cieľov, preto jeho
štruktúra nepoužíva informácie z testovacej množiny.

![Priestorový graf](results/graph.png)

GConvLSTM prijíma [B, 4, 252, 16]. V každom kroku vytvorí Z = [X_t, H_(t-1)]
a s normalizovanou maticou susednosti S = D^(-1/2)(A+I)D^(-1/2) použije
grafovú konvolúciu na LSTM brány. Pri K = 2 kombinuje lokálny signál Z
a informáciu zo susedov SZ. Pamäťová bunka a rekurentný stav sa aktualizujú
štandardnými LSTM rovnicami. Posledný stav dvoch vrstiev prechádza lineárnym
readoutom a výsledok sa preformuje na raster [B, 14, 18].
Podrobnosti: [GConvLSTM](gconvlstm.md).

## 4. Tréning a výber konfigurácie

Oba modely používajú rovnakú tréningovú/validačnú množinu, cieľ, masku,
Adam (learning rate 0,001, batch size 16), seed 0, najviac 40 epoch,
early stopping po 8 epochách, maskovanú MSE alebo Huberovu stratu.
Výber epochy aj konfigurácie prebieha výlučne podľa validačného MAE
(v pôvodných jednotkách). Finálne predikcie sú denormalizované a nezáporné.

| Model | Kandidát | Parametre | Najlepšia epocha | Val. MAE | Val. RMSE | Čas (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ConvLSTM | small_mse | 37,009 | 19 | 0.7311 | 1.6613 | 10.20 |
| ConvLSTM | medium_mse | 129,313 | 19 | 0.7197 | 1.5808 | 18.99 |
| ConvLSTM | **medium_huber** | 129,313 | 19 | 0.7105 | 1.5980 | 17.26 |
| ConvLSTM | medium_dropout | 129,313 | 15 | 0.7125 | 1.5973 | 14.64 |
| GConvLSTM | small_mse | 8,337 | 25 | 0.7322 | 1.6269 | 3.15 |
| GConvLSTM | medium_mse | 28,961 | 15 | 0.7345 | 1.6340 | 4.96 |
| GConvLSTM | **medium_huber** | 28,961 | 19 | 0.7168 | 1.6180 | 5.77 |
| GConvLSTM | medium_dropout | 28,961 | 22 | 0.7180 | 1.5668 | 5.86 |

Víťazom oboch vyhľadávaní je 32+32 s Huberovou stratou, bez dropoutu.
GConvLSTM má 28 961 trénovateľných parametrov oproti 129 313 pri ConvLSTM
(približne o 77,6 % menej). Meranie prebehlo na CPU Apple arm64 s 2 vláknami PyTorch;
čas je orientačný, pretože tréningy bežali paralelne. Python 3.9, PyTorch 2.8.0,
NumPy 2.0.2. Presný seed, konfigurácie a história výberu sú v
[ConvLSTM selection](results/convlstm_selection.json) a
[GConvLSTM selection](results/gconvlstm_selection.json).

## 5. Výsledky na reálnych testovacích dátach

Predikcie všetkých modelov boli porovnané nad rovnakými identifikátormi vzoriek,
bunkami, horizontom, cieľom a maskou. MAE je priemerná absolútna chyba;
RMSE je odmocnina z priemeru štvorcov chýb. Obe sa vyjadrujú v počte záznamov
na bunku a týždeň a pri oboch je menšia hodnota lepšia.

| Model | n | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Persistence | 3 604 | 0,9007 | **2,0224** |
| ConvLSTM | 3 604 | 0,8260 | 2,1059 |
| GConvLSTM | 3 604 | **0,8156** | 2,1153 |

GConvLSTM znížila MAE oproti Persistence o 9,45 % a oproti ConvLSTM o 1,27 %.
RMSE však ostáva vyššie než pri Persistence (o 4,60 %) a ConvLSTM (o 0,45 %).
Vyššie RMSE indikuje, že väčšie jednotlivé chyby zostávajú problémom.
Modely boli vybrané podľa MAE; rozdiely medzi nimi nepovažujeme za
štatisticky preukázané bez ďalších behov a testovania neistoty.

![Celkové MAE a RMSE](results/overall.png)

![Vývoj chyby podľa týždňa](results/weekly_mae.png)

![Priestorové MAE; spoločná mierka, sivá = bez testovacích dát](results/spatial_mae.png)

## 6. Porovnanie podľa požiaru a počasia

V týždňoch bez požiaru (n = 3 081) dosiahol GConvLSTM MAE 0,805, s požiarom
(n = 523) MAE 0,881. Obe neurónové siete zlepšujú MAE oproti Persistence
v oboch skupinách, no pri požiaroch má GConvLSTM RMSE 2,730 oproti 2,267
pri Persistence. Požiarové týždne teda predstavujú náročnejšie predikcie;
rozdiel však môže súvisieť aj s pokrytím, sezónou a pozorovacím úsilím.

Meteorologické kategórie low/medium/high vznikli podľa tercilov určených
len z tréningových vstupných týždňov pod maskou; hodnoty presne na hranici
patria do nižšej kategórie. Hodnoty cieľového týždňa používame iba na spätné
vyhodnotenie. Chýbajúce skupiny majú n = 0 a neuvádzame v nich metriku.
Zachovávame pôvodné jednotky jednotlivých meteorologických polí.

| Príznak | Dolná hranica | Horná hranica |
| --- | ---: | ---: |
| pr | 0.05714 | 1.183 |
| rmax | 76.75 | 88.23 |
| tmmx | 289.9 | 297.3 |
| vs | 3.057 | 3.74 |
| vpd | 0.5711 | 1.105 |
| erc | 27.45 | 46.57 |

| Skupina | n | Persistence MAE / RMSE | ConvLSTM MAE / RMSE | GConvLSTM MAE / RMSE |
| --- | ---: | ---: | ---: | ---: |
| fire: no | 3081 | 0.880 / 1.978 | 0.813 / 1.993 | 0.805 / 1.992 |
| fire: yes | 523 | 1.021 / 2.267 | 0.903 / 2.677 | 0.881 / 2.730 |
| fire: missing | 0 | — | — | — |
| pr: low | 1428 | 0.882 / 2.001 | 0.765 / 1.889 | 0.745 / 1.875 |
| pr: medium | 1045 | 0.960 / 2.182 | 0.889 / 2.294 | 0.888 / 2.350 |
| pr: high | 1131 | 0.870 / 1.892 | 0.845 / 2.183 | 0.838 / 2.172 |
| pr: missing | 0 | — | — | — |
| rmax: low | 1163 | 0.754 / 1.879 | 0.721 / 2.191 | 0.709 / 2.260 |
| rmax: medium | 1062 | 0.976 / 2.133 | 0.867 / 1.940 | 0.858 / 1.912 |
| rmax: high | 1379 | 0.966 / 2.051 | 0.884 / 2.155 | 0.873 / 2.138 |
| rmax: missing | 0 | — | — | — |
| tmmx: low | 1161 | 0.817 / 1.833 | 0.808 / 2.214 | 0.828 / 2.270 |
| tmmx: medium | 892 | 1.119 / 2.229 | 0.925 / 1.830 | 0.915 / 1.768 |
| tmmx: high | 1551 | 0.838 / 2.032 | 0.782 / 2.170 | 0.749 / 2.178 |
| tmmx: missing | 0 | — | — | — |
| vs: low | 1517 | 0.978 / 2.241 | 0.877 / 2.286 | 0.867 / 2.300 |
| vs: medium | 1146 | 0.874 / 1.900 | 0.775 / 1.817 | 0.778 / 1.836 |
| vs: high | 941 | 0.808 / 1.781 | 0.806 / 2.131 | 0.779 / 2.123 |
| vs: missing | 0 | — | — | — |
| vpd: low | 1217 | 0.898 / 1.943 | 0.895 / 2.291 | 0.900 / 2.316 |
| vpd: medium | 952 | 1.102 / 2.261 | 0.933 / 1.905 | 0.914 / 1.853 |
| vpd: high | 1435 | 0.769 / 1.918 | 0.697 / 2.068 | 0.679 / 2.100 |
| vpd: missing | 0 | — | — | — |
| erc: low | 1319 | 0.946 / 2.029 | 0.930 / 2.285 | 0.921 / 2.282 |
| erc: medium | 1031 | 1.099 / 2.294 | 0.924 / 1.925 | 0.921 / 1.898 |
| erc: high | 1254 | 0.690 / 1.761 | 0.636 / 2.051 | 0.618 / 2.102 |
| erc: missing | 0 | — | — | — |



![Skupinové MAE a počet platných dvojíc bunka–týždeň](results/grouped_mae.png)

GConvLSTM má najnižšie MAE vo väčšine meteorologických skupín; nie vo
všetkých (napr. nízke tmmx a stredné vs preferujú ConvLSTM). Podrobné
krížové skupiny požiar × počasie, vrátane n a RMSE, obsahuje
[metrics_by_group.csv](results/metrics_by_group.csv).

## 7. Záver a obmedzenia

Grafová architektúra priniesla mierne zlepšenie absolútnej chyby oproti
ConvLSTM pri menšom počte parametrov, ale žiadny model nevyhráva vo všetkých
metrikách. Persistence je stále hodnotná referencia. Ďalším krokom by bolo
opakovať tréning s viacerými seedmi, skúmať chyby pri extrémnych hodnotách,
testovať alternatívnu topológiu grafu a presnejšie zohľadniť pozorovacie
úsilie. Počet záznamov nedokazuje hustotu populácie alebo migráciu jedincov.
Maska požiarneho pokrytia nezaručuje pozorovanie zvierat; graf neobsahuje
terénne bariéry a konkrétne trasy. Pozorované rozdiely nie sú dôkazom
príčinného účinku lesných požiarov.

## 8. Reprodukovateľnosť a výstupy

```bash
python3 -m pip install -r requirements-models.txt
python3 scripts/prepare_data.py
python3 scripts/build_graph.py
OMP_NUM_THREADS=2 python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml
python3 scripts/train_gconvlstm.py --config configs/gconvlstm.yaml
python3 scripts/evaluate_models.py
python3 -m unittest discover -s tests -v
```

V priečinku `docs/results/` sú agregované výsledky skutočného behu,
grafy, metriky, vybrané konfigurácie a záznamy výberu. Surové CSV,
vygenerované dáta, váhy a predikcie sa neukladajú do Gitu.
Úplné výstupy sú v lokálnom `artifacts/` a dajú sa reprodukovať príkazmi vyššie.
