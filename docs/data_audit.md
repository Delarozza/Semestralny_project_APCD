# APCD-01 a APCD-03 · Audit a prieskumna analyza dat

## Vstupne data a cistenie

Zdroje sa prepajaju na urovni bunky a tyzdna. Obdlznik 42–49° s. s. a 125–116° z. d. priblizne vymedzuje pacificky severozapad. Analyza zahrna cele tyzdne od 6. maja 2019 do 25. decembra 2022 vratane. Suradnice pouzivame ako zemepisnu sirku a dlzku v stupnoch. Presny suradnicovy system, povodne odkazy a licencie datasetov treba potvrdit z podkladov k zadaniu. Pole `license` pri pozorovaniach sa vztahuje na jednotlive zaznamy.

| Subor | Riadky celkom | Riadky v oblasti a obdobi | Po vycisteni |
| --- | ---: | ---: | ---: |
| `Wildfire_Dataset.csv` | 9 509 925 | 243 020 | 242 977 jedinecnych kombinacii suradnic a datumu |
| `wildlife_all_mammals_observations.csv` | 1 032 896 | 35 785 | 31 795 zaznamov o cicavcoch |

- V poziarnych datach bolo 28 duplicit podla vybranych poli a 15 kombinacii suradnic a datumu s rozpornym oznacenim. Pri agregacii postacuje jeden zaznam `Yes`, aby bunka za dany tyzden dostala priznak poziaru. Sest pouzitych meteorologickych poli bolo vo vybranych zdrojovych riadkoch vyplnenych.
- Identifikatory pozorovani boli vyplnene a jedinecne. Vyradili sme 3 990 zaznamov so zakrytou polohou alebo s verejne uvadzanou nepresnostou nad 10 km. Najcastejsie taxony boli *Odocoileus hemionus columbianus* (4 469) a *Sciurus carolinensis* (2 981).
- Poziarny CSV obsahuje meteorologicke priznaky a ukazovatel poziarneho nebezpecenstva `erc`. Na analyzu sirenia jednotlivych poziarov by boli potrebne identifikatory udalosti a casove udaje o perimetri. Dostupne porovnanie vyuziva priznak poziaru v bunke a tyzdni.

## Vyber mriezky

Prekryv znamena, ze v bunke a tyzdni existuje zaznam z poziarneho zdroja a aspon jeden zaznam o cicavcovi.

| Krok mriezky | S poziarnymi datami | So zaznamami cicavcov | Prekryv celkom | S oznacenim Yes | Len No | Zaznamy cicavcov v prekryve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,25° | 27 472 | 12 808 | 2 301 | 278 | 2 023 | 4 210 |
| **0,5°** | **16 975** | **8 715** | **3 836** | **607** | **3 229** | **11 988** |
| 1° | 7 677 | 4 952 | 3 531 | 983 | 2 548 | 22 649 |

Krok 0,5° poskytuje najviac kombinacii bunka–tyzden s oboma zdrojmi a jemnejsie rozlisenie ako krok 1°. V prekryve je 37,7 % vycistenych zaznamov o cicavcoch. Modely vyhodnotime v bunkach s poziarnymi datami vratane tyzdnov s nulovym poctom zaznamov o cicavcoch.

## Prieskumne porovnanie

| Podmienka | Kombinacie bunka–tyzden | Zaznamy cicavcov | Priemer na bunku a tyzden | Median |
| --- | ---: | ---: | ---: | ---: |
| Len No | 14 496 | 10 219 | 0,705 | 0 |
| Aspon jeden priznak Yes | 2 479 | 1 769 | 0,714 | 0 |

V 811 kombinaciach bunky a kalendarneho mesiaca zaciatku tyzdna sa vyskytli oba typy tyzdnov. Pre kazdu kombinaciu sme vypocitali rozdiel priemerov (Yes minus No). Priemerny rozdiel je **+0,022 zaznamu za tyzden**. Vysledok je opisny a smer rozdielu sa medzi rokmi meni. Pocty zaznamov mozu ovplyvnit sezonnost, dostupnost miest, aktivita pozorovatelov aj pokrytie poziarneho zdroja.

Skript uklada mapu `coverage.png`, casove rady `weekly_coverage.png`, porovnanie podla rokov `fire_groups_by_year.csv` a audit `audit.json` do `artifacts/data/`.

## Pracovna cielova premenna

Predikujeme **pocet zaznamov o cicavcoch v bunke v nasledujucom tyzdni** na zaklade styroch predchadzajucich tyzdnov. Ciel vyjadruje zaznamenanu priestorovu aktivitu. Na odhad hustoty populacie treba poznat intenzitu pozorovania. Na analyzu pohybu jednotlivych zvierat treba trajektorie alebo identifikatory jedincov. S vyucujucim treba potvrdit, ci pracovna cielova premenna vyhovuje zadaniu a ake doplnujuce data su k dispozicii.

| Mnozina | Predikovane tyzdne | Kombinacie pod maskou | S oznacenim Yes | Len No |
| --- | ---: | ---: | ---: | ---: |
| Trenovacia | 109 | 10 574 | 1 493 | 9 081 |
| Validacna | 22 | 1 537 | 277 | 1 260 |
| Testovacia | 47 | 3 604 | 523 | 3 081 |

[Spolocny format dat a pravidla tvorby okien](data_contract.md)
