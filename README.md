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

## Priprava dat

```bash
python3 -m pip install -r requirements-data.txt
python3 scripts/prepare_data.py
```

Skript spracuje lokalne CSV `Wildfire_Dataset.csv` a `wildlife_all_mammals_observations.csv`. V adresari `artifacts/data/` vytvori spolocny subor pre oba modely, casove rozdelenie, tabulky a grafy. [Audit a vysledky analyzy](docs/data_audit.md) · [Format dat pre modely](docs/data_contract.md)

## Porovnanie modelov

Pre oba modely pouzijeme rovnake priznaky, cielovu premennu, horizont, testovacie priklady a masku. ConvLSTM pracuje s mriezkou a GConvLSTM s grafom z tych istych buniek. Modely vyberame na validacnej mnozine. Vysledky modelov porovname aj s jednoduchou predikciou z posledneho tyzdna. Pre ciselny ciel uvedieme MAE a RMSE celkovo aj podla pocasia a dostupnych poziarnych podmienok. Pri kazdej skupine uvedieme pocet prikladov.

Na odovzdanie pripravime kod, konfiguracie, prikazy na zopakovanie experimentov, tabulky metrik, grafy a spravu so zisteniami a obmedzeniami.
