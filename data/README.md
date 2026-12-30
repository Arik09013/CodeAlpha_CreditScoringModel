# Dataset Directory — Credit Scoring Model

## Source Dataset
- **Name:** Statlog (German Credit Data)
- **Repository:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)
- **Direct Data File:** https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
- **Attribution:** Prof. Dr. Hans Hofmann, Institut für Statistik und Ökonometrie, Universität Hamburg (1994).

## Dataset Overview
- **Rows:** 1,000 credit applicants
- **Features:** 20 attributes (7 numerical, 13 categorical)
- **Target:** Binary credit risk (`0 = Good Credit / Low Risk` [700 rows, 70%], `1 = Bad Credit / High Risk` [300 rows, 30%])

## Automatic Acquisition
Raw and cleaned dataset files (`german.data`, `german_credit_clean.csv`) are intentionally excluded from version control via `.gitignore` and downloaded automatically when running:

```bash
python -m src.data_loader
```
