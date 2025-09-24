# WiDS Phase 2 - End-to-End ML Project

## Overview
This project contains end-to-end pipelines for a regression task:
- Data preprocessing (pandas + scikit-learn)
- Feature transformation (scikit-learn + feature-engine)
- Model training (XGBoost, LightGBM, CatBoost, Ridge)
- Hyperparameter search (Optuna)
- Ensemble (weighted average)
- Model export and CLI inference

## Structure
```
wids_phase2/
├─ data/
├─ src/
│  ├─ preprocessing.py
│  ├─ features.py
│  ├─ models.py
│  ├─ train.py
│  ├─ hparam_search.py
│  ├─ ensemble.py
│  ├─ evaluate.py
│  └─ predict_cli.py
├─ models/
├─ requirements.txt
└─ report.md
```

## Quick start
1. Install dependencies:
   `pip install -r requirements.txt`
2. Put `train.csv` (and optional `holdout.csv`) under `data/`.
3. Train a model:
   `python src/train.py --train data/train.csv --target TARGET_COL --model xgboost --out models/xgb.pkl`
4. Run ensemble:
   `python src/ensemble.py --train data/train.csv --target TARGET_COL --out models`
5. Predict with CLI:
   `python src/predict_cli.py --model models/ensemble_info.pkl --input data/test.csv --out predictions.csv`

## Notes
- If the target is not on scale [0,1] and you require RMSE in [0,1], use `--scale_target` in train.py.
- For time-series data, prefer time-based validation instead of KFold.
