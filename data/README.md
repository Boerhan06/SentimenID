# Data Directory (`SentimenID`)

Raw and processed parquet files are **not committed to git** (see `.gitignore`).

## Primary Dataset: IndoNLU SmSA
- **Hugging Face Dataset ID:** `indonlp/indonlu`
- **Subset:** `smsa` (Indonesian Sentiment Analysis — 3 classes: `positive`, `neutral`, `negative`)
- **Format / Revision:** `refs/convert/parquet` (auto-converted Parquet branch, compatible with modern `datasets>=3.0/5.0` without legacy loading scripts)
- **Fallback Adapter:** `emot` (IndoNLU Emotion Classification) is also supported in `src/data_prep.py` by setting `dataset.subset: "emot"` in `configs/experiment.yaml`.

## How to Reproduce Locally
```powershell
.venv\Scripts\python.exe -m src.data_prep
```

This writes:
- `data/raw/smsa/{train,validation,test}.parquet`
- `data/processed/smsa/{train,validation,test}.parquet`
- `artifacts/dataset_metadata.json` (repo SHA, license, download timestamp, label mapping, split counts)
- `artifacts/duplicate_audit.json` (intra-split and cross-split exact & normalized duplicate audit)
