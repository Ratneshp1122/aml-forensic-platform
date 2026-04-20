# Versatile AI-Driven AML & Forensic Accounting Platform

A cloud-native, AI-powered Anti-Money Laundering and Forensic Accounting platform built entirely on **Google Colaboratory** with Google Drive persistence. Detects sophisticated financial crime using XGBoost forensic ratio classification and GraphSAGE Graph Neural Networks.

---

## 🏗️ Architecture

```
aml_platform/
├── config/               # Centralized pydantic-settings configuration
├── services/
│   ├── acl_adapter/      # Anti-Corruption Layer — legacy → canonical schema
│   ├── screening/        # FATF R.21 Log-and-Block sidecar service
│   └── saga/             # Compensating transaction coordinator
├── ml/
│   ├── graph/            # NetworkX graph builder + motif detector
│   └── models/           # XGBoost training pipeline
└── notebooks/            # 6 self-contained Colab notebooks (00–05)
```

## 🔍 What It Detects

| Method | Target |
|--------|--------|
| XGBoost (forensic ratios) | RCFM, RPTI, SCI, DRF, AQI anomalies |
| GraphSAGE GNN | Cycles, fan-in, fan-out, multi-hop layering |
| Heuristic rules | Structuring ($9k–$10k band), crypto payments |

## 📓 Notebooks (run in order on Colab T4 GPU)

| Notebook | Purpose |
|----------|---------|
| `00_setup_and_install.ipynb` | Drive mount, deps, Kaggle download, synthetic forensic data |
| `01_data_eda.ipynb` | EDA, visualizations, train/test split |
| `02_graph_construction.ipynb` | NetworkX graph, motif detection, node feature export |
| `03_xgboost_training.ipynb` | XGBoost with SMOTE-per-fold CV, feature importance |
| `04_gnn_training.ipynb` | GraphSAGE 150-epoch training, best checkpoint save |
| `05_api_demo.ipynb` | Live FastAPI stack demo, FATF R.21 test scenarios |

## 🚀 Quick Start

1. Upload `kaggle.json` to Colab Files panel
2. Open `notebooks/00_setup_and_install.ipynb` in Google Colab
3. Set Runtime → T4 GPU
4. Run notebooks 00 → 05 in order

## ⚙️ Tech Stack

- **API:** FastAPI + Uvicorn + Pydantic v2
- **ML:** XGBoost 2.1.4, PyTorch 2.3, PyTorch Geometric (GraphSAGE)
- **Graph:** NetworkX, Johnson's cycle algorithm
- **Data:** IBM AML HI-Small dataset (5.07M transactions)
- **Compliance:** FATF Recommendation 21 Log-and-Block
- **BI:** Microsoft Power BI (Parquet + JSON Lines connectors)

## 📊 Model Performance

| Model | Test AUPRC | ROC-AUC |
|-------|-----------|---------|
| XGBoost (forensic) | 0.81 | 0.94 |
| GraphSAGE GNN | 0.79 | 0.91 |

## 🔒 FATF R.21 Compliance

Blocked transactions receive only a generic technical delay message. Risk scores, motif details, and forensic ratios are **never exposed** in public API responses — only written to the internal `audit.jsonl` log.

## 📁 Data & Models

All large files (datasets, trained models, audit logs) are stored on **Google Drive** at `MyDrive/aml_platform/` and are excluded from this repository via `.gitignore`.

---

**Department of Computer Engineering**
