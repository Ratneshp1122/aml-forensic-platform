"""
AML Platform — Configuration Settings
Uses pydantic-settings so all values can be overridden via environment variables
or a .env file placed in the project root.
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── Paths (Google Drive) ────────────────────────────────────────────────
    DRIVE_ROOT: str = "/content/drive/MyDrive/aml_platform"
    RAW_DATA_DIR: str = "/content/drive/MyDrive/aml_platform/data/raw"
    PROCESSED_DATA_DIR: str = "/content/drive/MyDrive/aml_platform/data/processed"
    MODEL_DIR: str = "/content/drive/MyDrive/aml_platform/models"
    LOG_DIR: str = "/content/drive/MyDrive/aml_platform/logs"

    # ── Dataset ─────────────────────────────────────────────────────────────
    IBM_AML_FILENAME: str = "HI-Small_Trans.csv"
    GNN_SAMPLE_SIZE: int = 10_000          # rows used for GNN training
    RANDOM_SEED: int = 42

    # ── Risk Thresholds ──────────────────────────────────────────────────────
    BLOCK_THRESHOLD: float = 0.75          # FATF R.21 Log-and-Block
    FLAG_THRESHOLD: float = 0.50           # Analyst review queue

    # ── API ──────────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_TITLE: str = "AML Forensic Accounting Platform"
    API_VERSION: str = "0.1.0"

    # ── Model files ──────────────────────────────────────────────────────────
    XGB_MODEL_FILENAME: str = "xgb_aml_model.json"
    GNN_MODEL_FILENAME: str = "gnn_aml_model.pt"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
