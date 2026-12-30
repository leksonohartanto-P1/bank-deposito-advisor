"""Siapkan model dan data contoh untuk aplikasi Streamlit.

Jalankan dari folder utama repo:  python streamlit_app/build_assets.py
Skrip memakai pipeline dan training asli project, tanpa Docker.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bank_deposito.bootstrap import ensure_dataset  # noqa: E402
from bank_deposito.cleaning import BankDepositCleaner  # noqa: E402
from bank_deposito.dashboard import split_test_frame  # noqa: E402
from bank_deposito.schema import FEATURE_COLUMNS  # noqa: E402
from bank_deposito.training import train_models  # noqa: E402

ASSETS = ROOT / "streamlit_app" / "assets"


def main() -> None:
    dataset = ROOT / "data" / "raw" / "bank-additional-full.csv"
    print("Dataset:", ensure_dataset(dataset)["status"])
    clean = BankDepositCleaner.from_csv(dataset).clean().clean
    metadata = train_models(clean, ROOT / "artifacts")
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "artifacts" / "champion.joblib", ASSETS / "champion.joblib")
    split_test_frame(clean)[FEATURE_COLUMNS].to_csv(
        ASSETS / "contoh_nasabah.csv", index=False, lineterminator="\n"
    )
    test = metadata["champion_test"]
    print("Champion:", metadata["model_name"], "threshold", round(metadata["threshold"], 6))
    print("Test ROC AUC", round(test["roc_auc"], 4), "F2", round(test["f2"], 4))


if __name__ == "__main__":
    main()
