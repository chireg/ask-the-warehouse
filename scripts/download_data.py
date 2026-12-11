"""Download the Olist Brazilian E-Commerce dataset from Kaggle into data/raw/.

Public dataset, so no Kaggle token is needed. About 43 MB compressed, 126 MB of CSVs.

    uv run python scripts/download_data.py
"""

import shutil
from pathlib import Path

import kagglehub

from warehouse_agent.config import get_settings

DATASET = "olistbr/brazilian-ecommerce"


def main() -> None:
    dest = get_settings().raw_data_dir
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(kagglehub.dataset_download(DATASET))
    for csv in sorted(src.glob("*.csv")):
        shutil.copy2(csv, dest / csv.name)
        print(f"{csv.name:45s} {csv.stat().st_size / 1e6:6.1f} MB")
    print(f"Saved to {dest}")


if __name__ == "__main__":
    main()
