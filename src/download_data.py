from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "502/online+retail+ii.zip"
)


def download_dataset():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = RAW_DIR / "online_retail_II.xlsx"

    if dataset_path.exists():
        print("Dataset already exists.")
        return dataset_path

    print("Downloading Online Retail II dataset...")

    response = requests.get(DATA_URL, timeout=180)
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as archive:

        excel_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx")
        ]

        if not excel_files:
            raise FileNotFoundError(
                "Excel dataset not found in archive."
            )

        with archive.open(excel_files[0]) as source:
            dataset_path.write_bytes(source.read())

    print("Dataset downloaded successfully.")
    print(f"Saved to: {dataset_path}")

    return dataset_path


if __name__ == "__main__":
    download_dataset()