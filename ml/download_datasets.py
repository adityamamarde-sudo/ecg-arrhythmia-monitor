"""PhysioNet WFDB dataset downloader for the six supported ECG databases.

Supports downloading either a representative sample subset (``--mode sample``)
for rapid verification/prototyping or full databases (``--mode full``).
"""

import argparse
from pathlib import Path
from typing import Iterable, List, Optional
import urllib.request

import wfdb

from ml.config import DATA_DIR
from ml.datasets import DATASET_REGISTRY, get_dataset_dir


def _download_challenge2017_records(
    target_dir: Path,
    records: Optional[List[str]] = None,
) -> int:
    """Download Challenge 2017 REFERENCE.csv and selected .hea/.mat records."""
    target_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://physionet.org/files/challenge-2017/1.0.0/training"
    # Download REFERENCE-v3.csv (or REFERENCE.csv)
    for ref_name in ("REFERENCE-v3.csv", "REFERENCE.csv"):
        ref_dest = target_dir / ref_name
        if not ref_dest.exists():
            try:
                urllib.request.urlretrieve(f"{base_url}/{ref_name}", ref_dest)
            except Exception:
                pass

    if records is None:
        records = list(DATASET_REGISTRY["challenge2017"].sample_records)

    downloaded = 0
    for rec in records:
        rec_name = Path(rec).name
        folder_prefix = rec_name[:3]  # e.g. A00
        for ext in ("hea", "mat"):
            dest = target_dir / f"{rec_name}.{ext}"
            if not dest.exists():
                url = f"{base_url}/{folder_prefix}/{rec_name}.{ext}"
                urllib.request.urlretrieve(url, dest)
        downloaded += 1
    return downloaded


def download_datasets(
    dataset_ids: Iterable[str],
    mode: str = "sample",
    data_root: Path = DATA_DIR,
) -> None:
    """Download WFDB records from PhysioNet into ``data/physionet/<dataset_id>``."""
    for ds_id in dataset_ids:
        if ds_id not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset '{ds_id}'")
        spec = DATASET_REGISTRY[ds_id]
        ds_dir = get_dataset_dir(ds_id, data_root)
        ds_dir.mkdir(parents=True, exist_ok=True)

        if ds_id == "challenge2017":
            recs = None if mode == "full" else list(spec.sample_records)
            if mode == "full":
                print(f"[challenge2017] Downloading full database via wfdb.dl_database('{spec.pn_dir}')...")
                wfdb.dl_database(spec.pn_dir, dl_dir=str(ds_dir))
            else:
                print(f"[challenge2017] Downloading {len(recs or [])} sample records...")
                _download_challenge2017_records(ds_dir, records=recs)
            continue

        if mode == "full":
            print(f"[{ds_id}] Downloading full database '{spec.pn_dir}' -> {ds_dir}")
            wfdb.dl_database(spec.pn_dir, dl_dir=str(ds_dir))
        else:
            recs = list(spec.sample_records)
            print(f"[{ds_id}] Downloading {len(recs)} sample records from '{spec.pn_dir}' -> {ds_dir}")
            wfdb.dl_database(spec.pn_dir, dl_dir=str(ds_dir), records=recs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PhysioNet ECG datasets via WFDB.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASET_REGISTRY.keys()),
        help="Dataset IDs to download (default: all six)",
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="Download representative sample records or full databases",
    )
    args = parser.parse_args()
    download_datasets(args.datasets, mode=args.mode)


if __name__ == "__main__":
    main()
