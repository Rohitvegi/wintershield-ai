"""Load the processed tables into DynamoDB (run in AWS CloudShell after create_tables.sh).

    python3 infra/load_data.py            # datasets/processed/*.csv (real data)
    python3 infra/load_data.py --sample   # datasets/sample/*.csv   (SIMULATED, for testing)

Re-running overwrites items with the same key, so it is safe to repeat after rebuilding.
"""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
TABLES = {"connections": "connections", "timetable": "timetable"}


def item(row):
    out = {}
    for k, v in row.items():
        v = (v or "").strip()
        if v == "":
            continue  # DynamoDB items just leave out blank fields
        try:
            out[k] = Decimal(v) if k not in ("pk", "train", "trainA", "trainB") and v.lstrip("-").replace(".", "", 1).isdigit() else v
        except Exception:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="load the SIMULATED sample tables")
    ap.add_argument("--region", default="ap-south-1")
    args = ap.parse_args()

    folder = ROOT / "datasets" / ("sample" if args.sample else "processed")
    if not (folder / "connections.csv").exists():
        raise SystemExit(f"{folder}/connections.csv not found. Build it first "
                         "(python datasets/scripts/build_dataset.py) or use --sample.")
    db = boto3.resource("dynamodb", region_name=args.region)
    for csv_name, table_name in TABLES.items():
        with open(folder / f"{csv_name}.csv", newline="", encoding="utf-8") as f:
            rows = [item(r) for r in csv.DictReader(f)]
        with db.Table(table_name).batch_writer(overwrite_by_pkeys=["pk"]) as batch:
            for r in rows:
                batch.put_item(Item=r)
        print(f"Loaded {len(rows)} items into {table_name} from {folder.name}/{csv_name}.csv")


if __name__ == "__main__":
    main()
