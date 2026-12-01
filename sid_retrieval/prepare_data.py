"""Convert the public MiniOneRec Amazon release to ReSID input files."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile


DATASETS = {"industrial": "Industrial_and_Scientific", "office": "Office_Products"}
SPLITS = ("train", "valid", "test")
FIELDS = ("user_id", "history_item_id", "item_id")


def source_files():
    for category in DATASETS.values():
        for split in SPLITS:
            yield f"{split}/{category}_5_2016-10-2018-11.csv"
        yield f"index/{category}.emb-qwen-td.npy"


def prepare(source, output):
    datasets = {}
    for dataset, category in DATASETS.items():
        splits = {}
        for split in SPLITS:
            path = source / split / f"{category}_5_2016-10-2018-11.csv"
            with path.open(encoding="utf-8", newline="") as handle:
                splits[split] = [
                    {field: row[field] for field in FIELDS}
                    for row in csv.DictReader(handle)
                ]
        embeddings = source / "index" / f"{category}.emb-qwen-td.npy"
        if not embeddings.is_file():
            raise FileNotFoundError(embeddings)
        datasets[dataset] = (splits, embeddings)

    output.mkdir(parents=True, exist_ok=False)
    for dataset, (splits, embeddings) in datasets.items():
        destination = output / dataset
        destination.mkdir()
        users = sorted({row["user_id"] for rows in splits.values() for row in rows})
        aliases = {user: f"u{index:06d}" for index, user in enumerate(users)}
        for split, rows in splits.items():
            with (destination / f"{split}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows({**row, "user_id": aliases[row["user_id"]]} for row in rows)
        copyfile(embeddings, destination / "item_embeddings.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="MiniOneRec's Amazon directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the ReSID dataset files")
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
