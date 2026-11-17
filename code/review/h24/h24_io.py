# Computes: aggregate audit input and output helpers.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/h24_io.py --help.
import hashlib
import json
from pathlib import Path

import pandas as pd


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def record(out, paths):
    with (out.parent / "inputs.sha256").open("a") as manifest:
        for path in sorted(set(map(Path, paths))):
            with path.open("rb") as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    h.update(block)
            manifest.write(f"{h.hexdigest()}  {path}\n")


def json_out(out, name, value):
    (out / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def csv_out(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
