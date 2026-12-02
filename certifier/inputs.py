"""Read the portable replay inputs and keep generated results separate."""

from hashlib import sha256
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def digest(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def read_votes(path: Path):
    """Read one row per report, with the expert label and both saved votes."""
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            key = row["id"]
            if (not isinstance(key, str) or not key or key in rows
                    or row["label"] not in {"Keep", "Drop"}
                    or row["qwen"] not in {"K", "D"} or row["luna"] not in {"K", "D"}):
                raise ValueError(f"Invalid or duplicate vote row at {path}:{line_number}")
            rows[key] = row
    return rows
