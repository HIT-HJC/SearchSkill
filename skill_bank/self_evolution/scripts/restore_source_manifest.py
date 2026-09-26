#!/usr/bin/env python3
"""Restore the evolution source order from the released SFT manifest shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RELEASED_MANIFEST = REPO_ROOT / "self_evolved_sft_7b/data/manifest"


def interleave(parts: list[list[dict]]) -> list[dict]:
    return [row for group in zip_longest(*parts) for row in group if row is not None]


def restore(manifest_dir: Path) -> list[dict]:
    provenance = json.loads((manifest_dir / "provenance.json").read_text(encoding="utf-8"))
    if provenance["rows"] != 8000 or provenance["shards"] != 6:
        raise ValueError("Expected the released 8,000-row, six-shard manifest")
    parts = []
    for index in range(6):
        name = f"shard_{index:02d}.jsonl"
        # Git may convert LF to CRLF on Windows; the manifest contents are unchanged.
        content = (manifest_dir / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != provenance["sha256"][name]:
            raise ValueError(f"Released manifest checksum mismatch: {name}")
        parts.append([json.loads(line) for line in content.splitlines() if line.strip()])

    # The formal SFT launcher concatenated the original four shards, then
    # re-sharded that concatenation into six. Undo BOTH operations: input
    # order affects the seeded, label-balanced discovery/rollout sampling.
    concatenated = interleave(parts)
    if len(concatenated) != 8000 or len({row["id"] for row in concatenated}) != 8000:
        raise ValueError("Expected 8,000 unique examples")
    return interleave([concatenated[i * 2000 : (i + 1) * 2000] for i in range(4)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=RELEASED_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = restore(args.manifest_dir)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Refusing to replace a different manifest: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
