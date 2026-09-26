#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cosine_kmeans(matrix: np.ndarray, clusters: int, seed: int, iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = [matrix[int(rng.integers(0, len(matrix)))]]
    for _ in range(1, clusters):
        similarity = matrix @ np.stack(centers).T
        nearest = similarity.max(axis=1)
        centers.append(matrix[int(np.argmin(nearest))])
    centers_array = np.stack(centers)
    labels = np.zeros(len(matrix), dtype=np.int64)
    for _ in range(iterations):
        similarity = matrix @ centers_array.T
        new_labels = similarity.argmax(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster in range(clusters):
            members = matrix[labels == cluster]
            if len(members) == 0:
                centers_array[cluster] = matrix[int(rng.integers(0, len(matrix)))]
                continue
            center = members.mean(axis=0)
            centers_array[cluster] = center / max(float(np.linalg.norm(center)), 1e-12)
    distances = 1.0 - matrix @ centers_array.T
    return labels, distances


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("nq", "triviaqa"), required=True)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT / "data_preparation/samples")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=72529)
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    path = args.source_root / args.source / "train_sample_full.jsonl"
    rows = load_jsonl(path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()

    embeddings: list[np.ndarray] = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        encoded = tokenizer(
            [str(row["question"]) for row in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state.float()
        mask = encoded["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        embeddings.append(pooled.cpu().numpy())
        print(
            json.dumps(
                {"event": "embedded", "source": args.source, "processed": min(start + len(batch), len(rows)), "total": len(rows)}
            ),
            flush=True,
        )

    matrix = np.concatenate(embeddings, axis=0)
    labels, distances = cosine_kmeans(matrix, args.clusters, args.seed)
    assignments = {
        f"{args.source}:{row['id']}": f"c{int(label):02d}"
        for row, label in zip(rows, labels)
    }
    rng = random.Random(args.seed)
    representatives: dict[str, list[dict[str, str]]] = {}
    for cluster in range(args.clusters):
        indices = np.where(labels == cluster)[0].tolist()
        indices.sort(key=lambda index: float(distances[index, cluster]))
        nearest = indices[:8]
        if len(nearest) < 8:
            remaining = [index for index in indices if index not in nearest]
            rng.shuffle(remaining)
            nearest.extend(remaining[: 8 - len(nearest)])
        representatives[f"c{cluster:02d}"] = [
            {"id": f"{args.source}:{rows[index]['id']}", "question": str(rows[index]["question"])}
            for index in nearest
        ]
    payload = {
        "source": args.source,
        "model_path": args.model_path,
        "method": "same_7b_last_hidden_state_mean_pooling_cosine_kmeans",
        "seed": args.seed,
        "cluster_count": args.clusters,
        "assignments": assignments,
        "cluster_sizes": {
            f"c{cluster:02d}": int((labels == cluster).sum())
            for cluster in range(args.clusters)
        },
        "representatives": representatives,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "source": args.source, "cluster_sizes": payload["cluster_sizes"]}))


if __name__ == "__main__":
    main()
