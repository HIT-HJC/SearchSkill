#!/usr/bin/env python3
"""Run local 7B SkillBank discovery, rollout feedback, and refinement from B0 to B4."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_manifests import STAGES, load_jsonl
from restore_source_manifest import RELEASED_MANIFEST

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[2]
SFT_SCRIPTS = REPO_ROOT / "self_evolved_sft_7b/scripts"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_complete(manifest: Path, raw: Path) -> None:
    expected = {str(row["id"]) for row in load_jsonl(manifest)}
    rows = load_jsonl(raw)
    actual = [str(row["id"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError(f"Incomplete or duplicate rollout records: {raw}")


def check_retriever(host: str, port: int) -> None:
    payload = json.dumps({"queries": ["retrieval readiness check"], "topk": 1, "return_scores": True}).encode()
    request = urllib.request.Request(f"http://{host}:{port}/retrieve", data=payload,
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=30) as response:
        result = json.load(response)
    if not isinstance(result, dict) or not result.get("result"):
        raise RuntimeError("Retriever readiness check returned no results")


class Runner:
    def __init__(self, root: Path, dry_run: bool):
        self.root, self.dry_run = root, dry_run

    def run(self, name: str, command: list, inputs: list[Path], outputs: list[Path], gpu=None):
        command = [str(x) for x in command]
        if self.dry_run:
            print(json.dumps({"step": name, "gpu": gpu, "argv": command}), flush=True)
            return
        receipt = self.root / "completed" / f"{name}.json"
        request = {"argv": command, "inputs": {str(p): digest(p) for p in inputs}}
        if receipt.exists():
            old = json.loads(receipt.read_text(encoding="utf-8"))
            if old["request"] != request or any(
                not Path(p).exists() or digest(Path(p)) != sha for p, sha in old["outputs"].items()
            ):
                raise RuntimeError(f"Inputs or completed artifacts changed for {name}; use a new output directory")
            print(f"reuse {name}", flush=True)
            return
        env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = self.root / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"run {name} (log: {log})", flush=True)
        with log.open("a", encoding="utf-8") as handle:
            result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{name} failed ({result.returncode}); see {log}")
        missing = [str(p) for p in outputs if not p.is_file()]
        if missing:
            raise RuntimeError(f"{name} did not produce {missing}")
        write_json(receipt, {"request": request, "outputs": {str(p): digest(p) for p in outputs}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--b0", type=Path, default=REPO_ROOT / "skill_bank/inputs/seed_skill_bank.md")
    parser.add_argument("--source", type=Path, help="Ordered source manifest; otherwise restore the released pool")
    parser.add_argument("--output-dir", type=Path, default=SCRIPTS.parent / "outputs")
    parser.add_argument("--gpu-ids", help="Explicit CUDA device IDs, e.g. 0,1,2,3,4,5")
    parser.add_argument("--retriever-host", default="127.0.0.1")
    parser.add_argument("--retriever-port", type=int, default=8000)
    parser.add_argument("--num-shards", type=int, default=6)
    parser.add_argument("--seed", type=int, default=75631)
    parser.add_argument("--rollout-seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Build manifests and discovery packets on CPU")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without writing files or loading models")
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    gpus = [x.strip() for x in (args.gpu_ids or "").split(",") if x.strip()]
    if not args.prepare_only and not gpus:
        parser.error("--gpu-ids is required for model execution (also for its dry run)")
    if len(gpus) != len(set(gpus)):
        parser.error("--gpu-ids contains duplicate devices")

    root = args.output_dir.resolve()
    source = args.source.resolve() if args.source else root / "source_manifest.jsonl"
    b0 = args.b0.resolve()
    scripts = sorted(SCRIPTS.glob("*.py")) + [SFT_SCRIPTS / name for name in ("run_rollout.py", "merge_rollouts.py")]
    config = {
        "model_path": args.model_path, "b0_sha256": digest(b0),
        "source_sha256": digest(source) if args.source else json.loads((RELEASED_MANIFEST / "provenance.json").read_text())["sha256"],
        "seed": args.seed, "rollout_seed": args.rollout_seed, "num_shards": args.num_shards,
        "retriever": [args.retriever_host, args.retriever_port],
        "code_sha256": {str(p.relative_to(REPO_ROOT)): digest(p) for p in scripts},
    }
    if not args.dry_run:
        config_path = root / "run_config.json"
        if config_path.exists():
            if not args.resume:
                parser.error("Output exists; pass --resume or choose a new --output-dir")
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                parser.error("Run configuration changed; choose a new --output-dir")
        elif root.exists() and any(root.iterdir()):
            parser.error("Nonempty output directory has no run_config.json; choose a new directory")
        else:
            write_json(config_path, config)
        (root / "banks").mkdir(exist_ok=True)
        saved_b0 = root / "banks/B0.md"
        if saved_b0.exists() and digest(saved_b0) != digest(b0):
            parser.error("Saved B0 changed; choose a new output directory")
        if not saved_b0.exists():
            shutil.copyfile(b0, saved_b0)

    runner = Runner(root, args.dry_run)
    py = sys.executable
    if not args.source:
        runner.run("restore_source", [py, SCRIPTS / "restore_source_manifest.py", "--output", source],
                   [RELEASED_MANIFEST / "provenance.json", *sorted(RELEASED_MANIFEST.glob("shard_*.jsonl"))], [source])
    manifest_outputs = [root / "manifests/manifest_summary.json"]
    for stage in STAGES:
        folder = root / "manifests" / stage
        manifest_outputs.extend([folder / "manifest.jsonl", folder / "discovery.jsonl"])
        manifest_outputs.extend(folder / f"shard_{i:02d}.jsonl" for i in range(args.num_shards))
    runner.run("build_manifests", [py, SCRIPTS / "build_manifests.py", "--source", source,
        "--output-dir", root / "manifests", "--seed", args.seed, "--discovery-count", 120,
        "--num-shards", args.num_shards], [source], manifest_outputs)

    if not args.prepare_only and not args.dry_run:
        check_retriever(args.retriever_host, args.retriever_port)

    previous_bank = root / "banks/B0.md"
    previous_ledger = None
    for index, stage in enumerate(STAGES, 1):
        stage_root = root / "manifests" / stage
        packet = root / "packets" / f"{stage}_discovery.json"
        runner.run(f"{stage}_discovery_packet", [py, SCRIPTS / "build_discovery_packet.py",
            "--discovery", stage_root / "discovery.jsonl", "--stage", stage, "--output", packet],
            [stage_root / "discovery.jsonl"], [packet])
        if args.prepare_only:
            continue

        candidate = root / "banks" / f"{stage.upper()}.candidate.md"
        final = root / "banks" / f"{stage.upper()}.final.md"
        ledger = root / "reports" / f"{stage}_success_ledger.json"
        refine_packet = root / "packets" / f"{stage}_refine.json"

        def generate(mode, input_bank, evidence, output_bank, protected, seed):
            prefix = root / "banks" / f"{stage.upper()}.{mode}"
            metadata, raw = Path(f"{prefix}.metadata.json"), Path(f"{prefix}.raw.json")
            command = [py, SCRIPTS / "generate_bank.py", "--mode", mode,
                "--model-path", args.model_path, "--input-bank", input_bank, "--packet", evidence,
                "--output-bank", output_bank, "--metadata", metadata, "--raw-response", raw,
                "--bank-title", f"Retrieval Skill Bank {stage.upper()}", "--seed", seed]
            inputs = [input_bank, evidence]
            if protected:
                command.extend(["--protected-ledger", protected])
                inputs.append(protected)
            runner.run(f"{stage}_{mode}", command, inputs, [output_bank, metadata, raw], gpu=gpus[0])

        generate("discover", previous_bank, packet, candidate, previous_ledger, args.seed + index * 100)
        rollout = root / "rollouts" / f"{stage}_candidate"

        def worker(worker_index):
            for shard in range(worker_index, args.num_shards, len(gpus)):
                manifest = stage_root / f"shard_{shard:02d}.jsonl"
                output = rollout / "shards" / f"shard_{shard:02d}"
                runner.run(f"{stage}_rollout_{shard:02d}", [py, SFT_SCRIPTS / "run_rollout.py",
                    "--model-path", args.model_path, "--skill-bank-path", candidate,
                    "--manifest-path", manifest, "--output-dir", output,
                    "--retriever-host", args.retriever_host, "--retriever-port", args.retriever_port,
                    "--retriever-topk", 3, "--max-examples", 0, "--max-steps", 6,
                    "--temperature", 0.2, "--top-p", 0.95, "--seed", args.rollout_seed, "--resume"],
                    [manifest, candidate], [output / "trajectories.raw.jsonl", output / "summary.json"],
                    gpu=gpus[worker_index])
                if not args.dry_run:
                    check_complete(manifest, output / "trajectories.raw.jsonl")

        if args.dry_run:
            for i in range(min(len(gpus), args.num_shards)):
                worker(i)
        else:
            with ThreadPoolExecutor(max_workers=min(len(gpus), args.num_shards)) as pool:
                list(pool.map(worker, range(min(len(gpus), args.num_shards))))
        raw = rollout / "merged/trajectories.raw.jsonl"
        runner.run(f"{stage}_merge", [py, SFT_SCRIPTS / "merge_rollouts.py",
            "--shards-root", rollout / "shards", "--output-dir", rollout / "merged"],
            [rollout / "shards" / f"shard_{i:02d}/trajectories.raw.jsonl" for i in range(args.num_shards)],
            [raw, rollout / "merged/summary.json"])
        if not args.dry_run:
            check_complete(stage_root / "manifest.jsonl", raw)
            ledger.parent.mkdir(parents=True, exist_ok=True)
            if previous_ledger and not ledger.exists():
                shutil.copyfile(previous_ledger, ledger)
        runner.run(f"{stage}_refine_packet", [py, SCRIPTS / "build_refine_packet.py",
            "--rollout-dir", rollout / "merged", "--manifest", stage_root / "manifest.jsonl",
            "--bank-path", candidate, "--ledger", ledger, "--stage", stage, "--output", refine_packet],
            [raw, stage_root / "manifest.jsonl", candidate] + ([previous_ledger] if previous_ledger else []),
            [refine_packet, ledger])
        generate("refine", candidate, refine_packet, final, ledger, args.seed + index * 100 + 1)
        previous_bank, previous_ledger = final, ledger

    if not args.prepare_only and not args.dry_run:
        shutil.copyfile(previous_bank, root / "SkillBank_B4_final.md")
        shutil.copyfile(previous_ledger, root / "reports/skill_success_ledger.json")
    print("Preparation complete" if args.prepare_only else "B0-to-B4 plan complete" if args.dry_run else "B0-to-B4 complete")


if __name__ == "__main__":
    main()
