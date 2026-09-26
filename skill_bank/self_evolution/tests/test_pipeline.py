"""CPU integration tests; model calls are replaced with deterministic stand-ins."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import generate_bank
import run_pipeline
from build_manifests import load_jsonl
from restore_source_manifest import RELEASED_MANIFEST, restore


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PipelineTests(unittest.TestCase):
    def test_source_order_round_trip(self):
        rows = restore(RELEASED_MANIFEST)
        self.assertEqual(len(rows), 8000)
        self.assertEqual(len({row["id"] for row in rows}), 8000)
        original_four_concatenated = [row for i in range(4) for row in rows[i::4]]
        for i in range(6):
            self.assertEqual(original_four_concatenated[i::6], load_jsonl(RELEASED_MANIFEST / f"shard_{i:02d}.jsonl"))

    def test_bank_validation(self):
        bank = (run_pipeline.REPO_ROOT / "self_evolved_sft_7b/data/SkillBank_B4_final.md").read_text(encoding="utf-8")
        ok, ids, missing = generate_bank.valid_bank(bank, [])
        self.assertTrue(ok, missing)
        self.assertGreaterEqual(len(ids), 5)
        self.assertFalse(generate_bank.valid_bank(bank, ["missing-protected-skill"])[0])
        self.assertFalse(generate_bank.valid_bank(bank + "\n`bridge-entity-search`\n", [])[0])
        wrapped = "```json\n" + json.dumps({"final_bank_markdown": bank}) + "\n```"
        self.assertEqual(generate_bank.extract_json(wrapped)["final_bank_markdown"], bank)

    def test_full_orchestration_resume_and_artifact_validation(self):
        real_run = subprocess.run
        model_calls = []

        def stand_in(command, **kwargs):
            kind = Path(command[1]).name
            if kind not in {"generate_bank.py", "run_rollout.py"}:
                return real_run(command, **kwargs)
            model_calls.append(command)

            def arg(name):
                return command[command.index(name) + 1]

            if kind == "generate_bank.py":
                # Stand in for a valid generated bank while exercising the
                # real packet/ledger path. This is not a generation-quality test.
                bank = (run_pipeline.REPO_ROOT / "self_evolved_sft_7b/data/SkillBank_B4_final.md").read_text(encoding="utf-8")
                Path(arg("--output-bank")).write_text(bank, encoding="utf-8")
                for flag in ("--metadata", "--raw-response"):
                    Path(arg(flag)).write_text("{}", encoding="utf-8")
            else:
                output = Path(arg("--output-dir"))
                rows = load_jsonl(Path(arg("--manifest-path")))
                results = [dict(row, final_answer="mock prediction", steps=[{
                    "primary_skill": "bridge-entity-search", "action": "search", "query": "mock query"
                }], validation={"passed": i % 3 == 0, "em": i % 3 == 0}) for i, row in enumerate(rows)]
                write_rows(output / "trajectories.raw.jsonl", results)
                write_rows(output / "trajectories.passed.jsonl", [r for r in results if r["validation"]["passed"]])
                write_rows(output / "trajectories.failed.jsonl", [r for r in results if not r["validation"]["passed"]])
                (output / "summary.json").write_text(json.dumps({"processed": len(results)}), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory(prefix="searchskill-evolution-test-") as directory:
            root = Path(directory) / "run"
            argv = [str(SCRIPTS / "run_pipeline.py"), "--output-dir", str(root), "--gpu-ids", "1,2"]
            with patch.object(sys, "argv", argv + ["--prepare-only"]), patch.object(run_pipeline.subprocess, "run", side_effect=stand_in), patch.object(run_pipeline, "check_retriever") as retriever, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            self.assertEqual(model_calls, [])
            retriever.assert_not_called()
            with patch.object(sys, "argv", argv + ["--resume"]), patch.object(run_pipeline.subprocess, "run", side_effect=stand_in), patch.object(run_pipeline, "check_retriever"), contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            self.assertEqual(len(model_calls), 8 + 4 * 6)
            for stage, count in {"b1": 360, "b2": 600, "b3": 640, "b4": 680}.items():
                manifest = load_jsonl(root / "manifests" / stage / "manifest.jsonl")
                discovery = load_jsonl(root / "manifests" / stage / "discovery.jsonl")
                self.assertEqual(len(manifest), count)
                self.assertEqual(len(discovery), 120)
                self.assertFalse({r["id"] for r in discovery} & {r["id"] for r in manifest})
                packet = json.loads((root / "packets" / f"{stage}_refine.json").read_text(encoding="utf-8"))
                self.assertEqual(packet["overall"]["processed"], count)
                for group in packet["label_group_evidence"]:
                    for failed in group["failed_trajectories"]:
                        self.assertNotIn("gold_answers", failed)
                    for passed in group["successful_trajectories"]:
                        self.assertIn("gold_answers", passed)
                    if group["curriculum_role"] == "replay":
                        self.assertEqual(group["failed_trajectories"], [])
                        self.assertEqual(group["successful_trajectories"], [])
            ledger_path = root / "reports/skill_success_ledger.json"
            ledger_before = ledger_path.read_bytes()
            ledger = json.loads(ledger_before)
            self.assertEqual(len(ledger["stage_updates"]), 4)
            self.assertEqual(ledger["protected_skill_ids"], ["bridge-entity-search"])
            self.assertTrue((root / "SkillBank_B4_final.md").is_file())
            # A packet rebuilt after interruption must not count the same stage twice.
            b1_ledger = root / "reports/b1_success_ledger.json"
            before = b1_ledger.read_bytes()
            receipt = json.loads((root / "completed/b1_refine_packet.json").read_text(encoding="utf-8"))
            real_run(receipt["request"]["argv"], check=True, capture_output=True)
            self.assertEqual(b1_ledger.read_bytes(), before)
            model_calls.clear()
            with patch.object(sys, "argv", argv + ["--resume"]), patch.object(run_pipeline.subprocess, "run", side_effect=stand_in), patch.object(run_pipeline, "check_retriever"), contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            self.assertEqual(model_calls, [])
            self.assertEqual(ledger_path.read_bytes(), ledger_before)

            candidate = root / "banks/B2.candidate.md"
            candidate.write_text(candidate.read_text(encoding="utf-8") + "\nchanged\n", encoding="utf-8")
            with patch.object(sys, "argv", argv + ["--resume"]), patch.object(run_pipeline, "check_retriever"), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "artifacts changed"):
                    run_pipeline.main()

    def test_dry_run_has_no_side_effects(self):
        with tempfile.TemporaryDirectory(prefix="searchskill-plan-test-") as directory:
            output = Path(directory) / "must-not-exist"
            result = subprocess.run([sys.executable, str(SCRIPTS / "run_pipeline.py"),
                "--output-dir", str(output), "--dry-run", "--gpu-ids", "1,2"],
                capture_output=True, text=True, check=True)
            steps = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            self.assertEqual(sum(s["step"].endswith("_discover") for s in steps), 4)
            self.assertEqual(sum(s["step"].endswith("_refine") for s in steps), 4)
            self.assertEqual({s["gpu"] for s in steps if s["gpu"] is not None}, {"1", "2"})
            self.assertFalse(output.exists())

    def test_duplicate_rollout_rejected(self):
        with tempfile.TemporaryDirectory(prefix="searchskill-record-test-") as directory:
            root = Path(directory)
            write_rows(root / "manifest.jsonl", [{"id": "a"}, {"id": "b"}])
            write_rows(root / "raw.jsonl", [{"id": "a"}, {"id": "a"}])
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                run_pipeline.check_complete(root / "manifest.jsonl", root / "raw.jsonl")


if __name__ == "__main__":
    unittest.main()
