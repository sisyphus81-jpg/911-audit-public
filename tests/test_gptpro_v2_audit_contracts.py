from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(os.environ.get("AUDIT_PACKAGE_ROOT", ""))


def require_package_root() -> Path:
    if not PACKAGE_ROOT or not PACKAGE_ROOT.exists():
        raise unittest.SkipTest("AUDIT_PACKAGE_ROOT is not set to a generated audit package")
    return PACKAGE_ROOT


class AuditPackageContracts(unittest.TestCase):
    def test_dummy_disabled_and_no_future_leakage(self) -> None:
        root = require_package_root()
        audit = json.loads((root / "reports" / "v2" / "dummy_guard_audit_latest.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["status"], "PASS")
        self.assertFalse(audit["checks"]["target_issue_entered_history_dataframe"])
        self.assertFalse(audit["checks"]["prediction_mode_uses_target_issue_as_history"])
        self.assertFalse(audit["checks"]["formal_latest_reports_use_dummy_source"])
        self.assertTrue((root / "data" / "quarantine" / "dlt_clean_20260420_26042_dummy_for_prediction.json").exists())

    def test_layer2_topk_stability_and_monotonic_cost(self) -> None:
        root = require_package_root()
        payload = json.loads((root / "reports" / "v2" / "layer2_recall_cost_curve_latest.json").read_text(encoding="utf-8"))
        levels = [int(row["top_level"]) for row in payload["level_summaries"]]
        self.assertEqual(levels, sorted(levels))
        avg_front5 = [float(row["avg_surviving_front5_count"]) for row in payload["level_summaries"]]
        self.assertEqual(avg_front5, sorted(avg_front5))
        self.assertIn("exact_true_front4_protected_count", payload["level_summaries"][0])
        self.assertIn("truth_front4_present_in_surviving_front5_count", payload["level_summaries"][0])

    def test_soft_reranker_never_all_kills(self) -> None:
        root = require_package_root()
        payload = json.loads((root / "reports" / "v2" / "blocker_ablation_soft_rerank_latest.json").read_text(encoding="utf-8"))
        soft = next(row for row in payload["summaries"] if row["mode"] == "soft_penalty_reranker")
        self.assertEqual(int(soft["all_killed_count"]), 0)
        self.assertTrue(payload["soft_penalty_reranker_contract"]["only_decreases_scores"])
        self.assertFalse(payload["soft_penalty_reranker_contract"]["hard_kill_allowed"])

    def test_manifest_has_no_forbidden_paths_or_duplicates(self) -> None:
        root = require_package_root()
        lines = [
            line.strip()
            for line in (root / "MANIFEST_files.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), len(set(lines)))
        forbidden = ["/.venv/", "/__pycache__/", "/node_modules/", ".env"]
        for line in lines:
            normalized = f"/{line}"
            self.assertFalse(any(item in normalized for item in forbidden), line)

    def test_repeated_sha256_manifest_consistency(self) -> None:
        root = require_package_root()
        manifest = root / "MANIFEST_sha256.txt"
        first = manifest.read_text(encoding="utf-8")
        recomputed = []
        for line in first.splitlines():
            if not line.strip():
                continue
            expected, relative = line.split("  ", 1)
            digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
            self.assertEqual(expected, digest, relative)
            recomputed.append(f"{digest}  {relative}")
        second = "\n".join(recomputed) + "\n"
        self.assertEqual(first, second)

    def test_cpu_gpu_sorting_consistency(self) -> None:
        try:
            import cupy as cp
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"CuPy unavailable: {exc}") from exc
        from scripts.run_candidate_pool_topk_ceiling_review import top_flat_indices
        from scripts.run_right_tail_mainline_v1 import top_flat_indices_gpu

        rng = np.random.default_rng(91120260421)
        scores = rng.normal(size=(512, 66)).astype(np.float32)
        scores[0, 0] = scores[1, 1]
        cpu_indices = top_flat_indices(scores, 200)
        gpu_indices, gpu_scores = top_flat_indices_gpu(cp.asarray(scores), 200)
        self.assertTrue(np.array_equal(cpu_indices, gpu_indices))
        self.assertTrue(np.allclose(scores.ravel()[cpu_indices], gpu_scores))


if __name__ == "__main__":
    unittest.main()
