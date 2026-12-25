"""Fast repository checks. The simulation-specific suite lives in evaluation/."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "tools"))
from contract import PROTOCOL, read_plan, summary
from check_stats import check_stats
from summarize import read


class PublicRelease(unittest.TestCase):
    def test_split(self):
        data = json.loads((ROOT / "configs/train.json").read_text())
        rows = data["files"]
        self.assertEqual([r["source_id"] for r in rows], [*range(40), *range(50, 60)])
        self.assertEqual([r["id"] for r in rows], list(range(50)))
        self.assertEqual(sum(x["bytes"] for x in rows), 13078985090)
        self.assertEqual(len({r["sha256"] for r in rows}), 50)
        meta = json.loads((ROOT / "configs/episodes.json").read_text())
        self.assertEqual(len({r["source_seed"] for r in meta.values()}), 50)
        self.assertEqual(sum(x["frames"] for x in meta.values()), 9647)
        tactile = json.loads((ROOT / "configs/tactile.json").read_text())
        self.assertEqual(tactile["sources"], [r["sha256"] for r in rows])
        self.assertEqual(tactile["frames"], 9647)

    def test_norm(self):
        ref = ROOT / "configs/norm_stats.json"
        doc = json.loads(ref.read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "stats.json"
            doc["metadata"]["episodes"][0]["mtime_ns"] = 42
            path.write_text(json.dumps(doc))
            check_stats(ref, path)
            doc["metadata"]["episodes"][0]["sha256"] = "0" * 64
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                check_stats(ref, path)

    def test_no_partial_score(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            result = summary([1, 2], [dict(outcome="success"), dict(outcome="error")])
            (out / "eval.json").write_text(json.dumps(result))
            self.assertIsNone(read(out)["success_rate"])
            result = summary([1, 2], [dict(outcome="success"), dict(outcome="timeout")])
            (out / "eval.json").write_text(json.dumps(result))
            self.assertEqual(read(out)["success_rate"], 0.5)

    def test_plan_binding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            w = "a" * 64
            obj = dict(protocol=PROTOCOL, checkpoint_sha256=w, seeds=[80001, 80002], fm_seed=37)
            path.write_text(json.dumps(obj))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(read_plan(path, digest, w), obj)
            with self.assertRaises(ValueError):
                read_plan(path, digest, "b" * 64)
            path.write_text(json.dumps(obj) + " ")
            with self.assertRaises(ValueError):
                read_plan(path, digest, w)


if __name__ == "__main__":
    unittest.main()
