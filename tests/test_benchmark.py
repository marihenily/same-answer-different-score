import csv
import json
import unittest
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from analyse import TAGS, interval, read_run, sample_indices, spearman
from pathlib import Path
from design import ROOT, fingerprint, items, manifest, variants


class DesignTests(unittest.TestCase):
    def test_locked_manifest(self):
        self.assertEqual(fingerprint(), "0e48417a131022eb5d08559191590b770c4755ab2c5ffc9a511e0a589c1c2352")
        self.assertEqual(manifest(), (ROOT / "data/inputs.csv").read_bytes())
        rows = list(items())
        self.assertEqual(Counter(r["variant"] for r in rows),
                         dict(clean=100, plain=100, fillers=100, both=100, clipped=80, repeat=20))
        self.assertEqual(len({(r["id"], r["variant"]) for r in rows}), 500)

    def test_preservation_and_omission(self):
        for r in items():
            if r["variant"] != "clean":
                continue
            edits = {e: (t, y) for e, t, y in variants(r["text"], r["target"])}
            plain, both = edits["plain"][0], edits["both"][0]
            self.assertEqual(plain, " ".join(w for w in both.split() if w not in {"um", "uh"}))
            for k in ("plain", "fillers", "both"):
                self.assertEqual(edits[k][1], r["target"])
            if r["target"]:
                clipped, key = edits["clipped"]
                self.assertTrue(r["text"].startswith(clipped + " "))
                self.assertEqual(key, r["target"] - 1)
            else:
                self.assertNotIn("clipped", edits)

    def test_pairing(self):
        clean = [r for r in items() if r["variant"] == "clean"]
        index = sample_indices(clean)
        groups = np.array([r["domain"] + str(r["target"]) for r in clean])
        self.assertTrue((groups[index] == groups).all())
        self.assertTrue((index[0] == np.arange(100)).all())
        self.assertTrue((index[1] != index[0]).any())

    def test_midranks(self):
        x, y = [2, 1, 1, 4], [3, 5, 1, 2]
        self.assertAlmostEqual(spearman(np.array(x), np.array(y)), spearmanr(x, y).statistic)
        self.assertTrue(np.isnan(spearman(np.ones(4), np.array(y))))
        self.assertEqual(interval(np.array([np.nan, np.nan])), [None, None, None, 0])


@unittest.skipUnless((ROOT / "results/scores.csv").exists(), "archived run required")
class ResultTests(unittest.TestCase):
    def test_logged_outputs(self):
        root = ROOT / "results"
        report = json.loads((root / "summary.json").read_text())["runs"]
        with (root / "scores.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 2000)
        for tag in TAGS:
            raw, meta = read_run(root, tag)
            scores = {(r["id"], r["variant"]): r for r in data if r["run"] == tag}
            self.assertEqual(set(raw), set(scores))
            for k, (logits, mass, _, _) in raw.items():
                self.assertEqual(np.argmax(logits), int(scores[k]["digit"]))
                self.assertAlmostEqual(float(scores[k]["digit_mass"]), mass)
                w = np.exp(logits - max(logits))
                self.assertAlmostEqual(np.average(range(5), weights=w), float(scores[k]["mean_digit"]))
            self.assertEqual(meta["quantized_linear_layers"] > 0, tag.endswith("int8"))
            for edit in ["both", "fillers", "plain", "clipped"]:
                changes = [r["digit"] != scores[i, "clean"]["digit"]
                           for (i, v), r in scores.items() if v == edit]
                self.assertAlmostEqual(np.mean(changes), report[tag]["contrasts"][edit]["flip"][0])
            self.assertEqual(sum(report[tag]["conditions"]["clean"]["counts"]), 100)

@unittest.skipUnless((ROOT / "results/prefix_check.json").exists(), "additional runs required")
class SupplementTests(unittest.TestCase):
    def test_supplement(self):
        from check_prefix import compare
        from supplement import check
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for ext in ["csv", "json"]:
                for path in (ROOT / "results").glob("*." + ext):
                    shutil.copyfile(path, out / path.name)
            for filename, func in (("option_order.json", check), ("prefix_check.json", compare)):
                expected = json.loads((out / filename).read_text())
                self.assertEqual(expected, func(out))
