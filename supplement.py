"""Exploratory prompt check. Run after the main study, with clean answers only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from analyse import FIVE, ROOT, MODELS, interval, items, order, read_run, sample_indices
from design import RUBRIC, fingerprint


def check(folder):
    clean = [r for r in items() if r["variant"] == "clean"]
    sel = sample_indices(clean)
    key = np.array([r["target"] for r in clean])
    result = {}
    for model in MODELS:
        base = model + "_fp32"
        run, meta = read_run(folder, base)
        extra = json.loads((folder / (base + "_reverse.json")).read_text())
        prompt = RUBRIC.replace("0, 1, 2, 3 or 4", "4, 3, 2, 1 or 0")
        assert extra["prompt_prefix_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        assert extra["base_input_sha256"] == fingerprint()
        assert extra["revision"] == meta["revision"] and extra["items"] == 100
        with (folder / (base + "_reverse.csv")).open() as f:
            data = list(csv.DictReader(f))
        assert [x["id"] for x in data] == [r["id"] for r in order(items()) if r["variant"] == "clean"]
        index = {x["id"]: x for x in data}
        a = np.array([run[r["id"], "clean"][0].argmax() for r in clean])
        b = np.array([[float(index[r["id"]][f"logit_{d}"]) for d in FIVE] for r in clean])
        assert np.isfinite(b).all()
        b = b.argmax(axis=1)
        result[model] = dict(counts=np.bincount(b, minlength=5).tolist(),
                             changed=interval((a != b)[sel].mean(axis=1)),
                             exact=interval((key == b)[sel].mean(axis=1)),
                             mae=interval(abs(b - key)[sel].mean(axis=1)))
    (folder / "option_order.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results")
    print(check(parser.parse_args().folder))
