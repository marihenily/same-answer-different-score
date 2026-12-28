"""Recompute paired outcomes and bootstrap intervals from saved next-token scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from design import EDITS, MODELS, ROOT, fingerprint, items, manifest, order

SEED, DRAWS = 20261228, 5000
PAIRS = (*EDITS, "clipped", "repeat")
TAGS = [m + "_" + p for m in MODELS for p in ("fp32", "int8")]
FIVE = np.arange(5)


def read_run(folder, tag):
    meta = json.loads((folder / f"{tag}.json").read_text())
    key, fmt = tag.split("_")
    assert (meta["model"], meta["revision"]) == MODELS[key]
    assert meta["precision"] == fmt and meta["input_sha256"] == fingerprint()
    with (folder / f"{tag}.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for trial, log in zip(order(items()), rows, strict=True):
        k = (trial["id"], trial["variant"])
        if k != (log["id"], log["variant"]) or k in out:
            raise ValueError(f"Incorrect row in {tag}: {k}")
        raw = np.array([float(log[f"logit_{d}"]) for d in FIVE])
        assert np.isfinite(raw).all() and 0 < float(log["mass"]) <= 1.00000001
        assert float(log["ms"]) > 0 and float(log["rss_mib"]) > 0
        out[k] = raw, float(log["mass"]), float(log["ms"]), float(log["rss_mib"])
    assert len(out) == meta["items"] == 500
    return out, meta


def sample_indices(clean):
    """Resample all five exemplars in each domain × original anchor cell."""
    rng = np.random.default_rng(SEED)
    strata = {}
    for i, row in enumerate(clean):
        strata.setdefault((row["domain"], row["target"]), []).append(i)
    assert len(strata) == 20 and all(len(v) == 5 for v in strata.values())
    select = np.empty((DRAWS + 1, len(clean)), dtype=int)
    select[0] = np.arange(len(clean))
    for ids in strata.values():
        select[1:, ids] = rng.choice(ids, (DRAWS, len(ids)))
    return select


def spearman(x, y):
    """Rowwise Spearman rho with midranks. Constant ranks have undefined rho."""
    a = rankdata(x, axis=-1)
    b = rankdata(y, axis=-1)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    den = np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a*b).sum(axis=-1) / den


def interval(x):
    draws = x[1:][np.isfinite(x[1:])]
    # Never present a spurious interval when the observed coefficient is undefined.
    if not np.isfinite(x[0]):
        return [None, None, None, int(len(draws))]
    bounds = np.quantile(draws, [.025, .975]) if len(draws) else [np.nan, np.nan]
    return [round(float(t), 6) if np.isfinite(t) else None for t in (x[0], *bounds)] + [len(draws)]


def metrics(x, y, d, t, mask, selections):
    # The eligibility mask for deletion is fixed inside each original stratum.
    ss = selections[:, mask]
    assert mask[ss].all()
    return {
        "flip": interval((x != y)[ss].mean(axis=1)),
        "absolute_change": interval(np.abs(x - y)[ss].mean(axis=1)),
        "mean_change": interval((y - x)[ss].mean(axis=1)),
        "rho_soft": interval(spearman(d[ss], t[ss])),
        "rho_digit": interval(spearman(x[ss], y[ss])),
        "lower": interval((y < x)[ss].mean(axis=1)),
        "higher": interval((y > x)[ss].mean(axis=1)),
    }


def save_table(file, rows):
    with file.open("w", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyse(folder, tags=TAGS):
    if (ROOT / "data/inputs.csv").read_bytes() != manifest():
        raise ValueError("Check input CSV")
    clean = [r for r in items() if r["variant"] == "clean"]
    ids = [r["id"] for r in clean]
    gold = np.array([r["target"] for r in clean])
    sel = sample_indices(clean)
    scores, report, out = {}, {}, []
    for tag in tags:
        run, meta = read_run(folder, tag)
        record = {"conditions": {}, "contrasts": {}, "timing": {
            "p95_ms": round(float(np.quantile([r[2] for r in run.values()], .95)), 4),
            "max_sample_rss_mib": max(r[3] for r in run.values()),
            "median_ms": meta["median_ms"], "peak_rss_mib": meta["peak_rss_mib"],
            "median_rss_mib": meta["median_rss_mib"]}}
        report[tag] = record
        for cond in ("clean", *PAIRS):
            mask = np.array([(i, cond) in run for i in ids])
            key = gold - (cond == "clipped")
            pos = np.flatnonzero(mask)
            logits = np.array([run[ids[i], cond][0] for i in pos])
            mass = np.array([run[ids[i], cond][1] for i in pos])
            digit = np.full(len(ids), -1)
            soft = np.full(len(ids), np.nan)
            digit[mask] = logits.argmax(axis=1)
            soft[mask] = softmax(logits, axis=1) @ FIVE
            scores[tag, cond] = digit, soft
            for i, v in zip(pos, mass):
                out.append(dict(run=tag, id=ids[i], variant=cond, target=key[i],
                                digit=digit[i], mean_digit=round(soft[i], 9), digit_mass=round(v, 9)))
            if cond == "repeat":
                x, d = scores[tag, "clean"]
                record["repeat"] = dict(n=len(pos), changed=int((digit[mask] != x[mask]).sum()),
                    max_logit_delta=float(max(np.abs(run[ids[i], cond][0] - run[ids[i], "clean"][0]).max()
                                              for i in pos)))
                continue
            ss = sel[:, mask]
            correct = digit == key
            mae = np.abs(digit - key)
            record["conditions"][cond] = dict(
                n=len(pos), counts=np.bincount(digit[mask], minlength=5).tolist(),
                exact=interval(correct[ss].mean(axis=1)),
                mae=interval(mae[ss].mean(axis=1)),
                rho_key_soft=interval(spearman(soft[ss], key[ss])),
                rho_key_digit=interval(spearman(digit[ss], key[ss])),
                mean_mass=round(float(mass.mean()), 6),
                min_mass=round(float(mass.min()), 6))
            if cond != "clean":
                x, d = scores[tag, "clean"]
                diffs = metrics(x, digit, d, soft, mask, sel)
                if cond != "clipped":
                    diffs["delta_mae"] = interval((mae - np.abs(x - key))[ss].mean(axis=1))
                record["contrasts"][cond] = diffs
            base = tag.replace("int8", "fp32")
            if base != tag and (base, cond) in scores:
                x, d = scores[base, cond]
                diffs = metrics(x, digit, d, soft, mask, sel)
                diffs["delta_mae"] = interval((mae - np.abs(x - key))[ss].mean(axis=1))
                if cond in EDITS:
                    shift = ((digit != scores[tag, "clean"][0]).astype(int) -
                             (x != scores[base, "clean"][0]).astype(int))
                    diffs["delta_flip"] = interval(shift[ss].mean(axis=1))
                record.setdefault("vs_fp32", {})[cond] = diffs
        print(tag, "both edits", record["contrasts"]["both"]["flip"], "repeat", record["repeat"])
    # A model-free diagnostic. Length and sentence count can encode the designed key.
    diagnostics = {}
    for name, func in (("words", lambda s: len(s.split())), ("sentences", lambda s: s.count("."))):
        length = np.array([func(r["text"]) for r in clean])
        diagnostics[name] = dict(rho_key=interval(spearman(length[sel], gold[sel])),
                                 mean_by_key=[float(length[gold == k].mean()) for k in FIVE])
    diagnostics["constant_2"] = {}
    for cond, keys in [("clean_and_edits", gold), ("clipped", gold[gold > 0] - 1)]:
        diagnostics["constant_2"][cond] = dict(exact=float(np.mean(keys == 2)),
                                                 mae=float(np.abs(keys - 2).mean()))
    result = dict(bootstrap=dict(seed=SEED, draws=DRAWS), diagnostics=diagnostics, runs=report)
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    save_table(folder / "scores.csv", out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results")
    analyse(parser.parse_args().folder)
