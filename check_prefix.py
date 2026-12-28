"""Exploratory check on the 20 preselected repeat IDs without a shared prefix."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyse import read_run, TAGS, FIVE
from design import items, ROOT, MODELS, RUBRIC, verify_snapshot


def run(tag, weights, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    key, fmt = tag.split("_")
    verify_snapshot(key, weights)
    output.mkdir(parents=True, exist_ok=True)
    name, rev = MODELS[key]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    source = str(weights or name)
    opts = dict(trust_remote_code=False, token=False)
    if not weights:
        opts["revision"] = rev
    tok = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModelForCausalLM.from_pretrained(
        source, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa", **opts
    ).eval()
    if fmt == "int8":
        torch.backends.quantized.engine = "x86"
        torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    ids = [tok.encode(str(i), add_special_tokens=False) for i in FIVE]
    assert all(len(x) == 1 for x in ids)
    file = output / f"{tag}_full.csv"
    if file.exists():
        raise FileExistsError(file)
    with torch.inference_mode(), file.with_suffix(".partial").open("w", newline="") as out:
        wr = csv.writer(out, lineterminator="\n")
        wr.writerow(["id", "mass"] + [f"logit_{d}" for d in FIVE])
        for r in items():
            if r["variant"] != "repeat":
                continue
            x = tok.apply_chat_template([dict(role="user", content=RUBRIC + r["text"])],
                                        tokenize=True, add_generation_prompt=True, return_tensors="pt")
            z = model(x, logits_to_keep=1, use_cache=False).logits[0, -1].double()
            vals = z[[i[0] for i in ids]]
            mass = float((vals.logsumexp(0) - z.logsumexp(0)).exp())
            wr.writerow([r["id"], mass, *vals.tolist()])
    file.with_suffix(".partial").rename(file)


def compare(output):
    summary = {}
    for tag in TAGS:
        main, _ = read_run(output, tag)
        with (output / f"{tag}_full.csv").open() as f:
            full = list(csv.DictReader(f))
        assert [x["id"] for x in full] == [r["id"] for r in items() if r["variant"] == "repeat"]
        ref = np.stack([main[r["id"], "clean"][0] for r in full])
        obs = np.array([[float(r[f"logit_{i}"]) for i in FIVE] for r in full])
        assert np.isfinite(obs).all()
        summary[tag] = dict(n=len(full),
            changed=int((ref.argmax(1) != obs.argmax(1)).sum()),
            counts=np.bincount(obs.argmax(1), minlength=5).tolist(),
            mean_mass_full=float(np.mean([float(r["mass"]) for r in full])),
            mean_mass_cached=float(np.mean([main[r["id"], "clean"][1] for r in full])))
    (output / "prefix_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=[*TAGS, "compare"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun")
    a = parser.parse_args()
    if a.tag == "compare":
        print(compare(a.output))
    else:
        run(a.tag, a.weights, a.output)
