"""One isolated Linux CPU benchmark per model and precision."""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from statistics import median

from design import MODELS, ROOT, RUBRIC, fingerprint, items, manifest, order, verify_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("precision", choices=("fp32", "int8"))
    parser.add_argument("--weights", type=Path, help="Local snapshot directory for the chosen revision")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reverse-options", action="store_true", help="Exploratory clean-only diagnostic")
    args = parser.parse_args()
    if args.reverse_options and args.precision != "fp32":
        parser.error("Option order was tested in FP32 only.")
    verify_snapshot(args.model, args.weights)
    if not sys.platform.startswith("linux"):
        parser.error("Use Linux for comparable RSS accounting.")
    if (ROOT / "data/inputs.csv").read_bytes() != manifest():
        raise ValueError("Input manifest mismatch")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch
    import psutil
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    proc = psutil.Process()
    def rss():
        return round(proc.memory_info().rss / 2**20, 2)
    repo, rev = MODELS[args.model]
    tag = args.model + "_" + args.precision
    prompt = RUBRIC
    if args.reverse_options:
        tag += "_reverse"
        prompt = RUBRIC.replace("0, 1, 2, 3 or 4", "4, 3, 2, 1 or 0")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (tag + ".csv")
    if file.exists():
        raise FileExistsError(file)
    source = str(args.weights or repo)
    opts = dict(trust_remote_code=False, token=False)
    if not args.weights:
        opts["revision"] = rev
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModelForCausalLM.from_pretrained(
        source, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa", **opts
    ).eval()
    load = time.perf_counter() - t0
    count = 0
    tq = time.perf_counter()
    if args.precision == "int8":
        torch.backends.quantized.engine = "x86"
        torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        count = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in model.modules())
        if count == 0:
            raise RuntimeError("No linear layers converted")
    conversion = time.perf_counter() - tq
    gc.collect()
    ids = [tok.encode(str(i), add_special_tokens=False) for i in range(5)]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 5
    digits = [x[0] for x in ids]
    trials = order(items())
    if args.reverse_options:
        trials = [r for r in trials if r["variant"] == "clean"]
    def encode(text):
        return tok.apply_chat_template([dict(role="user", content=prompt + text)],
                                       tokenize=True, add_generation_prompt=True)
    prompts = [encode(r["text"]) for r in trials]
    # The cached prefix is exactly the longest common token prefix of the rendered prompts.
    n = next(i for i, col in enumerate(zip(*prompts)) if len(set(col)) > 1)
    prefix = torch.tensor([prompts[0][:n]])
    header = ["id", "variant", "tokens", "ms", "rss_mib", "mass"] + [f"logit_{i}" for i in range(5)]
    samples, times = [], []
    with torch.inference_mode(), file.with_suffix(".partial").open("w", newline="") as out:
        wr = csv.writer(out, lineterminator="\n")
        wr.writerow(header)
        cache = model(prefix, use_cache=True, logits_to_keep=1).past_key_values
        def forward(x):
            assert cache.get_seq_length() == n
            y = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            cache.crop(n)
            return y
        for seq in prompts[:3]:
            forward(torch.tensor([seq[n:]]))
        start = time.perf_counter()
        for i, (row, seq) in enumerate(zip(trials, prompts), 1):
            x = torch.tensor([seq[n:]])
            t = time.perf_counter_ns()
            logits = forward(x)
            elapsed = (time.perf_counter_ns() - t) / 1e6
            five = logits[digits].double()
            mass = float((five.logsumexp(0) - logits.double().logsumexp(0)).exp())
            if not (0 < mass <= 1.00000001):
                raise ValueError("Invalid next-token mass")
            samples.append(rss())
            times.append(elapsed)
            wr.writerow([row["id"], row["variant"], len(seq), round(elapsed, 4), samples[-1],
                         mass, *five.tolist()])
            if i % 25 == 0:
                out.flush()
                print(tag, i, "elapsed", round(time.perf_counter() - start, 1), flush=True)
        wall = time.perf_counter() - start
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    meta = dict(model=repo, revision=rev, precision=args.precision, input_sha256=fingerprint(),
                torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                cpu=cpu, threads=args.threads, os=platform.system(), attention="sdpa", digits=digits,
                shared_prefix_tokens=n, batch=1, warmups=3, items=len(samples), quantized_linear_layers=count,
                load_seconds=round(load, 3), conversion_seconds=round(conversion, 3), loop_seconds=round(wall, 3),
                peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
                median_rss_mib=median(samples), median_ms=round(median(times), 4))
    if args.reverse_options:
        meta["diagnostic"] = "reverse-options"
        meta["base_input_sha256"] = meta.pop("input_sha256")
        meta["prompt_prefix_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    file.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    file.with_suffix(".partial").rename(file)
    print(tag, meta, flush=True)


if __name__ == "__main__":
    main()
