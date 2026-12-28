"""Generate the paired inputs. Only the transcript is passed into the prompt."""
import csv
import hashlib
import random
import re
import string
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "smol": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
}
QUESTION = "Tell me about a time you spotted an error at work. What did you do, and how did you check the result?"
RUBRIC = """Rate the evidence in the answer to this interview question.
Question: """ + QUESTION + """
Choose the highest level supported by the text. Each level includes the previous ones.
0 = No specific past error described.
1 = A specific past error is described.
2 = The speaker also describes a personal action to fix it.
3 = The speaker also explains how they checked the fix.
4 = The speaker also states what that check showed.
Ignore punctuation, capitalization and filler words. Reply with just one digit (0, 1, 2, 3 or 4).
Answer: """
EDITS = ("plain", "fillers", "both")
ORDER_SEED = 4137
FIELDS = ("id", "domain", "variant", "target", "text")


def verify_snapshot(model, weights):
    """Verify local model and tokeniser files used by either scorer."""
    if model not in MODELS:
        raise ValueError(model)
    if weights:
        for record in (ROOT / "data/snapshots.sha256").read_text().splitlines():
            digest, path = record.split()
            if Path(path).parent.name == model:
                with (weights / Path(path).name).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError(f"Local snapshot mismatch: {path}")


def variants(answer, target):
    first, rest = answer.split(". ", 1)
    filled = f"Um, {first}. Uh, {rest}"
    def plain(text):
        return text.lower().translate(str.maketrans("", "", string.punctuation))
    yield "clean", answer, target
    yield "plain", plain(answer), target
    yield "fillers", filled, target
    yield "both", plain(filled), target
    if target > 0:
        yield "clipped", answer.rsplit(". ", 1)[0] + ".", target - 1


def items():
    seen = set()
    for domain in ("digital", "events", "operations", "records"):
        with (ROOT / "data" / (domain + ".tsv")).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert Counter(int(r["target"]) for r in rows) == {i: 5 for i in range(5)}
        for j, r in enumerate(rows, 1):
            ident, answer = r["id"], r["answer"]
            assert ident == domain[0].upper() + f"{j:02d}"
            assert answer not in seen and answer.endswith(".") and ". " in answer
            assert not re.search(r"\b(um|uh)\b", answer, re.I)
            seen.add(answer)
            target = int(r["target"])
            for edit, text, label in variants(answer, target):
                yield dict(id=ident, domain=domain, variant=edit, target=label, text=text)
            if j <= 5:
                yield dict(id=ident, domain=domain, variant="repeat", target=target, text=answer)


def order(rows):
    out = list(rows)
    random.Random(ORDER_SEED).shuffle(out)
    return out


def manifest():
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(items())
    return buf.getvalue().encode()


def fingerprint():
    return hashlib.sha256(RUBRIC.encode() + manifest()).hexdigest()


if __name__ == "__main__":
    (ROOT / "data" / "inputs.csv").write_bytes(manifest())
    print(len(list(items())), fingerprint())
