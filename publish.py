"""Build the self-contained HTML and the GitHub overview from archived results."""
import csv
import json
from html import escape
from pathlib import Path
from design import items, ROOT, RUBRIC, QUESTION

OUT = ROOT / "results"


def overview(runs):
    ink, gray, teal, red = "#172e37", "#47616a", "#12766d", "#8b2a46"
    labels = [("Answer key", [20] * 5, gray),
              ("SmolLM2 360M", runs["smol_fp32"]["conditions"]["clean"]["counts"], red),
              ("Qwen2.5 0.5B", runs["qwen_fp32"]["conditions"]["clean"]["counts"], teal)]
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="445" viewBox="0 0 1000 445" role="img">',
             '<title>Scores for 100 clean transcripts</title>',
             '<rect width="1000" height="445" fill="#f8f6f0" rx="14"/>']
    def text(x, y, value, size=17, fill=ink, face="Arial, sans-serif", weight=400, anchor="start"):
        chart.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{face}" '
                     f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(str(value))}</text>')
    text(32, 52, "One hundred answers, five possible scores", 34, ink, "Georgia, serif")
    text(33, 85, "The key uses all five scores equally. Qwen gave every answer a three. Both models ran in FP32.", 18, gray)
    for i, (name, counts, colour) in enumerate(labels):
        x0 = 34 + i * 326
        text(x0, 139, name, 21, colour, weight=600)
        for k, count in enumerate(counts):
            x = x0 + k*56
            h = count*1.65
            if count:
                chart.append(f'<rect x="{x}" y="{351-h:.2f}" width="43" height="{h:.2f}" fill="{colour}" rx="2"/>')
            text(x+21, 341-h, count, 18, colour if count else "#748488", weight=600, anchor="middle")
            text(x+21, 378, k, 17, ink, anchor="middle")
        chart.append(f'<path d="M{x0} 352 h267" stroke="#99a9a8"/>')
    text(33, 420, "0   General answer", 17, gray)
    text(969, 420, "4   What went wrong, the fix, the check and its result", 17, gray, anchor="end")
    chart.append('</svg>')
    return '\n'.join(chart) + '\n'


def build():
    info = json.loads((OUT / "summary.json").read_text())
    extra = json.loads((OUT / "option_order.json").read_text())
    runs = info["runs"]
    rows = {}
    for trial in items():
        if trial["variant"] == "repeat":
            continue
        row = rows.setdefault(trial["id"], dict(domain=trial["domain"], target=trial["target"],
                                                text={}, scores={}))
        row["text"][trial["variant"]] = trial["text"]
    with (OUT / "scores.csv").open() as f:
        for score in csv.DictReader(f):
            if score["variant"] == "repeat":
                continue
            group = rows[score["id"]]["scores"].setdefault(score["run"], {})
            group[score["variant"]] = [int(score["digit"]), float(score["mean_digit"]), float(score["digit_mass"])]
    def count(tag, digit):
        return runs[f"{tag}_fp32"]["conditions"]["clean"]["counts"][digit]

    finding = (f"In full precision, SmolLM2 gave {count('smol', 4)} of the 100 original answers a four. "
               f"Qwen gave all {count('qwen', 3)} a three. "
               "A score that hardly ever changes can look wonderfully consistent, even when it tells us very little.")
    data = dict(runs=runs, extra=extra, question=QUESTION, rubric=RUBRIC, rows=rows, finding=finding)
    template = (ROOT / "view/report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (ROOT / "report.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    (OUT / "scores.svg").write_text(overview(runs), encoding="utf-8")


if __name__ == "__main__":
    build()
