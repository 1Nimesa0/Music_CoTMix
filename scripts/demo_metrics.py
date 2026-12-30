"""Summarize a completed evaluate_demo run without loading any audio or model."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def metrics(rows, labels):
    ok = [r for r in rows if "pred" in r]
    if not ok:
        return {"valid": 0, "errors": len(rows)}
    counts = Counter((r["genre"], r["pred"]) for r in ok)
    matrix = {g: {h: counts[g, h] for h in labels} for g in labels}
    per_class = {}
    f1 = []
    for g in labels:
        tp = counts[g, g]
        actual = sum(matrix[g].values())
        predicted = sum(matrix[h][g] for h in labels)
        if actual:
            f1.append(2 * tp / (actual + predicted))
        per_class[g] = dict(n=actual, correct=tp, predicted=predicted,
                            recall=tp / actual if actual else None)
    correct = sum(r["pred"] == r["genre"] for r in ok)
    top3 = sum(any(x["genre"].lower() == r["genre"] for x in r["top3"]) for r in ok)
    median, p95 = np.percentile([r["ms"] for r in ok], [50, 95])
    gates = {}
    for status in sorted({r["status"] for r in ok}):
        subset = [r for r in ok if r["status"] == status]
        gates[status] = dict(n=len(subset), correct=sum(r["genre"] == r["pred"] for r in subset))
    return dict(valid=len(ok), errors=len(rows) - len(ok), correct=correct,
                top1=correct / len(ok), top3=top3 / len(ok), macro_f1=sum(f1) / len(f1),
                median_ms=round(float(median), 2), p95_ms=round(float(p95), 2),
                gates=gates, per_class=per_class, confusion=matrix)


def paired(before, after):
    def index(rows):
        result = {}
        for r in rows:
            key = r["genre"], r["track"]
            if key in result:
                raise ValueError(f"Ambiguous pair: {key}")
            if "pred" in r:
                result[key] = r["pred"]
        return result

    a, b = index(before), index(after)
    keys = a.keys() & b.keys()
    return dict(pairs=len(keys),
                lost=sum(a[k] == k[0] != b[k] for k in keys),
                gained=sum(a[k] != k[0] == b[k] for k in keys),
                changed=sum(a[k] != b[k] for k in keys))


def summarize(folder):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if not meta.get("completed"):
        raise ValueError("Incomplete run")
    labels = meta["health"]["classes"]
    groups = defaultdict(list)
    with (folder / "predictions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups[row["group"]].append(row)
    results = {g: metrics(rows, labels) for g, rows in groups.items()}
    pairs = {}
    for source, target in (("val", "cafe"), ("val", "street"), ("files", "mic")):
        if source in groups and target in groups:
            pairs[target] = paired(groups[source], groups[target])
    with (folder / "confusion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "true_genre", *labels])
        for group, result in results.items():
            for g, values in result.get("confusion", {}).items():
                writer.writerow([group, g, *values.values()])
    report = dict(groups=results, pairs=pairs, issues=meta["issues"])
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    for name, m in results.items():
        print(name, {k: v for k, v in m.items() if k not in ("confusion", "per_class")})
    print(pairs, ascii(meta["issues"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
