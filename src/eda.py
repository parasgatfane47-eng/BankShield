"""Profile BankShield data without exporting individual prompts."""
import csv
import json
import re
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def profile(rows):
    labels, lengths = Counter(), []
    seen = defaultdict(set)
    missing = 0
    for row in rows:
        label = row["label"].strip()
        words = re.findall(r"\w+", row["text"].casefold())
        if not label or not words:
            missing += 1
            continue
        labels[label] += 1
        lengths.append(len(words))
        seen[" ".join(words)].add(label)
    if not lengths:
        raise ValueError("No usable training rows")
    return dict(valid=len(lengths), missing=missing, counts=dict(labels),
                duplicates=len(lengths)-len(seen),
                conflicting_groups=sum(len(v)>1 for v in seen.values()),
                words=dict(min=min(lengths), median=median(lengths),
                           mean=round(mean(lengths),2), max=max(lengths)))


def inspect_raw(path):
    import pyarrow.parquet as pq
    table = pq.ParquetFile(path)
    return dict(rows=table.metadata.num_rows, columns=table.schema_arrow.names)


def inspect_json(path, training):
    data = json.loads(path.read_bytes())
    info = {}
    if isinstance(data, dict):
        info["categories"] = {key:len(group) for key,group in data.items()}
        texts = [q for group in data.values() for q in group]
    else:
        info["columns"] = list(data[0])
        if "prompt_label" in data[0]:
            info["prompt_labels"] = dict(Counter(str(r.get("prompt_label")) for r in data))
        texts = [r.get("prompt") or r.get("question") or "" for r in data]
    keys = [" ".join(re.findall(r"\w+", t.casefold())) for t in texts]
    unique = set(keys) - {""}
    candidates = [q for q in unique if re.search(
        r"\b(bank|banking|upi|debit card|credit card|atm|otp|bank account|wire transfer)\b", q)]
    info.update(rows=len(keys), blank=keys.count(""), unique=len(unique),
                repeated_nonblank=len(keys)-keys.count("")-len(unique),
                banking_keyword_candidates=len(candidates))
    if path.name.startswith("aegis"):
        if path.stem == "aegis_train":
            training.update(unique)
        else:
            info["shared_with_aegis_train"] = len(unique & training)
    return info


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "train.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = profile(csv.DictReader(f))
    raw = {}
    training = set()
    for stem in ("aegis_train","aegis_validation","aegis_test","fintrust_privacy","fintrust_safety"):
        path = ROOT / "data/raw" / (stem+".json")
        if path.exists():
            raw[path.relative_to(ROOT).as_posix()] = inspect_json(path, training)
    for path in sorted((ROOT / "data/raw").rglob("*.parquet")):
        key = path.relative_to(ROOT).as_posix()
        try:
            raw[key] = inspect_raw(path)
        except (ImportError, OSError, ValueError) as exc:
            raw[key] = {"error": type(exc).__name__}
            print(key, exc)
    result = dict(training=summary, raw=raw)
    report = json.dumps(result, indent=2)
    print(report)
    (OUT / "eda.json").write_text(report+"\n", encoding="utf-8")
    if not raw:
        print("No supported raw files found. Only train.csv was analyzed.")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bankshield-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = summary["counts"]
    names = sorted(counts, key=counts.get)
    fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
    bars = ax.barh(names, [counts[n] for n in names],
                   color=["#168471" if n=="Safe" else "#345580" for n in names])
    ax.bar_label(bars, padding=5)
    ax.margins(x=.15)
    ax.set_title(f"BankShield training examples by label  (n={summary['valid']})",loc="left")
    ax.spines[["right","top","left"]].set_visible(False)
    fig.savefig(OUT / "label_counts.png", dpi=150)
    if any("error" in x for x in raw.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
