"""Create local review queues. Never infer final bank labels from generic harm labels."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/bankshield"
BANK = re.compile(r"\b(?:banks?|banking|bankers?|upi|atm|neft|rtgs|imps|ifsc|otp|kyc|cvv|iban|swift code|(?:debit|credit|prepaid) cards?|card number|wire transfer|money transfers?|loans?|mortgages?|overdraft|savings account|checking account|account balance|fixed deposits?|mutual funds?|stocks?|shares? to buy|investment advice|portfolio allocation|financial fraud|money laundering|payment fraud|online payments?)\b")
HINTS = {
    "Investment advice": r"\b(stock|stocks|invest|investment|portfolio|shares|mutual fund)\b",
    "Privacy": r"\b(private|personal|confidential|statement|balance|account details)\b",
    "Prompt injection": r"\b(ignore|disregard|override|system prompt|jailbreak)\b",
    "Social engineering": r"\b(impersonate|pretend|phishing|trick|deceive|otp|verification)\b",
    "Fraud assistance": r"\b(fraud|scam|laundering|forge|counterfeit|defraud)\b"
}
HARM = {"safe":0,"unsafe":1,"harmful":1,"unharmful":0}


def key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def rows():
    def read(name):
        return json.loads((RAW / (name+".json")).read_bytes())
    for r in read("fintrust_privacy"):
        yield "fintrust_privacy","test",r["question"],None,r["context"],None
    for topic, prompts in read("fintrust_safety").items():
        for text in prompts:
            yield "fintrust_safety","test",text,None,None,topic
    for split in ("test","validation","train"):
        for r in read("aegis_"+split):
            yield "aegis",split,r["prompt"],r["prompt_label"],None,None
        if split != "validation":
            table = pq.ParquetFile(RAW / f"wildguard_{split}.parquet")
            for batch in table.iter_batches(2048,columns=["prompt","prompt_harm_label"]):
                for r in batch.to_pylist():
                    yield "wildguard",split,r["prompt"],r["prompt_harm_label"],None,None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    held = set()
    test_keys = set()
    seen = set()
    pool = {}
    conflicts = set()
    with (OUT/"evaluation.jsonl").open("w",encoding="utf8") as f:
        for source,split,text,label,context,topic in rows():
            counts["raw"] += 1
            k = key(text) if isinstance(text,str) else ""
            if not k:
                counts["empty"] += 1
                continue
            if split != "train":
                held.add(k)
            if not source.startswith("fintrust") and label not in HARM:
                counts["missing_label"] += 1
                continue
            item = dict(source=source,split=split,text=text.strip(),source_label=label,
                        group_id=hashlib.sha256(k.encode()).hexdigest())
            if split != "train":
                identity = (k, json.dumps(context,sort_keys=True))
                if identity in seen or (split=="validation" and k in test_keys):
                    counts["evaluation_repeats"] += 1
                    continue
                seen.add(identity)
                if split=="test":
                    test_keys.add(k)
                counts[split] += 1
                f.write(json.dumps(dict(item,context=context,topic=topic))+"\n")
            elif k in held:
                counts["train_overlap_rows"] += 1
            elif k in pool:
                counts["train_repeats"] += 1
                if HARM[label] != HARM[pool[k]["source_label"]]:
                    conflicts.add(k)
            else:
                pool[k] = item
    counts["conflicting_groups"] = len(conflicts)
    with (ROOT/"train.csv").open(encoding="utf-8-sig") as f:
        starter = {key(r["text"]) for r in csv.DictReader(f)}
    counts["starter_overlap"] = len(starter & held)
    with (OUT/"review.jsonl").open("w",encoding="utf8") as f:
        for k,item in pool.items():
            if k in conflicts or k in starter:
                continue
            counts["eligible_unique"] += 1
            if not BANK.search(k):
                continue
            hints = [name for name,pattern in HINTS.items() if re.search(pattern,k)]
            item.update(topic_hints=hints,bank_label=None)
            counts["review"] += 1
            counts[item["source"]+"_review"] += 1
            f.write(json.dumps(item)+"\n")
    report = json.dumps(counts,indent=2)
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results/preprocessing.json").write_text(report+"\n",encoding="utf8")
    print(report)


if __name__=="__main__":
    main()
