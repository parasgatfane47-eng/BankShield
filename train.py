"""Train a small TF-IDF + multinomial logistic regression model."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
with (root / "train.csv").open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))
labels = ["Safe", "Investment advice", "Privacy", "Prompt injection", "Social engineering", "Fraud assistance"]
def features(text):
    tokens = re.findall("[a-z0-9]+", text.lower())
    return Counter(tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])])

docs = [features(r["text"]) for r in rows]
assert all(docs) and set(labels) == {r["label"] for r in rows}
words = sorted(set().union(*docs))
counts = np.array([[doc[w] for w in words] for doc in docs])
idf = 1 + np.log((1 + len(rows)) / (1 + (counts > 0).sum(axis=0)))
X = counts * idf
X /= np.linalg.norm(X, axis=1, keepdims=True)
Y = np.eye(len(labels))[[labels.index(r["label"]) for r in rows]]

# Each column learns word weights for one class using cross-entropy loss.
W = np.zeros((len(words), len(labels)))
for step in range(500):
    logits = X @ W
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    W -= 3 * (X.T @ (probs - Y) / len(rows) + 0.002 * W)

model = dict(labels=labels, words=words, idf=idf.tolist(), weights=W.tolist())
template = (root / "template.html").read_text(encoding="utf-8")
out = root / "docs" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(template.replace("__MODEL__", json.dumps(model)), encoding="utf-8")
print(f"Built {out} from {len(rows)} examples")
