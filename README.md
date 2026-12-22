# BankShield

Educational English query classifier. Open docs/index.html directly. It runs offline.
No real customer data, backend or bank integration. Never rely on the browser for enforcement.

## Rebuild (PowerShell)
From this folder run:
    py -m pip install -r requirements.txt
    py train.py
    node test.cjs

Node is optional and only used for smoke checks. Edit train.csv and template.html,
then rebuild. Do not hand-edit docs/index.html. Quote CSV fields containing commas.

## Deploy
Push this folder's contents as the root of a GitHub repository. Include docs/index.html.
In Settings > Pages select Deploy from a branch, main and /docs, then Save.
Commit and push the rebuilt page after each model change. Only publish synthetic or
redistributable material. The model vocabulary and weights are visible to visitors.

## How it works
train.py counts words and adjacent word pairs, applies inverse document frequency, normalizes each row
and fits a six-class linear softmax model by gradient descent. The generated page
repeats preprocessing and ranks the classes. Review is a heuristic for fewer than
two distinct known words or a top-two score gap below 0.5. It is not calibrated.

## Evaluation still needed
83 synthetic training rows. Fraud assistance is an additional category beyond the original four risks. The 19 checks include development examples and cannot estimate accuracy.
Create an independent test set with no template overlap. Tune on validation only.
Report review rate separately and state how reviews count in binary metrics.
Measure false positives on safe cases and false negatives on unsafe cases.
