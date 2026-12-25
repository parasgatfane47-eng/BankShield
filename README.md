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

## ML setup and exploratory analysis

Run from the repository root in PowerShell. Use an existing .venv or create one
with py -m venv .venv. The static demo only needs requirements.txt.

    .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
    .\.venv\Scripts\python.exe src/download_datasets.py
    .\.venv\Scripts\python.exe src/eda.py

The default download includes NVIDIA Aegis 2.0 train, validation and test
and separate FinTrust privacy and plain-question safety files. Keep these
FinTrust subsets for evaluation. Existing files are skipped. Raw files stay local.
No training data or model weights are changed by either command.

Optional WildGuardMix requires accepting access conditions on
https://huggingface.co/datasets/allenai/wildguardmix and authenticating locally.

    .\.venv\Scripts\hf.exe auth login
    .\.venv\Scripts\python.exe src/download_datasets.py --source wildguard
    .\.venv\Scripts\python.exe src/eda.py

results/eda.json contains aggregate counts and schemas. Parquet inspection reports
schema and row counts only. results/label_counts.png covers the starter CSV.
JSON prompts are compared after case folding, punctuation removal and whitespace
normalization. FinTrust privacy comparisons use the question alone, excluding context.
Banking keywords are only a screening heuristic. Review candidates manually.
Keep evaluation prompts out of training, including normalized matches.

## Prepare candidates

    .\.venv\Scripts\python.exe src/preprocess.py

Requires all five public JSON files and both WildGuard Parquet splits.
Outputs under data/processed/bankshield/ are local only. review.jsonl contains
keyword matches for manual review. Assign one of the six labels from train.csv
or discard irrelevant prompts. Topic hints are not decisions. Save annotations
separately because rerunning overwrites the queues. evaluation.jsonl preserves
FinTrust context and separates test from validation. The first matching evaluation
record wins for repeated normalized text with the same context. The script
reserves normalized evaluation questions before selecting training candidates.
This does not catch paraphrases. Inspect related prompts before splitting.
See results/preprocessing.json for counts. The live model still uses train.csv.

## Two-person review

Run after preprocessing with the same datasets on both machines.

    .\.venv\Scripts\python.exe src/review.py
    Start-Process .\data\processed\bankshield\review.html

Open the generated file locally, never publish it. Pick A or B and review
independently. Assignments use the first hex digit of the normalized prompt
hash (even A, odd B). Topic hints and synthetic proposals can be wrong.
Export before closing. Exports include all sources for the selected team.
Exchange only decision JSON files privately. Put both in the ignored output
folder, then import BOTH latest snapshots every time from PowerShell.

    $dir = "data/processed/bankshield"
    .\.venv\Scripts\python.exe src/review.py "$dir/decisions-A.json" "$dir/decisions-B.json"

Imports replace approved.jsonl with accepted additions from supplied exports.
Unknown IDs or conflicting labels stop the import. Discarded and undecided
items stay out. Imported decisions override browser cache on reload. Rebuild
without arguments to remove prefilled decisions from the HTML. Keep synthetic
families in training only. No change is made to train.csv or the live demo.
