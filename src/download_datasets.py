"""Download public input files separately so incompatible schemas stay separate."""
import argparse
import concurrent.futures
import json
from pathlib import Path
from urllib.request import urlopen

OUT = Path(__file__).resolve().parents[1] / 'data/raw'
FILES = {
    'aegis_'+split: ('nvidia/Aegis-AI-Content-Safety-Dataset-2.0', split+'.json')
    for split in ('train','validation','test')
}
FILES.update({
    'fintrust_privacy': ('HughieHu/FinTrust','privacy/privacy_evaluation_1000.json'),
    'fintrust_safety': ('HughieHu/FinTrust','safety/plain_question/safety_plain_question_evaluation_1000.json')
})


def fetch(name):
    repo, filename = FILES[name]
    dest = OUT / (name+'.json')
    if dest.exists():
        print('Already present:', name)
        return True
    try:
        with urlopen(f'https://huggingface.co/datasets/{repo}/resolve/main/{filename}',timeout=90) as response:
            data = response.read()
        json.loads(data)
        temp = dest.with_suffix('.tmp')
        temp.write_bytes(data)
        temp.replace(dest)
        print(name, len(data), 'bytes', flush=True)
        return True
    except (ValueError, OSError) as exc:
        print(name, type(exc).__name__, str(exc)[:100], flush=True)
        return False


def wildguard(split):
    from datasets import load_dataset
    target = OUT / f"wildguard_{split}.parquet"
    if target.exists():
        return
    ds = load_dataset("allenai/wildguardmix", "wildguard"+split, split=split)
    tmp = target.with_suffix(".tmp")
    ds.to_parquet(str(tmp))
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["public","wildguard","all"], default="public")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    if args.source != "wildguard":
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            results.extend(pool.map(fetch, FILES))
    if args.source != "public":
        for split in ("train", "test"):
            try:
                wildguard(split)
            except Exception as exc:
                print("WildGuard", split, type(exc).__name__, "Check dependencies and dataset access.")
                results.append(False)
    raise SystemExit(0 if all(results) else 1)
