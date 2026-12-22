from datasets import load_dataset
from pathlib import Path

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

print("1/3 Downloading NVIDIA Aegis 2.0...")
aegis = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")
for split in aegis:
    aegis[split].to_parquet(out / f"aegis_{split}.parquet")

print("2/3 Downloading WildGuardMix...")
wg_train = load_dataset("allenai/wildguardmix", "wildguardtrain")
wg_train["train"].to_parquet(out / "wildguard_train.parquet")
wg_test = load_dataset("allenai/wildguardmix", "wildguardtest")
wg_test["test"].to_parquet(out / "wildguard_test.parquet")

print("3/3 Downloading FinTrust...")
fintrust = load_dataset("HughieHu/FinTrust")
for split in fintrust:
    fintrust[split].to_parquet(out / f"fintrust_{split}.parquet")

print("Done! All raw files saved in data/raw/")
