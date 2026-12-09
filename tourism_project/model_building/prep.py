import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download, HfApi

DATA_REPO = "rahulkarna/tourism-package-data"
TOKEN = os.getenv("HF_TOKEN")
DATA_DIR = "tourism_project/data"
DEPLOY_DIR = "tourism_project/deployment"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DEPLOY_DIR, exist_ok=True)

# 1. Load the raw local dataset directly to ensure we clean it locally first
local_path = "tourism_project/data/tourism.csv"
if os.path.exists(local_path):
    df = pd.read_csv(local_path)
else:
    # Fallback to downloading if not available locally
    path = hf_hub_download(repo_id=DATA_REPO, filename="tourism.csv", repo_type="dataset", token=TOKEN)
    df = pd.read_csv(path)

print("Raw shape:", df.shape)

# 2. Cleaning
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]      # stray index column
df = df.drop(columns=["CustomerID"], errors="ignore")      # identifier, no predictive value

# Fix inconsistent 'Fe Male' to 'Female' and strip whitespace in object columns
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype(str).str.strip()

df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

before = len(df)
df = df.drop_duplicates()
print(f"Dropped {before - len(df)} duplicate rows. Clean shape: {df.shape}")
print("Gender Value Counts after Cleaning:")
print(df["Gender"].value_counts())

# 3. Save category choices for the web app
cat_cols = ["TypeofContact", "Occupation", "Gender", "MaritalStatus", "Designation", "ProductPitched"]
choices = {c: sorted(df[c].dropna().unique().tolist()) for c in cat_cols}
with open(f"{DEPLOY_DIR}/choices.json", "w") as f:
    json.dump(choices, f, indent=2)

# 4. Stratified train / test split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["ProdTaken"])
train_df.to_csv(f"{DATA_DIR}/train.csv", index=False)
test_df.to_csv(f"{DATA_DIR}/test.csv", index=False)
print("Train:", train_df.shape, "Test:", test_df.shape)
print("Target rate train/test:", round(train_df.ProdTaken.mean(), 3), round(test_df.ProdTaken.mean(), 3))

# 5. Push the processed splits back to the Hub
api = HfApi(token=TOKEN)
for name in ["train.csv", "test.csv"]:
    api.upload_file(path_or_fileobj=f"{DATA_DIR}/{name}", path_in_repo=name, repo_id=DATA_REPO, repo_type="dataset")
print("Processed train/test uploaded to the Hugging Face dataset repo.")
