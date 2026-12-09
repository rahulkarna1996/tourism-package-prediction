import os
from huggingface_hub import HfApi, create_repo

DATA_REPO = "rahulkarna/tourism-package-data"
TOKEN = os.getenv("HF_TOKEN")

api = HfApi(token=TOKEN)
create_repo(DATA_REPO, repo_type="dataset", exist_ok=True, private=False, token=TOKEN)
api.upload_folder(
    folder_path="tourism_project/data",
    repo_id=DATA_REPO,
    repo_type="dataset",
    allow_patterns=["tourism.csv"],
)
print(f"Raw dataset registered at https://huggingface.co/datasets/{DATA_REPO}")
