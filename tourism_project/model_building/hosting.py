import os
from huggingface_hub import HfApi, create_repo

SPACE_REPO = "rahulkarna/tourism-package-app"
TOKEN = os.getenv("HF_TOKEN")

api = HfApi(token=TOKEN)
create_repo(SPACE_REPO, repo_type="space", space_sdk="docker", exist_ok=True, private=False, token=TOKEN)
api.upload_folder(folder_path="tourism_project/deployment", repo_id=SPACE_REPO, repo_type="space")
print(f"Deployed: https://huggingface.co/spaces/{SPACE_REPO}")
