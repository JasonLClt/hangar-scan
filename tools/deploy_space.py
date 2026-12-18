"""Upload the repo to a Hugging Face Space (Docker SDK).

Space id: $HF_SPACE if set, else <token owner>/hangar-scan. The Space README
gets the front matter Hugging Face needs; everything else is the repo as is.
"""
import os
import shutil
import sys
import tempfile

token = os.environ.get("HF_TOKEN")
if not token:
    print("HF_TOKEN secret not set; nothing to deploy.")
    sys.exit(0)

from huggingface_hub import HfApi

api = HfApi(token=token)
space = os.environ.get("HF_SPACE") or f"{api.whoami()['name']}/hangar-scan"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FRONT = """---
title: Hangar Scan Challenge
emoji: "\U0001F6E9"
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

"""

with tempfile.TemporaryDirectory() as tmp:
    dst = os.path.join(tmp, "space")
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns(
        ".git", ".github", "out", "jobs", "__pycache__", "*.pyc", "vendor", "run"))
    readme = os.path.join(dst, "README.md")
    body = open(readme).read() if os.path.exists(readme) else ""
    open(readme, "w").write(FRONT + body)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=dst,
                      commit_message="Deploy from GitHub")
print(f"Deployed to https://huggingface.co/spaces/{space}")
