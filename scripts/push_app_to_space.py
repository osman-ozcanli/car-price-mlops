"""Publish the Streamlit app and everything it needs to the HuggingFace Space.

Usage: ``python scripts/push_app_to_space.py``
Required env: ``HF_TOKEN`` (write scope), ``HF_USERNAME`` (optional, defaults
to Osman-Ozcanli).

Triggered by the deploy_app.yml GitHub Actions workflow. All files go up in ONE
commit: every commit rebuilds the Space, and a half-updated Space would crash.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent


def space_files() -> dict[str, Path]:
    """Map of path-in-Space -> local file."""
    files = {
        "app.py": ROOT / "app" / "app.py",
        ".streamlit/config.toml": ROOT / "app" / ".streamlit" / "config.toml",
        "README.md": ROOT / "hf_assets" / "SPACE_README.md",
        "requirements.txt": ROOT / "hf_assets" / "space_requirements.txt",
    }
    for path in sorted((ROOT / "common").iterdir()):
        if path.suffix in {".py", ".json"}:
            files[f"common/{path.name}"] = path
    return files


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise EnvironmentError("HF_TOKEN environment variable is missing.")
    space_id = f"{os.environ.get('HF_USERNAME', 'Osman-Ozcanli')}/car_price_prediction_space"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    files = space_files()
    HfApi(token=token).create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=[CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src))
                    for dst, src in files.items()],
        commit_message=f"deploy: app, common, README and pinned requirements ({stamp})",
    )
    print(f"{len(files)} files pushed to {space_id}: {', '.join(files)}")


if __name__ == "__main__":
    main()
