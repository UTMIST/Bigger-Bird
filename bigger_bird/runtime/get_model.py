"""Download a Hugging Face model into /vol/models/<name> and record the resolved revision (CPU job).

  BB_GPU=none modal run bigger_bird/runtime/app.py::run_cpu --module bigger_bird.runtime.get_model --args "Qwen/Qwen3-32B"
"""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    repo = sys.argv[1]
    rev = sys.argv[2] if len(sys.argv) > 2 else "main"
    sha = HfApi().model_info(repo, revision=rev).sha
    out = Path("/vol/models") / repo.split("/")[-1]
    snapshot_download(repo, revision=sha, local_dir=out,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "merges.txt", "vocab.json"])
    (out / "bb_checkpoint.json").write_text(json.dumps({"model_id": repo, "resolved_revision": sha}, indent=2))
    print(repo, sha, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
