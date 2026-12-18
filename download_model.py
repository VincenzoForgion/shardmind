"""Scarica un modello Qwen dalla pagina ufficiale e annota la revisione.

Uso: python download_model.py [small|big]
"""
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import HfApi, snapshot_download

from shardmind.setup import PROFILES


def download(profile_name):
    profile = PROFILES[profile_name]
    repo, dest = profile["repo"], profile["model_dir"]
    if (dest / "model.safetensors").exists() and (dest / "REVISION.json").exists():
        print(f"Modello già presente: {repo}")
        return
    revision = HfApi().model_info(repo).sha
    snapshot_download(
        repo, revision=revision, local_dir=dest,
        allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE"])
    (dest / "REVISION.json").write_text(json.dumps({"repo": repo, "revision": revision}, indent=2))
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / 1e6
    print(f"Modello scaricato: {repo} @ {revision} ({size:.0f} MB)")


if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else "small")
