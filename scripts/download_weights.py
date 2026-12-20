"""Fetch PanoWorld checkpoints without changing the training or inference setup."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


REPO = "JiaJinrang/PanoWorld"
ROOT = Path(__file__).resolve().parents[1]


def select_files(config, target, siblings):
    if config.get("model_type") != "panoworld" or config.get("format_version") != 1:
        raise ValueError("Unsupported PanoWorld checkpoint manifest")
    components = config["components"]
    if target == "all":
        names = list(components)
    elif target in components:
        names = [target]
    else:
        names = config["groups"].get(target)
    if not names:
        choices = ["all", *config["groups"], *components]
        raise ValueError(f"Unknown target {target!r}. Choose from: {', '.join(choices)}")

    selected = {}
    for name in names:
        path = components[name]["path"]
        files = [f for f in siblings if f.rfilename == path or
                 (f.rfilename.startswith(path + "/") and
                  Path(f.rfilename).name not in {"README.md", ".gitattributes"})]
        if not files:
            raise ValueError(f"No files found for {name}: {path}")
        for file in files:
            key = file.rfilename
            if (not key.startswith("model_ckpt/") or "\\" in key or ":" in key
                    or any(part in {"", ".", "..", ".cache"} for part in key.split("/"))):
                raise ValueError(f"Unexpected checkpoint path: {key}")
            selected[key] = file
    return selected


def check_file(path, info, verify):
    if not path.is_file() or path.stat().st_size != info.size:
        raise ValueError(f"Missing target or unexpected size: {path}. Check the file or symlink.")
    if verify and info.lfs:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != info.lfs.sha256:
            raise ValueError(f"SHA-256 mismatch: {path}. Move it aside before retrying.")


def download(target, dry_run, verify):
    # Resolve both the manifest and all its files at the same immutable revision.
    repo = HfApi().model_info(REPO, files_metadata=True)
    manifest = hf_hub_download(REPO, "config.json", revision=repo.sha)
    config = json.loads(Path(manifest).read_text(encoding="utf-8"))
    files = select_files(config, target, repo.siblings)
    pending = []
    for key, info in files.items():
        dest = ROOT / key
        if dest.exists() or dest.is_symlink():
            check_file(dest, info, verify)
            continue
        # Do not populate an incomplete external model through a directory symlink.
        if any(p.is_symlink() for p in dest.parents if p.is_relative_to(ROOT)):
            raise ValueError(f"Missing file in a linked directory: {dest}. Check the symlink.")
        pending.append(key)

    size = sum(files[k].size for k in pending)
    print(f"{target}: {len(files) - len(pending)} existing, {len(pending)} missing "
          f"({size / 1e9:.2f} GB) at {repo.sha[:8]}", flush=True)
    if dry_run:
        for key in pending:
            print(key)
        return

    # Keep partial downloads on the destination filesystem. A hard link publishes
    # the complete file atomically and never replaces a concurrent user's file.
    staging = ROOT / "model_ckpt" / ".cache" / "staging"
    for i, key in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {key}", flush=True)
        staged = Path(hf_hub_download(REPO, key, revision=repo.sha, local_dir=staging))
        check_file(staged, files[key], verify=True)
        dest = ROOT / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(staged, dest)
        staged.unlink()
    print(f"Ready: {ROOT / 'model_ckpt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="all",
                        help="all (default), full, lrm, lrm-1024, lrm-2048, generator, base, lora, lightning")
    parser.add_argument("--dry-run", action="store_true", help="List missing files without fetching weights")
    parser.add_argument("--verify", action="store_true", help="Also verify SHA-256 of existing LFS files")
    args = parser.parse_args()
    try:
        download(args.target, args.dry_run, args.verify)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Download failed: {error}\n")
