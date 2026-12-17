"""Reproduce the public offline OpenArm checks. Network access only with --fetch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from pi1.openarm import CAMERAS

SOURCES = json.loads(Path(__file__).with_name("openarm_sources.json").read_text())


def ensure_file(path, spec, url=None):
    if not path.exists():
        if url is None:
            raise FileNotFoundError(f"{path} missing. Use --fetch for pinned public input.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as response:
                    while block := response.read(1 << 20):
                        tmp.write(block)
                        if tmp.tell() > spec["size"]:
                            raise ValueError("oversized response")
                tmp.flush()
                ensure_file(temporary, spec)
                path.hardlink_to(temporary)
            finally:
                temporary.unlink(missing_ok=True)
        return
    digest = sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    if path.stat().st_size != spec["size"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"unexpected size or SHA-256 for {path}")


def verified_root(base, name, fetch):
    src = SOURCES[name]
    root = base / src["repo"].split("/")[-1]
    for key, spec in src["files"].items():
        url = f"https://huggingface.co/datasets/{src['repo']}/resolve/{src['revision']}/{key}"
        ensure_file(root / key, spec, url if fetch else None)
    return root


def main():
    import torch
    from pi1.openarm import read_recording
    from pi1.retrieval import retrieve
    from pi1.train import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--datasets", choices=CAMERAS, nargs="+", default=list(CAMERAS))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    policy, _ = load(args.policy)
    results = {}
    for name in args.datasets:
        root = verified_root(args.root, name, args.fetch)
        rec = read_recording(root, name)
        results[name] = {**rec.report, "revision": SOURCES[name]["revision"]}
        print(name, results[name]["frames"], results[name]["episodes"], flush=True)
        results[name].update(
            policy_sha256=sha256(args.policy.read_bytes()).hexdigest(),
            torch=str(torch.__version__),
            full=retrieve(policy.backbone.vision, rec, 1),
            late=retrieve(policy.backbone.vision, rec, 6),
        )
        del rec
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
