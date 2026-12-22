"""Build the Drama 3 decoder (mmproj) that can clone voices, from Fish Audio's own weights.

The ready-made conversions on Hugging Face hold only the decoder half of the audio codec;
cloning also needs the encoder half. llama.cpp's converter writes both. This needs PyTorch,
so it is not part of the normal package: run it with

    nix run github:r3dg0d/aivoice#cloning-decoder -- --yes

It downloads four files (about 9.9 GB) from ``fishaudio/drama-3`` at a pinned revision, checks
their SHA-256, converts them with the pinned llama.cpp source, imports the result and removes
the downloads. The result is a Derivative Work under the Fish Audio Community License.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from aivoice.download import DownloadError
from aivoice.drama3 import store
from aivoice.drama3.runtime import Drama3Error, weights_root
from aivoice.resumable import fetch
from aivoice.storage import private_dir

REPO = "fishaudio/drama-3"
REVISION = "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"
SHARDS = tuple(f"model-000{n:02d}-of-00015.safetensors" for n in (1, 14, 15))
LARGE = (*SHARDS, "codec.pth")
INDEX = "model.safetensors.index.json"
SMALL = (
    INDEX, "config.json", "chat_template.jinja", "special_tokens_map.json",
    "tokenizer_config.json", "tokenizer.json", "LICENSE", "README.md",
)  # fmt: skip
OUTPUT = "mmproj-drama-3-enc-BF16.gguf"


def source_dir() -> Path:
    return weights_root() / f"fishaudio-drama-3-{REVISION}"


def download(dest: Path) -> None:
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
    info = httpx.get(
        f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}", timeout=30
    ).raise_for_status()
    published = {f["path"]: f.get("lfs") or {} for f in info.json()}
    private_dir(dest)
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        for name in SMALL:
            if not (dest / name).is_file():
                data = c.get(base + name).raise_for_status().content
                (dest / name).write_bytes(data)
    for name in LARGE:
        lfs = published.get(name, {})
        if not lfs.get("oid"):
            raise Drama3Error(f"{name}: no published SHA-256")
        last = [-1]

        def report(got: int, total: int, name: str = name, last: list[int] = last) -> None:
            pct = got * 100 // total
            if pct // 10 != last[0]:
                last[0] = pct // 10
                print(f"  {name}: {pct} %", file=sys.stderr, flush=True)

        fetch(base + name, dest / name, size=lfs["size"], sha256=lfs["oid"], on_progress=report)


def convert(src: Path, converter: Path, out: Path) -> None:
    """Run llama.cpp's converter on a view of ``src`` whose index lists only our shards."""
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        view = Path(tmp) / "drama-3"
        view.mkdir()
        for name in (*SMALL, *LARGE):
            if name != INDEX:
                (view / name).symlink_to((src / name).resolve())
        index = json.loads((src / INDEX).read_text())
        index["weight_map"] = {k: v for k, v in index["weight_map"].items() if v in SHARDS}
        (view / INDEX).write_text(json.dumps(index))
        subprocess.run(  # noqa: S603 - fixed argv; the converter is pinned by the Nix package
            [
                sys.executable, str(converter / "convert_hf_to_gguf.py"), str(view),
                "--mmproj", "--outtype", "bf16", "--outfile", str(out),
            ],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cloning-decoder", description=__doc__.split("\n\n")[0])
    p.add_argument("--yes", action="store_true", help="download about 9.9 GB and convert")
    p.add_argument("--keep", action="store_true", help="keep the downloaded source files")
    p.add_argument("--converter", type=Path, default=os.environ.get("AIVOICE_LLAMA_SRC"))
    args = p.parse_args(argv)
    if args.converter is None or not (args.converter / "convert_hf_to_gguf.py").is_file():
        print("--converter must be a llama.cpp source directory", file=sys.stderr)
        return 2
    if not args.yes:
        print(
            f"This downloads about 9.9 GB from huggingface.co/{REPO} (Fish Audio Community\n"
            "License v1.0), converts it to a 3.4 GB file and deletes the download.\n"
            "Run again with --yes."
        )
        return 3
    src = source_dir()
    had_source = src.is_dir()
    try:
        download(src)
        with tempfile.TemporaryDirectory(dir=private_dir(weights_root())) as tmp:
            out = Path(tmp) / OUTPUT
            convert(src, args.converter, out)
            pkg = store.import_file(
                out,
                "drama3-codec-encoder",
                {
                    "source_repo": REPO,
                    "source_revision": REVISION,
                    "converter": "llama.cpp b13132 convert_hf_to_gguf.py --mmproj --outtype bf16",
                    "note": "aivoice cloning-decoder; inputs SHA-256 verified",
                },
                move=True,
            )
        if store.read_active():
            store.use(None, None, pkg, None)
            print("cloning is ready: this decoder is now active")
        else:
            print(f"imported {pkg.key}; choose a backbone with: aivoice models use")
    except (Drama3Error, DownloadError, OSError, httpx.HTTPError) as exc:
        print(f"cloning-decoder: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"cloning-decoder: the converter failed (exit {exc.returncode})", file=sys.stderr)
        return 1
    if not args.keep and not had_source:
        shutil.rmtree(src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
