"""Download HumTrans and MIR-QBSH into data/.

Usage:
    python -m humtosong.download [humtrans|mirqbsh|all] [--no-wav] [--mirqbsh-url URL]

Each dataset is attempted independently; a failure in one never stops the other.
A summary is printed and written to data/download_report.json. Exit code is 1
if any dataset failed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from .paths import DATA, HUMTRANS, MIRQBSH

HUMTRANS_REPO = "dadinghh2/HumTrans"

# MIR-QBSH was hosted by Roger Jang's MIR Lab. Tried in order; use --mirqbsh-url
# to supply a working mirror.
MIRQBSH_URLS = [
    "http://mirlab.org/dataSet/public/MIR-QBSH-corpus.rar",
    "http://mirlab.org/dataSet/public/MIR-QBSH-corpus.zip",
    "http://mirlab.org/dataset/public/MIR-QBSH-corpus.rar",
    "http://mirlab.org/dataset/public/MIR-QBSH-corpus.zip",
]


def _stream(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=30, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.replace(dest)


def _extract(archive: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
        return
    for tool in ("7z", "bsdtar", "unrar"):
        exe = shutil.which(tool)
        if not exe:
            continue
        if tool == "7z":
            cmd = [exe, "x", "-y", f"-o{out}", str(archive)]
        elif tool == "unrar":
            cmd = [exe, "x", "-y", str(archive), str(out) + "/"]
        else:
            cmd = [exe, "-xf", str(archive), "-C", str(out)]
        if subprocess.run(cmd).returncode == 0:
            return
    raise RuntimeError(f"no tool able to extract {archive.name} (need 7z, bsdtar or unrar)")


def download_humtrans(with_wav: bool = True, wav_zip: Path | None = None) -> str:
    from huggingface_hub import hf_hub_download

    HUMTRANS.mkdir(parents=True, exist_ok=True)

    def get(name: str) -> Path:
        return Path(hf_hub_download(HUMTRANS_REPO, name, repo_type="dataset", local_dir=HUMTRANS / "_raw"))

    get("README.md")
    shutil.copy(get("train_valid_test_keys.json"), HUMTRANS / "train_valid_test_keys.json")
    _extract(get("all_midi.zip"), HUMTRANS / "midi")
    if wav_zip is not None:  # zip downloaded elsewhere and copied over
        if not wav_zip.is_file():
            raise FileNotFoundError(wav_zip)
        _extract(wav_zip, HUMTRANS / "wav")
        return f"ok (midi + wav from local zip {wav_zip.name})"
    if with_wav:
        _extract(get("all_wav.zip"), HUMTRANS / "wav")
        return "ok (midi + wav)"
    return "partial (midi only, --no-wav)"


def download_mirqbsh(url: str | None = None) -> str:
    urls = [url] if url else MIRQBSH_URLS
    errors = []
    for u in urls:
        dest = DATA / "_raw_mirqbsh" / Path(u).name
        try:
            _stream(u, dest)
        except Exception as e:  # report every failure reason
            errors.append(f"{u}: {e}")
            continue
        _extract(dest, MIRQBSH)
        return f"ok ({u})"
    raise RuntimeError("all URLs failed:\n  " + "\n  ".join(errors))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="?", default="all", choices=["humtrans", "mirqbsh", "all"])
    ap.add_argument("--no-wav", action="store_true", help="HumTrans: skip the 14.7 GB wav zip")
    ap.add_argument("--wav-zip", type=Path, help="HumTrans: use this local all_wav.zip instead of downloading")
    ap.add_argument("--mirqbsh-url", help="override MIR-QBSH archive URL")
    args = ap.parse_args(argv)

    jobs = {}
    if args.which in ("humtrans", "all"):
        jobs["humtrans"] = lambda: download_humtrans(not args.no_wav, args.wav_zip)
    if args.which in ("mirqbsh", "all"):
        jobs["mirqbsh"] = lambda: download_mirqbsh(args.mirqbsh_url)

    report = {}
    for name, job in jobs.items():
        try:
            report[name] = {"status": "ok", "detail": job()}
        except Exception as e:
            report[name] = {"status": "FAILED", "detail": str(e)}

    DATA.mkdir(exist_ok=True)
    (DATA / "download_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== download report ===")
    for name, r in report.items():
        print(f"{name}: {r['status']} - {r['detail']}")
    return 1 if any(r["status"] == "FAILED" for r in report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
