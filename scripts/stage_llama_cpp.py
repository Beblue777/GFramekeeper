"""Download and stage official llama.cpp Windows x64 release runtime (Vulkan + CPU fallback)
into packaging/runtime/llama/ so Framekeep ships `llama-server.exe` out of the box.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "packaging" / "runtime" / "llama"
LICENSE_OUT = ROOT / "licenses" / "LLAMA-CPP-LICENSE.txt"
GITHUB_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8"


def _download_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Framekeep-Build/0.17.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pick_windows_asset(assets: list[dict]) -> dict:
    # Prefer Vulkan x64 (runs natively on RTX 5090 + AMD/Intel via Windows Vulkan ICD, no CUDA toolkit needed),
    # then fallback to CPU x64.
    preferred_patterns = (
        "bin-win-vulkan-x64.zip",
        "bin-win-avx2-x64.zip",
        "bin-win-cpu-x64.zip",
        "bin-win-sycl-x64.zip",
    )
    for pat in preferred_patterns:
        for a in assets:
            name = str(a.get("name", "")).lower()
            if pat in name:
                return a
    for a in assets:
        name = str(a.get("name", "")).lower()
        if "win" in name and "x64" in name and name.endswith(".zip") and "cudart" not in name:
            return a
    raise RuntimeError("No compatible Windows x64 llama.cpp ZIP asset found in latest release.")


def stage_llama_cpp(force: bool = False) -> Path:
    server_exe = DEST / "llama-server.exe"
    if server_exe.is_file() and not force:
        print(f"[ok] llama-server.exe already staged at {server_exe}")
        return DEST

    print(f"[llama] Querying {GITHUB_RELEASES_API} ...")
    releases = _download_json(GITHUB_RELEASES_API)
    tag = "unknown"
    asset = None
    for rel in releases:
        assets = rel.get("assets") or []
        try:
            asset = _pick_windows_asset(assets)
            tag = rel.get("tag_name", "unknown")
            break
        except RuntimeError:
            continue
    if asset is None:
        raise RuntimeError("No compatible Windows x64 llama.cpp ZIP asset found in recent releases.")
    url = asset["browser_download_url"]
    name = asset["name"]
    print(f"[llama] Selected release {tag}: {name} ({asset.get('size', 0) / (1024*1024):.1f} MB)")

    req = urllib.request.Request(url, headers={"User-Agent": "Framekeep-Build/0.17.0"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        raw_zip = resp.read()

    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True, exist_ok=True)
    LICENSE_OUT.parent.mkdir(parents=True, exist_ok=True)

    keep_prefixes = ("llama-server.exe", "ggml", "llama.dll", "mtmd", "vulkan", "license")
    extracted = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            base = Path(member.filename).name
            bl = base.lower()
            if bl == "llama-server.exe" or bl.endswith(".dll") or "license" in bl:
                target = DEST / base
                target.write_bytes(zf.read(member))
                extracted.append(base)
                if "license" in bl and not LICENSE_OUT.exists():
                    LICENSE_OUT.write_bytes(target.read_bytes())

    if not server_exe.is_file():
        raise RuntimeError(f"llama-server.exe was not found in archive {name} (extracted: {extracted})")

    (DEST / "RELEASE_TAG.txt").write_text(f"{tag}\n{name}\n", encoding="utf-8")
    if not LICENSE_OUT.exists():
        LICENSE_OUT.write_text(f"llama.cpp ({tag}) — MIT License\nhttps://github.com/ggml-org/llama.cpp/blob/master/LICENSE\n", encoding="utf-8")

    # Smoke check binary execution
    proc = subprocess.run(
        [str(server_exe), "--version"],
        cwd=str(DEST),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    print(f"[ok] Staged llama-server ({tag}, {len(extracted)} files) -> rc={proc.returncode}: {(proc.stdout or proc.stderr).strip()[:160]}")
    return DEST


if __name__ == "__main__":
    stage_llama_cpp(force="--force" in sys.argv)
