"""Prepare the registry's bundled model packs and the desktop's offline fonts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models_bundled"
FONTS_DIR = ROOT / "frontend" / "public" / "fonts"
sys.path.insert(0, str(ROOT / "backend"))
from framekeep.models_registry import MODEL_PACKS, ModelRegistry  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Download into a private build directory. Callers verify before installation."""
    print(f"[download] {url} -> {dest}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)


def build_clip_vocab_embeddings(clip_dir: Path) -> None:
    """Compute genuine CLIP ViT-B/32 512-D text embeddings for our controlled vocabulary."""
    import numpy as np
    import onnxruntime as ort
    from framekeep.vocabulary import visual_vocabulary_entries

    out_npz = clip_dir / "clip-vit-b32-vocab-embeddings.npz"
    text_onnx = clip_dir / "clip-vit-b32-text.onnx"
    vocab_json = clip_dir / "tokenizer_vocab.json"
    merges_txt = clip_dir / "tokenizer_merges.txt"

    # Download OpenAI CLIP BPE vocab + merges + quantized text encoder temporarily to compute exact embeddings
    download(
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/vocab.json",
        vocab_json,
    )
    download(
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/merges.txt",
        merges_txt,
    )
    download(
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx",
        text_onnx,
    )

    # Minimal authentic CLIP BPE tokenizer
    import re
    vocab = json.loads(vocab_json.read_text(encoding="utf-8"))
    merges_lines = merges_txt.read_text(encoding="utf-8").splitlines()[1:49152 - 256 - 2 + 1]
    bpe_ranks = {tuple(line.split()): i for i, line in enumerate(merges_lines) if len(line.split()) == 2}

    def bytes_to_unicode():
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    byte_enc = bytes_to_unicode()
    pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\w]+|[^\s\w]+""", re.IGNORECASE)

    def bpe(token: str) -> list[str]:
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        if len(word) == 1:
            return [word[0]]
        while True:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: bpe_ranks.get(p, float("inf")))
            if bigram not in bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return list(word)

    sot = vocab["<|startoftext|>"]
    eot = vocab["<|endoftext|>"]

    def encode(text: str, ctx_len: int = 77) -> list[int]:
        ids = [sot]
        for tok in pat.findall(text.lower().strip()):
            enc = "".join(byte_enc[b] for b in tok.encode("utf-8"))
            for btok in bpe(enc):
                if btok in vocab:
                    ids.append(vocab[btok])
        ids = ids[: ctx_len - 1] + [eot]
        if len(ids) < ctx_len:
            ids.extend([eot] * (ctx_len - len(ids)))
        return ids

    sess = ort.InferenceSession(str(text_onnx), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]

    entries = visual_vocabulary_entries()
    labels: list[str] = []
    vectors: list[np.ndarray] = []

    for entry in entries:
        prompts = [f"a video frame of {p}" for p in entry.visual_prompts]
        batch_ids = np.array([encode(p) for p in prompts], dtype=np.int64)
        feeds = {"input_ids": batch_ids}
        if "attention_mask" in in_names:
            feeds["attention_mask"] = np.ones_like(batch_ids, dtype=np.int64)
        outputs = sess.run(None, feeds)
        # text_embeds is typically the first output (shape [B, 512])
        emb = None
        for name, arr in zip(out_names, outputs):
            if "embed" in name.lower() or (arr.ndim == 2 and arr.shape[1] == 512):
                emb = arr
                break
        if emb is None:
            emb = outputs[0]
        emb = emb.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        emb = emb / norms
        mean_emb = emb.mean(axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
        labels.append(entry.canonical)
        vectors.append(mean_emb)

    # Also compute neutral baseline prompts to calibrate softmax/logit margin
    neg_prompts = ["a blank blurry video transition frame", "a dark empty room with nothing notable"]
    neg_ids = np.array([encode(p) for p in neg_prompts], dtype=np.int64)
    neg_feeds = {"input_ids": neg_ids}
    if "attention_mask" in in_names:
        neg_feeds["attention_mask"] = np.ones_like(neg_ids, dtype=np.int64)
    neg_out = sess.run(None, neg_feeds)[0].astype(np.float32)
    neg_out = neg_out / (np.linalg.norm(neg_out, axis=1, keepdims=True) + 1e-8)

    np.savez_compressed(
        out_npz,
        labels=np.array(labels, dtype=object),
        embeddings=np.stack(vectors, axis=0).astype(np.float32),
        baseline=neg_out.astype(np.float32),
    )
    print(f"[ok] Built CLIP vocab embeddings ({len(labels)} canonical tags) -> {out_npz} ({out_npz.stat().st_size:,} bytes)")


def download_fonts() -> None:
    """Fetch DM Sans and Instrument Serif WOFF2 font files for offline editorial typography."""
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    ua = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"}
    css_urls = [
        ("dm-sans", "https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400&display=swap"),
        ("instrument-serif", "https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap"),
    ]
    import re
    local_css_lines: list[str] = []
    for family_slug, url in css_urls:
        try:
            resp = httpx.get(url, headers=ua, follow_redirects=True, timeout=30.0)
            resp.raise_for_status()
            css = resp.text
            idx = 0
            def _repl(match: re.Match) -> str:
                nonlocal idx
                font_url = match.group(1)
                idx += 1
                fname = f"{family_slug}-{idx}.woff2"
                fpath = FONTS_DIR / fname
                if not fpath.exists():
                    r2 = httpx.get(font_url, headers=ua, follow_redirects=True, timeout=30.0)
                    r2.raise_for_status()
                    fpath.write_bytes(r2.content)
                return f"url('/fonts/{fname}')"
            rewritten = re.sub(r"url\((https://[^)]+\.woff2)\)", _repl, css)
            local_css_lines.append(rewritten)
            print(f"[ok] Bundled offline font family: {family_slug} ({idx} subsets)")
        except Exception as exc:
            print(f"[warn] Could not download font {family_slug}: {exc}")
    if local_css_lines:
        (FONTS_DIR / "fonts.css").write_text("\n\n".join(local_css_lines), encoding="utf-8")


def _matches(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == digest


def prepare_models(root: Path, *, verify_only: bool = False) -> dict[str, dict[str, dict[str, int | str]]]:
    """Use registry pins for both fresh installs and offline release checks."""
    expected = {}
    for pack in MODEL_PACKS:
        if not pack.bundled_eligible:
            continue
        expected[pack.id] = {}
        for spec in pack.files:
            dest = root / pack.id / spec.filename
            if not spec.sha256 or spec.size_bytes <= 0:
                raise ValueError(f"Missing registry checksum or size for {spec.filename}")
            expected[pack.id][spec.filename] = {"size": spec.size_bytes, "sha256": spec.sha256}
            if _matches(dest, spec.size_bytes, spec.sha256):
                continue
            if verify_only:
                raise ValueError(f"Missing or invalid bundled model: {dest}")

            # Keep existing files intact on interrupted transfers or upstream changes.
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                candidate = Path(temp) / spec.filename
                if spec.url:
                    download(spec.url, candidate)
                elif spec.filename == "clip-vit-b32-vocab-embeddings.npz":
                    build_clip_vocab_embeddings(candidate.parent)
                else:
                    raise ValueError(f"No bundled model source for {spec.filename}")
                if not _matches(candidate, spec.size_bytes, spec.sha256):
                    raise ValueError(f"Size or SHA-256 mismatch for {spec.filename}. Restore the pinned file or check the model source.")
                os.replace(candidate, dest)

    manifest = root / "bundled_manifest.json"
    try:
        current = json.loads(manifest.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        current = None
    if current != expected:
        if verify_only:
            raise ValueError(f"Missing or outdated model manifest: {manifest}")
        ModelRegistry._atomic_write_json(manifest, expected)
    print(f"[ok] Verified {len(expected)} bundled packs ({sum(map(len, expected.values()))} files) in {root}")
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify-only", action="store_true", help="Check models and manifest offline without changing files.")
    options.add_argument("--skip-fonts", action="store_true", help="Prepare models without requesting web fonts.")
    args = parser.parse_args()
    try:
        prepare_models(MODELS_DIR, verify_only=args.verify_only)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        parser.exit(1, f"[error] {exc}\n")
    if not args.verify_only and not args.skip_fonts:
        download_fonts()


if __name__ == "__main__":
    main()
