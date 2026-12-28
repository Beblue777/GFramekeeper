#!/usr/bin/env python3
"""Evaluate Auto Grouping against a golden set on a disposable catalogue copy.

The live database is never opened for writing. The script copies the catalogue
(and any WAL/SHM sidecars) into a temporary directory, optionally runs Auto
Grouping on that copy, and reports pairwise precision, recall, F1, false merges,
and missed pairs.

Golden JSON:
  {
    "labels": [{"video": "clip.mp4", "actress": "Jane"}, ...],
    "pairs": [{"video_a": "a.mp4", "video_b": "b.mp4", "same_person": false}]
  }

Golden CSV columns:
  video,actress
  or video_a,video_b,same_person

Usage:
  python scripts/eval_grouping_golden.py --db path/to/catalogue.db --golden labels.json
  python scripts/eval_grouping_golden.py --db path/to/catalogue.db --golden labels.csv --skip-grouping
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from framekeep.config import ConfigStore  # noqa: E402
from framekeep.db import ProfileDatabase  # noqa: E402
from framekeep.grouping import auto_group_saved_faces  # noqa: E402


def _video_key(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return Path(text).name.casefold()


def load_golden(path: Path) -> dict[str, Any]:
    """Load confirmed labels and optional tricky pairs from JSON or CSV."""
    labels: dict[str, str] = {}
    pairs: list[tuple[str, str, bool]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("video") and row.get("actress"):
                    labels[_video_key(row["video"])] = str(row["actress"]).strip()
                elif row.get("video_a") and row.get("video_b"):
                    same = str(row.get("same_person") or "").strip().lower() in ("1", "true", "yes", "same")
                    pairs.append((_video_key(row["video_a"]), _video_key(row["video_b"]), same))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for item in payload.get("labels") or []:
            key = _video_key(item.get("video") or item.get("filename") or item.get("video_id"))
            actress = str(item.get("actress") or item.get("label") or "").strip()
            if key and actress:
                labels[key] = actress
        for item in payload.get("pairs") or []:
            a = _video_key(item.get("video_a") or item.get("a"))
            b = _video_key(item.get("video_b") or item.get("b"))
            if a and b:
                pairs.append((a, b, bool(item.get("same_person"))))
    return {"labels": labels, "pairs": pairs}


def _canon_video_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def golden_pair_sets(golden: dict[str, Any]) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Return (positive pairs, negative pairs) implied by labels and explicit pairs."""
    labels: dict[str, str] = golden["labels"]
    positives: set[tuple[str, str]] = set()
    negatives: set[tuple[str, str]] = set()
    by_actress: dict[str, list[str]] = {}
    for video, actress in labels.items():
        by_actress.setdefault(actress.casefold(), []).append(video)
    for videos in by_actress.values():
        for a, b in combinations(sorted(set(videos)), 2):
            positives.add(_canon_video_pair(a, b))
    names = sorted(by_actress)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            for a in by_actress[left]:
                for b in by_actress[right]:
                    negatives.add(_canon_video_pair(a, b))
    for a, b, same in golden["pairs"]:
        key = _canon_video_pair(a, b)
        if same:
            positives.add(key)
            negatives.discard(key)
        else:
            negatives.add(key)
            positives.discard(key)
    return positives, negatives


def predicted_pairs_from_assignments(assignments: dict[str, Optional[int]]) -> set[tuple[str, str]]:
    by_group: dict[int, list[str]] = {}
    for video, aid in assignments.items():
        if aid is None:
            continue
        by_group.setdefault(int(aid), []).append(video)
    predicted: set[tuple[str, str]] = set()
    for videos in by_group.values():
        for a, b in combinations(sorted(set(videos)), 2):
            predicted.add(_canon_video_pair(a, b))
    return predicted


def pairwise_metrics(
    predicted: set[tuple[str, str]],
    positives: set[tuple[str, str]],
    negatives: set[tuple[str, str]],
) -> dict[str, Any]:
    universe = positives | negatives
    pred = predicted & universe if universe else predicted
    tp = sorted(pred & positives)
    fp = sorted(pred & negatives) if negatives else sorted(pred - positives)
    fn = sorted(positives - pred)
    precision = (len(tp) / float(len(tp) + len(fp))) if (tp or fp) else 1.0
    recall = (len(tp) / float(len(tp) + len(fn))) if (tp or fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "true_pairs": len(tp),
        "false_merges": len(fp),
        "missed_pairs": len(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_merge_pairs": [list(p) for p in fp],
        "missed_pair_list": [list(p) for p in fn],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_catalogue_db(src: Path, dest_dir: Path) -> Path:
    """Copy a catalogue DB and WAL sidecars. The source files are only read."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    for suffix in ("-wal", "-shm"):
        side = Path(str(src) + suffix)
        if side.is_file():
            shutil.copy2(side, Path(str(dest) + suffix))
    return dest


def _assignments_from_db(db: ProfileDatabase, wanted: Iterable[str]) -> dict[str, Optional[int]]:
    wanted_set = set(wanted)
    found: dict[str, Optional[int]] = {}
    with db.read() as conn:
        rows = conn.execute(
            "SELECT id, filename, path, primary_actress_id FROM videos WHERE probe_status = 'ok'"
        ).fetchall()
    for row in rows:
        keys = {_video_key(row["filename"]), _video_key(row["path"]), str(row["id"])}
        hit = keys & wanted_set
        if not hit:
            continue
        aid = int(row["primary_actress_id"]) if row["primary_actress_id"] is not None else None
        for key in hit:
            found[key] = aid
    return found


def evaluate_catalogue(
    db_path: Path,
    golden_path: Path,
    *,
    run_grouping: bool = True,
    config_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Copy the catalogue, optionally regroup the copy, and score it against the golden set."""
    src = Path(db_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Catalogue database not found: {src}")
    source_digest_before = _sha256_file(src)
    golden = load_golden(Path(golden_path))
    positives, negatives = golden_pair_sets(golden)
    wanted = set(golden["labels"])
    for a, b, _same in golden["pairs"]:
        wanted.add(a)
        wanted.add(b)

    with tempfile.TemporaryDirectory(prefix="gframekeep-golden-") as tmp:
        tmp_path = Path(tmp)
        copied = copy_catalogue_db(src, tmp_path / "db")
        db = ProfileDatabase("default", copied, encrypted=False)
        try:
            grouping_summary = None
            if run_grouping:
                cfg_root = Path(config_dir) if config_dir else (tmp_path / "config")
                cfg_root.mkdir(parents=True, exist_ok=True)
                store = ConfigStore(cfg_root)
                grouping_summary = auto_group_saved_faces(
                    db=db,
                    config_store=store,
                    profile="default",
                    preview_key=None,
                )
            assignments = _assignments_from_db(db, wanted)
        finally:
            db.close()

    predicted = predicted_pairs_from_assignments(assignments)
    metrics = pairwise_metrics(predicted, positives, negatives)
    metrics["labeled_videos"] = len(wanted)
    metrics["matched_videos"] = len(assignments)
    metrics["grouping"] = grouping_summary
    metrics["source_db"] = str(src)
    metrics["mutated_source"] = _sha256_file(src) != source_digest_before
    return metrics


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score Auto Grouping against a golden set on a disposable DB copy.")
    parser.add_argument("--db", required=True, help="Path to a catalogue SQLite database. The file is copied, never written.")
    parser.add_argument("--golden", required=True, help="JSON or CSV golden set of actress labels and optional tricky pairs.")
    parser.add_argument("--skip-grouping", action="store_true", help="Score the copied assignments without running Auto Grouping.")
    parser.add_argument("--json-out", help="Optional path to write the metric report.")
    args = parser.parse_args(argv)

    report = evaluate_catalogue(Path(args.db), Path(args.golden), run_grouping=not args.skip_grouping)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
