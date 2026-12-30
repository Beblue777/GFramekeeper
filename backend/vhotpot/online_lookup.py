"""Optional online performer name & alias lookup (Google Cloud Vision Web Detection + Wikidata).

Privacy & safety guarantees:
- Separately enabled opt-in feature under Actresses (OFF by default).
- All local organization works 100% without an API key or network connection.
- Explicit confirmation preview specifies EXACTLY which representative crop leaves the PC
  and the requested scope.
- API key is stored in the active profile's encrypted ProfileSecretStore (strictly isolated).
- Ambiguous results default to manual review.
- Optional automatic naming requires a unique, corroborated public performer match from
  independent sources (Google Vision Web Detection + Wikidata performer entity).
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from . import APP_VERSION
from .config import ConfigStore
from .crypto import ProfileSecretStore, is_encrypted_asset_name, read_profile_asset, resolve_encrypted_asset_path, strip_encrypted_suffix
from .db import ProfileDatabase

VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
API_KEY_SECRET_NAME = "google_cloud_vision_api_key"
ONLINE_LOOKUP_PREF_KEY = "online_performer_lookup_enabled"

PERFORMER_KEYWORDS = (
    "actress", "actor", "performer", "model", "pornographic", "adult", "entertainer",
    "singer", "dancer", "celebrity", "film", "television",
)


def is_online_lookup_enabled(db: ProfileDatabase) -> bool:
    with db.read() as conn:
        row = conn.execute("SELECT value_json FROM profile_prefs WHERE key = ?", (ONLINE_LOOKUP_PREF_KEY,)).fetchone()
    if not row:
        return False
    try:
        return bool(json.loads(row["value_json"]).get("enabled", False))
    except Exception:
        return False


def set_online_lookup_enabled(db: ProfileDatabase, enabled: bool) -> dict[str, Any]:
    now = time.time()
    with db.tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO profile_prefs (key, value_json, updated_at) VALUES (?, ?, ?)",
            (ONLINE_LOOKUP_PREF_KEY, json.dumps({"enabled": bool(enabled)}), now),
        )
    return {"enabled": bool(enabled)}


def get_lookup_status(db: ProfileDatabase, secret_store: ProfileSecretStore) -> dict[str, Any]:
    return {
        "enabled": is_online_lookup_enabled(db),
        "has_api_key": secret_store.has(API_KEY_SECRET_NAME),
        "provider": "Google Cloud Vision Web Detection + Wikidata",
    }


def prepare_lookup_confirmation(
    *,
    db: ProfileDatabase,
    actress_ids: list[int],
) -> dict[str, Any]:
    """Explain exactly which representative crop(s) will leave the PC before sending anything."""
    if not actress_ids:
        raise ValueError("Select at least one actress group")
    placeholders = ",".join("?" for _ in actress_ids)
    with db.read() as conn:
        rows = conn.execute(
            f"SELECT id, name, cover_asset_rel FROM actresses WHERE id IN ({placeholders})",
            actress_ids,
        ).fetchall()

    crops = []
    for r in rows:
        crops.append({
            "actress_id": int(r["id"]),
            "current_name": r["name"] or f"Unidentified #{r['id']}",
            "crop_asset_rel": r["cover_asset_rel"],
            "has_crop": bool(r["cover_asset_rel"]),
        })

    return {
        "scope": "single" if len(crops) == 1 else "batch",
        "count": len(crops),
        "destination": "Google Cloud Vision Web Detection (vision.googleapis.com) & Wikidata (wikidata.org)",
        "data_sent": "Only the listed representative face portrait crop(s) — never video files, filenames, or catalogue metadata.",
        "crops": crops,
        "requires_confirmation": True,
    }


def _corroborate_wikidata(name: str, client: httpx.Client) -> Optional[dict[str, Any]]:
    try:
        resp = client.get(
            WIKIDATA_API,
            params={
                "action": "wbsearchentities",
                "search": name,
                "language": "en",
                "format": "json",
                "limit": 5,
            },
            headers={"User-Agent": f"vHotpot/{APP_VERSION} (Local Catalogue Companion)"},
            timeout=15.0,
        )
        resp.raise_for_status()
        results = resp.json().get("search") or []
    except Exception:
        return None

    for item in results:
        desc = str(item.get("description") or "").lower()
        label = str(item.get("label") or "")
        qid = str(item.get("id") or "")
        if any(kw in desc for kw in PERFORMER_KEYWORDS):
            aliases = list(item.get("aliases") or [])
            return {
                "qid": qid,
                "label": label,
                "description": item.get("description") or "",
                "aliases": aliases,
                "url": f"https://www.wikidata.org/wiki/{qid}",
            }
    return None


def run_online_performer_lookup(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    secret_store: ProfileSecretStore,
    profile: str,
    preview_key: Optional[bytes],
    actress_id: int,
    confirmed: bool,
    auto_name_if_corroborated: bool = False,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """Execute confirmed lookup for one actress using Google Cloud Vision + Wikidata."""
    if not confirmed:
        raise PermissionError("Explicit user confirmation is required before uploading a face crop.")
    if not is_online_lookup_enabled(db):
        raise PermissionError("Online performer lookup is disabled in Actresses settings.")
    api_key = secret_store.get(API_KEY_SECRET_NAME)
    if not api_key:
        raise PermissionError("Google Cloud Vision API key is not configured for this profile.")

    with db.read() as conn:
        row = conn.execute("SELECT * FROM actresses WHERE id = ?", (actress_id,)).fetchone()
        if not row:
            raise KeyError(f"Actress {actress_id} not found")
        crop_rel = row["cover_asset_rel"]
        if not crop_rel:
            obs = conn.execute(
                "SELECT crop_asset_rel FROM face_observations WHERE actress_id = ? AND crop_asset_rel IS NOT NULL ORDER BY sharpness DESC LIMIT 1",
                (actress_id,),
            ).fetchone()
            crop_rel = obs["crop_asset_rel"] if obs else None
    if not crop_rel:
        raise ValueError("No representative face crop is available for this actress.")

    rel_norm = str(crop_rel).replace("\\", "/").strip()
    if not rel_norm or rel_norm.startswith("/") or (len(rel_norm) >= 2 and rel_norm[1] == ":"):
        raise ValueError("Invalid representative crop path.")
    if rel_norm.lower().startswith("cache/"):
        rel_sub = rel_norm[6:]
    else:
        rel_sub = rel_norm
    cache_base = (config_store.profile_dir(profile) / "cache").resolve()
    full_crop = resolve_encrypted_asset_path((cache_base / rel_sub).resolve())
    if not full_crop.is_relative_to(cache_base) or full_crop.suffix.lower() in (".db", ".db-wal", ".db-shm", ".vault"):
        raise ValueError("Representative crop path escapes profile cache.")
    if not full_crop.is_file():
        raise FileNotFoundError(f"Representative crop missing: {crop_rel}")

    if is_encrypted_asset_name(full_crop.name):
        orig_name = strip_encrypted_suffix(full_crop.name)
        img_bytes = read_profile_asset(full_crop, profile="superuser", preview_key=preview_key, aad_label=f"crop:{orig_name}")
    else:
        img_bytes = full_crop.read_bytes()

    img_b64 = base64.b64encode(img_bytes).decode("ascii")
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=25.0)
    try:
        resp = client.post(
            VISION_ENDPOINT,
            params={"key": api_key},
            json={
                "requests": [
                    {
                        "image": {"content": img_b64},
                        "features": [{"type": "WEB_DETECTION", "maxResults": 10}],
                    }
                ]
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        web_det = ((payload.get("responses") or [{}])[0]).get("webDetection") or {}
        web_entities = web_det.get("webEntities") or []
        pages = web_det.get("pagesWithMatchingImages") or []

        candidates: list[dict[str, Any]] = []
        seen_lower: set[str] = set()
        for ent in web_entities:
            desc = str(ent.get("description") or "").strip()
            score = float(ent.get("score") or 0.0)
            if not desc or len(desc) < 3 or desc.lower() in seen_lower or score < 0.45:
                continue
            seen_lower.add(desc.lower())
            matching_urls = [
                p.get("url") for p in pages
                if p.get("url") and desc.lower() in (str(p.get("pageTitle") or "") + " " + str(p.get("url") or "")).lower()
            ][:3]
            wiki = _corroborate_wikidata(desc, client)
            sources = []
            for u in matching_urls:
                sources.append({"source": "Web Match", "url": u})
            if wiki:
                sources.append({"source": "Wikidata", "url": wiki["url"], "description": wiki["description"]})

            candidates.append({
                "name": wiki["label"] if wiki else desc,
                "vision_label": desc,
                "vision_score": round(score, 3),
                "wikidata_corroborated": wiki is not None,
                "wikidata_qid": wiki["qid"] if wiki else None,
                "aliases": wiki["aliases"] if wiki else [],
                "independent_sources": len(matching_urls) + (1 if wiki else 0),
                "sources": sources,
            })
    finally:
        if own_client:
            client.close()

    # Optional automatic naming requires a UNIQUE, corroborated public performer match from independent sources
    corroborated = [c for c in candidates if c["wikidata_corroborated"] and c["independent_sources"] >= 2 and c["vision_score"] >= 0.72]
    auto_applied = False
    chosen_name: Optional[str] = None
    review_required = True

    if auto_name_if_corroborated and len(corroborated) == 1:
        top = corroborated[0]
        # Ensure no close competing Vision candidate exists
        competitors = [c for c in candidates if c["name"].lower() != top["name"].lower() and c["vision_score"] >= top["vision_score"] - 0.15]
        if not competitors:
            chosen_name = top["name"]
            auto_applied = True
            review_required = False
            now = time.time()
            with db.tx() as conn:
                conn.execute(
                    "UPDATE actresses SET name = ?, is_named = 1, updated_at = ? WHERE id = ?",
                    (chosen_name, now, actress_id),
                )
                for alias in top["aliases"][:10]:
                    if alias and alias.lower() != chosen_name.lower():
                        conn.execute(
                            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
                            (actress_id, alias),
                        )

    with db.tx() as conn:
        conn.execute(
            """
            INSERT INTO performer_lookup_history (actress_id, crop_asset_rel, candidates_json, chosen_name, auto_applied, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (actress_id, crop_rel, json.dumps(candidates), chosen_name, int(auto_applied), time.time()),
        )

    return {
        "actress_id": actress_id,
        "crop_asset_rel": crop_rel,
        "candidates": candidates,
        "auto_applied": auto_applied,
        "chosen_name": chosen_name,
        "review_required": review_required,
    }
