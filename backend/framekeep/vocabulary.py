"""Controlled vocabulary with synonyms, provenance, and strict visual-inference exclusions.

Rules from specification:
- Covers both ordinary video content and common adult-catalogue terms (POV/point of view,
  solo, amateur, professional, webcam, compilation, cosplay, lingerie, roleplay,
  fetish/BDSM, and established act or production labels).
- Uses explicit filename/folder metadata for labels a visual model cannot reliably establish.
- Distinguishes user-entered ('manual'), metadata-derived ('metadata'), and visually-detected ('visual').
- Strictly excludes age, ethnicity, orientation, and consent from visual inference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


EXCLUDED_VISUAL_CATEGORIES = frozenset({"age", "ethnicity", "orientation", "consent"})


@dataclass(frozen=True)
class VocabEntry:
    canonical: str
    category: str                  # production | format | setting | attire | theme | general | act
    synonyms: tuple[str, ...]
    visual_prompts: tuple[str, ...]  # Empty tuple => metadata/manual ONLY (never visually inferred!)
    allow_visual: bool = True
    allow_metadata: bool = True


CONTROLLED_VOCABULARY: tuple[VocabEntry, ...] = (
    # Production & camera style
    VocabEntry(
        canonical="POV",
        category="production",
        synonyms=("point of view", "first person", "pov"),
        visual_prompts=("first person point of view camera perspective video", "POV camera angle"),
    ),
    VocabEntry(
        canonical="Solo",
        category="production",
        synonyms=("solo", "single performer", "one person"),
        visual_prompts=("single person alone on camera portrait video", "solo performance"),
    ),
    VocabEntry(
        canonical="Amateur",
        category="production",
        synonyms=("amateur", "homemade", "self-shot", "home video"),
        visual_prompts=("casual handheld home video natural bedroom lighting", "amateur self-shot video"),
    ),
    VocabEntry(
        canonical="Professional",
        category="production",
        synonyms=("professional", "studio", "commercial", "hd studio"),
        visual_prompts=("professional studio lighting cinema camera production", "polished studio video"),
    ),
    VocabEntry(
        canonical="Webcam",
        category="production",
        synonyms=("webcam", "camshow", "livestream", "live cam"),
        visual_prompts=("fixed desktop webcam view bedroom desk computer stream", "webcam broadcast"),
    ),
    VocabEntry(
        canonical="Compilation",
        category="format",
        synonyms=("compilation", "pmv", "best of", "montage"),
        visual_prompts=(),  # Metadata/multi-cut detection rather than single-frame visual guess
        allow_visual=False,
    ),
    VocabEntry(
        canonical="VR",
        category="format",
        synonyms=("vr", "180vr", "360vr", "sbs", "oculus", "virtual reality"),
        visual_prompts=("side by side stereoscopic virtual reality fisheye frame",),
    ),
    VocabEntry(
        canonical="Behind the Scenes",
        category="production",
        synonyms=("bts", "behind the scenes", "making of"),
        visual_prompts=("camera crew film set lighting rig interview microphone",),
    ),
    # Attire & theme
    VocabEntry(
        canonical="Cosplay",
        category="theme",
        synonyms=("cosplay", "anime costume", "character costume"),
        visual_prompts=("person wearing theatrical cosplay costume and wig", "cosplay outfit"),
    ),
    VocabEntry(
        canonical="Lingerie",
        category="attire",
        synonyms=("lingerie", "lace", "stockings", "garter", "corset", "fishnets"),
        visual_prompts=("person wearing lace lingerie stockings or corset", "lingerie fashion"),
    ),
    VocabEntry(
        canonical="Swimwear",
        category="attire",
        synonyms=("bikini", "swimsuit", "swimwear", "poolside"),
        visual_prompts=("person wearing bikini or swimsuit by pool or beach",),
    ),
    VocabEntry(
        canonical="Roleplay",
        category="theme",
        synonyms=("roleplay", "role play", "uniform"),
        visual_prompts=("theatrical roleplay costume uniform office or nurse outfit",),
    ),
    VocabEntry(
        canonical="Fetish / BDSM",
        category="theme",
        synonyms=("fetish", "bdsm", "bondage", "latex", "domination", "shibari"),
        visual_prompts=("latex leather harness rope bondage aesthetic", "fetish latex outfit"),
    ),
    VocabEntry(
        canonical="Glamour",
        category="theme",
        synonyms=("glamour", "boudoir", "artistic", "erotica"),
        visual_prompts=("soft boudoir glamour portrait warm lighting",),
    ),
    # Established production / act labels (metadata-derived where visual models cannot reliably establish)
    VocabEntry(
        canonical="Massage",
        category="act",
        synonyms=("massage", "oil massage", "oiled"),
        visual_prompts=("spa massage table oil skincare relaxation setting",),
    ),
    VocabEntry(
        canonical="Striptease",
        category="act",
        synonyms=("striptease", "strip", "burlesque"),
        visual_prompts=("stage dance burlesque striptease performance",),
    ),
    VocabEntry(
        canonical="Group",
        category="production",
        synonyms=("group", "threesome", "foursome", "orgy", "multi-performer"),
        visual_prompts=(),  # Reliable via metadata or multi-face count, not coarse visual classifier
        allow_visual=False,
    ),
    VocabEntry(
        canonical="Couple",
        category="production",
        synonyms=("couple", "duo", "two-person"),
        visual_prompts=(),
        allow_visual=False,
    ),
    # Content classification & adult-movie explicitness labels
    VocabEntry(
        canonical="Explicit",
        category="content",
        synonyms=("nsfw", "adult", "explicit content", "xxx"),
        visual_prompts=("explicit adult scene",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Suggestive",
        category="content",
        synonyms=("suggestive", "ecchi", "tease", "softcore"),
        visual_prompts=("suggestive sensual scene",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="General",
        category="content",
        synonyms=("sfw", "non-explicit"),
        visual_prompts=("general non-explicit video",),
        allow_visual=True,
        allow_metadata=True,
    ),
    # Established production / act labels (StashTag 28 live-action classes + core act terms)
    VocabEntry(
        canonical="Hardcore",
        category="act",
        synonyms=("hardcore",),
        visual_prompts=("explicit hardcore adult scene",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Oral",
        category="act",
        synonyms=("oral", "bj", "blowjob"),
        visual_prompts=("oral sex scene",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Anal",
        category="act",
        synonyms=("anal",),
        visual_prompts=("anal sex scene",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="69",
        category="act",
        synonyms=("sixty-nine", "sixty nine"),
        visual_prompts=("69 position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Ass Licking",
        category="act",
        synonyms=("ass_licking", "rimming", "anilingus"),
        visual_prompts=("ass licking",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Ball Licking",
        category="act",
        synonyms=("ball_licking",),
        visual_prompts=("ball licking",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Blow Job",
        category="act",
        synonyms=("blow_job", "fellatio"),
        visual_prompts=("blow job",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Butter Churner",
        category="act",
        synonyms=("butter_churner",),
        visual_prompts=("butter churner position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Cowgirl",
        category="act",
        synonyms=("cowgirl position",),
        visual_prompts=("cowgirl position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Cumshot",
        category="act",
        synonyms=("facial", "creampie"),
        visual_prompts=("cumshot",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Dildo",
        category="act",
        synonyms=("sex toy", "vibrator"),
        visual_prompts=("dildo sex toy",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Doggy Style",
        category="act",
        synonyms=("doggy_style", "doggystyle"),
        visual_prompts=("doggy style position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Double Penetration",
        category="act",
        synonyms=("double_penetration", "dp"),
        visual_prompts=("double penetration",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Face Fuck",
        category="act",
        synonyms=("face_fuck", "deepthroat"),
        visual_prompts=("face fuck",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Face Sitting",
        category="act",
        synonyms=("face_sitting", "facesitting"),
        visual_prompts=("face sitting",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Fingering",
        category="act",
        synonyms=("fingered",),
        visual_prompts=("fingering",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Flatiron",
        category="act",
        synonyms=("flatiron position",),
        visual_prompts=("flatiron position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Gape",
        category="act",
        synonyms=("gaping",),
        visual_prompts=("gape",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Hand Job",
        category="act",
        synonyms=("hand_job", "handjob", "hj"),
        visual_prompts=("hand job",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Kissing",
        category="act",
        synonyms=("kiss", "makeout"),
        visual_prompts=("kissing",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Kneeling",
        category="act",
        synonyms=("kneel",),
        visual_prompts=("kneeling",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Missionary",
        category="act",
        synonyms=("missionary position",),
        visual_prompts=("missionary position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Pussy Licking",
        category="act",
        synonyms=("pussy_licking", "cunnilingus"),
        visual_prompts=("pussy licking",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Reverse Cowgirl",
        category="act",
        synonyms=("reverse_cowgirl",),
        visual_prompts=("reverse cowgirl position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Scissoring",
        category="act",
        synonyms=("trib", "tribbing"),
        visual_prompts=("scissoring",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Seashell",
        category="act",
        synonyms=("seashell position",),
        visual_prompts=("seashell position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Side Fuck",
        category="act",
        synonyms=("side_fuck", "spooning"),
        visual_prompts=("side fuck spooning position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Table Top",
        category="act",
        synonyms=("table_top", "tabletop"),
        visual_prompts=("table top position",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Tit Job",
        category="act",
        synonyms=("tit_job", "titjob", "paizuri"),
        visual_prompts=("tit job",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Vaginal Penetration",
        category="act",
        synonyms=("vaginal_penetration", "vaginal"),
        visual_prompts=("vaginal penetration",),
        allow_visual=True,
        allow_metadata=True,
    ),
    VocabEntry(
        canonical="Footwear / Heels",
        category="attire",
        synonyms=("heels", "high heels", "boots", "nylons"),
        visual_prompts=("person wearing high heels or knee high boots",),
    ),
    # Ordinary / general content
    VocabEntry(
        canonical="Outdoor",
        category="setting",
        synonyms=("outdoor", "outdoors", "nature", "beach", "park", "street"),
        visual_prompts=("outdoor sunlight trees beach sky or street background",),
    ),
    VocabEntry(
        canonical="Indoor",
        category="setting",
        synonyms=("indoor", "bedroom", "living room", "hotel", "bathroom", "kitchen"),
        visual_prompts=("indoor room bedroom sofa hotel interior",),
    ),
    VocabEntry(
        canonical="Shower / Bath",
        category="setting",
        synonyms=("shower", "bath", "bathtub", "jacuzzi", "hot tub"),
        visual_prompts=("bathroom tiled shower water droplets or bathtub",),
    ),
    VocabEntry(
        canonical="Fitness",
        category="general",
        synonyms=("fitness", "workout", "gym", "yoga", "athletic", "sportswear"),
        visual_prompts=("gym workout yoga mat athletic sportswear",),
    ),
    VocabEntry(
        canonical="Dance",
        category="general",
        synonyms=("dance", "dancing", "choreography", "pole dance", "music video"),
        visual_prompts=("person dancing studio mirror choreography",),
    ),
    VocabEntry(
        canonical="Music",
        category="general",
        synonyms=("music", "concert", "live music", "acoustic", "singing"),
        visual_prompts=("musical instrument microphone concert stage performance",),
    ),
    VocabEntry(
        canonical="Travel",
        category="general",
        synonyms=("travel", "vlog", "vacation", "resort", "city tour"),
        visual_prompts=("travel scenery cityscape ocean resort landscape",),
    ),
    VocabEntry(
        canonical="Tutorial / Documentary",
        category="general",
        synonyms=("tutorial", "documentary", "lecture", "how-to", "podcast"),
        visual_prompts=("presenter speaking to camera desk microphone studio interview",),
    ),
)

_SYNONYM_MAP: dict[str, VocabEntry] = {}
for _entry in CONTROLLED_VOCABULARY:
    _SYNONYM_MAP[_entry.canonical.lower()] = _entry
for _entry in CONTROLLED_VOCABULARY:
    for _syn in _entry.synonyms:
        key = _syn.lower()
        # Canonical labels always win over another entry's synonym.
        if key not in _SYNONYM_MAP:
            _SYNONYM_MAP[key] = _entry

_METADATA_SEPARATORS = re.compile(r"[\s_\-./\\]+")


def _normalize_metadata_text(text: str) -> str:
    return _METADATA_SEPARATORS.sub(" ", text.lower()).strip()


def _build_metadata_patterns() -> tuple[tuple[VocabEntry, str, str, re.Pattern[str]], ...]:
    patterns: list[tuple[VocabEntry, str, str, re.Pattern[str]]] = []
    seen: set[tuple[str, str]] = set()
    for entry in CONTROLLED_VOCABULARY:
        if not entry.allow_metadata:
            continue
        for token in (entry.canonical.lower(), *entry.synonyms):
            norm = _normalize_metadata_text(token)
            # Bare numbers are usually sequence indexes or dates in filenames.
            if not norm or norm.isdigit() or (entry.canonical, norm) in seen:
                continue
            seen.add((entry.canonical, norm))
            patterns.append((entry, token, norm, re.compile(r"(?<![a-z0-9])" + re.escape(norm) + r"(?![a-z0-9])")))
    # Longest phrases claim their span first, so "non explicit" does not also match "explicit".
    patterns.sort(key=lambda item: -len(item[2]))
    return tuple(patterns)


_METADATA_PATTERNS = _build_metadata_patterns()


# Terms explicitly outside visual inference (age, ethnicity, orientation, consent).
# Visual pipelines filter these out even if a generative vision model mentions them!
_FORBIDDEN_VISUAL_PATTERNS = re.compile(
    r"\b("
    r"teen|underage|minor|young|old|elderly|milf|mature|college|schoolgirl|age|\d{2}\s*yo|"
    r"asian|ebony|black|white|latina|hispanic|indian|arab|caucasian|blonde|japanese|korean|chinese|european|interracial|ethnicity|race|"
    r"lesbian|gay|straight|bisexual|trans|queer|orientation|"
    r"consent|consensual|non-consensual|forced|coerced|real\s+amateur\s+consent"
    r")\b",
    re.IGNORECASE,
)


def canonicalize_tag(raw_tag: str) -> str:
    """Map synonym or variant to controlled vocabulary canonical label when known."""
    cleaned = re.sub(r"\s+", " ", raw_tag.strip())
    if not cleaned:
        return ""
    entry = _SYNONYM_MAP.get(cleaned.lower())
    return entry.canonical if entry else cleaned


def is_allowed_visual_tag(tag: str) -> bool:
    """Return False if a tag falls into excluded visual-inference categories."""
    if not tag or not tag.strip():
        return False
    if _FORBIDDEN_VISUAL_PATTERNS.search(tag):
        return False
    entry = _SYNONYM_MAP.get(tag.strip().lower())
    if entry is not None:
        if entry.category in EXCLUDED_VISUAL_CATEGORIES:
            return False
        return entry.allow_visual
    return True


def visual_vocabulary_entries(*, include_adult_acts: bool = False) -> list[VocabEntry]:
    return [
        e for e in CONTROLLED_VOCABULARY
        if e.allow_visual
        and e.visual_prompts
        and e.category not in EXCLUDED_VISUAL_CATEGORIES
        and (include_adult_acts or e.category not in ("act", "content"))
    ]


def _metadata_search_parts(file_path: str, folder_path: str = "") -> list[str]:
    """Return the filename stem + relative folders, excluding the source-root path itself."""
    path = Path(file_path)
    parts = [path.stem]
    if folder_path:
        try:
            rel_parent = path.resolve().parent.relative_to(Path(folder_path).resolve())
            parts.extend(rel_parent.parts)
        except Exception:
            parent_name = path.parent.name
            if parent_name:
                parts.append(parent_name)
    elif path.parent.name:
        parts.append(path.parent.name)
    return parts


def extract_metadata_tags(file_path: str, folder_path: str = "") -> list[dict[str, object]]:
    """Extract metadata-derived controlled vocabulary terms from explicit filename/folder tokens."""
    text_lower = " | ".join(_normalize_metadata_text(part) for part in _metadata_search_parts(file_path, folder_path))
    matched: dict[str, dict[str, object]] = {}
    claimed: list[tuple[int, int]] = []

    for entry, token, norm, pattern in _METADATA_PATTERNS:
        if norm not in text_lower:
            continue
        for m in pattern.finditer(text_lower):
            start, end = m.span()
            if any(start < c_end and end > c_start for c_start, c_end in claimed):
                continue
            claimed.append((start, end))
            if entry.canonical not in matched:
                matched[entry.canonical] = {
                    "tag": entry.canonical,
                    "source": "metadata",
                    "confidence": 0.92,
                    "matched_term": token,
                    "category": entry.category,
                }
    return [matched[e.canonical] for e in CONTROLLED_VOCABULARY if e.canonical in matched]


def serialize_vocabulary() -> list[dict[str, object]]:
    return [
        {
            "canonical": e.canonical,
            "category": e.category,
            "synonyms": list(e.synonyms),
            "allow_visual": e.allow_visual,
            "allow_metadata": e.allow_metadata,
        }
        for e in CONTROLLED_VOCABULARY
    ]
