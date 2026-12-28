"""Framekeep core backend package."""

APP_NAME = "GFramekeep"
APP_VERSION = "1.0.5"
SCHEMA_VERSION = 11
PROFILES = ("default", "superuser")
MIN_DURATION_SECONDS = 120.0
SHEET_THRESHOLD_SECONDS = 2400.0  # 40 minutes
SHEET_INTERVAL_SHORT_SECONDS = 90.0
SHEET_INTERVAL_LONG_SECONDS = 120.0
SHEET_TARGET_LONGEST_SIDE = 640
SHEET_MAX_COLUMNS = 3

VALID_RATINGS = ("Best", "Pretty Good", "Decent", "Kinda Bad")
VALID_PAGE_SIZES = (24, 48, 100, 200)

VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v",
    ".mpeg", ".mpg", ".ts", ".mts", ".m2ts", ".wmv",
})

IMAGE_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp",
})
