"""Section 9.8 verification: Atomic patcher validation, preservation of independent fixes,
idempotency on second run, and refusal of unsupported binaries or modules.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import apply_patch  # noqa: E402
import create_patch  # noqa: E402
from vhotpot import APP_VERSION  # noqa: E402


def test_atomic_patcher_validates_preserves_independent_fixes_is_idempotent_and_refuses_unsupported(tmp_path: Path):
    patch_zip = tmp_path / f"vHotpot-{APP_VERSION}-patch.zip"
    create_patch.build_patch_zip(patch_zip)

    # 1. Create a simulated 0.15.3 installation WITH an independent user/vendor fix already installed
    install_dir = tmp_path / "FramekeepInstall"
    (install_dir / "backend" / "vhotpot").mkdir(parents=True)
    (install_dir / "backend" / "vhotpot" / "__init__.py").write_text('APP_VERSION = "0.15.3"\n', encoding="utf-8")
    (install_dir / "backend" / "vhotpot" / "independent_fix.py").write_text("# Independent hotfix\nFIXED = True\n", encoding="utf-8")
    (install_dir / "VERSION.json").write_text(
        json.dumps({"version": "0.15.3", "applied_patches": ["hotfix-independent-001"]}),
        encoding="utf-8",
    )

    # First run applies cleanly
    res1 = apply_patch.apply_patch_zip(patch_zip, install_dir)
    assert res1["status"] == "applied"
    assert res1["target_version"] == APP_VERSION
    assert res1["updated_files"] >= 10
    # Independent fix file AND independent patch history are strictly preserved!
    assert (install_dir / "backend" / "vhotpot" / "independent_fix.py").read_text(encoding="utf-8").endswith("FIXED = True\n")
    ver_doc = json.loads((install_dir / "VERSION.json").read_text(encoding="utf-8"))
    assert ver_doc["version"] == APP_VERSION
    assert "hotfix-independent-001" in ver_doc["applied_patches"]
    assert f"vhotpot-{APP_VERSION}-cumulative" in ver_doc["applied_patches"]

    # Second run is completely idempotent!
    res2 = apply_patch.apply_patch_zip(patch_zip, install_dir)
    assert res2["status"] == "already_applied"
    assert res2["updated_files"] == 0

    # 2. Refuses incompatible version cleanly without touching files
    old_dir = tmp_path / "OldInstall"
    (old_dir / "backend" / "vhotpot").mkdir(parents=True)
    (old_dir / "backend" / "vhotpot" / "__init__.py").write_text('APP_VERSION = "0.11.0"\n', encoding="utf-8")
    (old_dir / "VERSION.json").write_text(json.dumps({"version": "0.11.0"}), encoding="utf-8")
    with pytest.raises(apply_patch.PatchCompatibilityError, match="Incompatible installed version"):
        apply_patch.apply_patch_zip(patch_zip, old_dir)
    assert '0.11.0' in (old_dir / "backend" / "vhotpot" / "__init__.py").read_text(encoding="utf-8")

    # 3. Refuses unsupported binary/module cleanly
    bad_dir = tmp_path / "UnsupportedModInstall"
    (bad_dir / "backend" / "vhotpot").mkdir(parents=True)
    (bad_dir / "backend" / "vhotpot" / "__init__.py").write_text('APP_VERSION = "0.15.2"\n', encoding="utf-8")
    (bad_dir / "VERSION.json").write_text(json.dumps({"version": "0.15.2"}), encoding="utf-8")
    (bad_dir / "legacy_v012_monolith.dll").write_bytes(b"MZ_UNSUPPORTED")
    with pytest.raises(apply_patch.PatchCompatibilityError, match="unsupported binary or module"):
        apply_patch.apply_patch_zip(patch_zip, bad_dir)

    # 4. Refuses base-hash mismatch on strict binary patch
    strict_zip = tmp_path / "strict_bin.zip"
    good_payload = b"NEW_BINARY_BYTES"
    with zipfile.ZipFile(strict_zip, "w") as zf:
        zf.writestr("payload/vhotpot.exe", good_payload)
        zf.writestr("patch_manifest.json", json.dumps({
            "patch_id": "bin-test",
            "target_version": "0.15.3",
            "compatible_base_versions": ["0.15.2"],
            "required_markers": ["vhotpot.exe"],
            "files": [{
                "rel_path": "vhotpot.exe",
                "new_sha256": hashlib.sha256(good_payload).hexdigest(),
                "allowed_base_sha256": [hashlib.sha256(b"EXPECTED_BASE_EXE").hexdigest()],
            }],
        }))
    unrecognized_bin_dir = tmp_path / "UnrecognizedBin"
    unrecognized_bin_dir.mkdir()
    (unrecognized_bin_dir / "vhotpot.exe").write_bytes(b"TAMPERED_OR_OTHER_BINARY")
    (unrecognized_bin_dir / "VERSION.json").write_text(json.dumps({"version": "0.15.2"}), encoding="utf-8")
    with pytest.raises(apply_patch.PatchCompatibilityError, match="Unsupported or modified binary"):
        apply_patch.apply_patch_zip(strict_zip, unrecognized_bin_dir)
    assert (unrecognized_bin_dir / "vhotpot.exe").read_bytes() == b"TAMPERED_OR_OTHER_BINARY"


def test_patcher_upgrades_legacy_framekeep_install_to_vhotpot(tmp_path: Path):
    patch_zip = tmp_path / f"vHotpot-{APP_VERSION}-patch.zip"
    create_patch.build_patch_zip(patch_zip)

    install_dir = tmp_path / "GFramekeepInstall"
    (install_dir / "backend" / "framekeep").mkdir(parents=True)
    (install_dir / "backend" / "framekeep" / "__init__.py").write_text('APP_VERSION = "1.0.8"\n', encoding="utf-8")
    (install_dir / "VERSION.json").write_text(json.dumps({"app": "GFramekeep", "version": "1.0.8"}), encoding="utf-8")

    res = apply_patch.apply_patch_zip(patch_zip, install_dir)
    assert res["status"] == "applied"
    assert (install_dir / "backend" / "vhotpot" / "__init__.py").is_file()
    ver_doc = json.loads((install_dir / "VERSION.json").read_text(encoding="utf-8"))
    assert ver_doc["app"] == "vHotpot"
    assert ver_doc["version"] == APP_VERSION
    assert f"vhotpot-{APP_VERSION}-cumulative" in ver_doc["applied_patches"]
