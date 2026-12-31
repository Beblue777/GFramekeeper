"""Cryptographic primitives for Framekeep.

Provides:
- Argon2id salted slow key derivation for Super User unlock & companion login passwords.
- HKDF-SHA256 domain-separated subkeys (SQLCipher DB key, AES-256-GCM preview key, vault key).
- Authenticated encryption (AES-256-GCM) for Super User previews, thumbnails, face crops,
  and screenshot sheets so private previews are never written in plaintext on disk.
- Per-profile isolated secret vault (DPAPI on Windows for Default, AES-GCM vault key for Super User).
- Self-signed LAN TLS certificate generation with SHA-256 certificate & SPKI pin computation.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wintypes
import datetime
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from argon2 import PasswordHasher, Type as Argon2Type
from argon2.exceptions import VerifyMismatchError
from argon2.low_level import hash_secret_raw
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

VHENC_MAGIC = b"VHENC1\x00\x00"  # 8-byte header
LEGACY_VHENC_MAGIC = b"FKENC1\x00\x00"
ENC_SUFFIX = ".vhenc"
LEGACY_ENC_SUFFIX = ".fkenc"
NONCE_LEN = 12


def is_encrypted_asset_name(name: str) -> bool:
    return name.endswith(ENC_SUFFIX) or name.endswith(LEGACY_ENC_SUFFIX)


def strip_encrypted_suffix(name: str) -> str:
    if name.endswith(ENC_SUFFIX):
        return name[: -len(ENC_SUFFIX)]
    if name.endswith(LEGACY_ENC_SUFFIX):
        return name[: -len(LEGACY_ENC_SUFFIX)]
    return name


def resolve_encrypted_asset_path(path: Path) -> Path:
    """Return the on-disk asset, accepting current `.vhenc` and legacy `.fkenc` names."""
    if path.is_file():
        return path
    if is_encrypted_asset_name(path.name):
        plain = path.with_name(strip_encrypted_suffix(path.name))
        for candidate in (
            Path(str(plain) + ENC_SUFFIX),
            Path(str(plain) + LEGACY_ENC_SUFFIX),
            plain,
        ):
            if candidate.is_file():
                return candidate
        return path
    for suffix in (ENC_SUFFIX, LEGACY_ENC_SUFFIX):
        candidate = Path(str(path) + suffix)
        if candidate.is_file():
            return candidate
    return path


@dataclass(frozen=True)
class ProfileKeys:
    db_key_hex: str          # 64-char hex for SQLCipher PRAGMA key = "x'...'"
    preview_key: bytes       # 32-byte AES-256-GCM key for thumbnails/crops/sheets
    vault_key: bytes         # 32-byte AES-256-GCM key for profile secrets
    verifier_b64: str        # Base64 verifier stored in config for password check


def generate_salt(length: int = 16) -> bytes:
    return secrets.token_bytes(length)


def derive_superuser_keys(
    password: str,
    salt: bytes,
    *,
    time_cost: int = 3,
    memory_cost: int = 65536,
    parallelism: int = 2,
) -> ProfileKeys:
    """Derive domain-separated keys from password using Argon2id + HKDF-SHA256."""
    if not password:
        raise ValueError("Super User password must not be empty")
    master = hash_secret_raw(
        secret=password.encode("utf-8"),
        salt=salt,
        time_cost=time_cost,
        memory_cost=memory_cost,
        parallelism=parallelism,
        hash_len=32,
        type=Argon2Type.ID,
    )

    def _expand(info: bytes) -> bytes:
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            info=info,
        ).derive(master)

    db_key = _expand(b"framekeep-superuser-sqlcipher-v1")
    preview_key = _expand(b"framekeep-superuser-preview-aesgcm-v1")
    vault_key = _expand(b"framekeep-superuser-secret-vault-v1")
    verifier = _expand(b"framekeep-superuser-verifier-v1")
    return ProfileKeys(
        db_key_hex=db_key.hex(),
        preview_key=preview_key,
        vault_key=vault_key,
        verifier_b64=base64.b64encode(verifier).decode("ascii"),
    )


def verify_superuser_verifier(candidate: ProfileKeys, expected_verifier_b64: str) -> bool:
    return hmac.compare_digest(candidate.verifier_b64.encode("ascii"), expected_verifier_b64.encode("ascii"))


_PASSWORD_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2, hash_len=32, salt_len=16)


def hash_login_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_login_password(password: str, encoded_hash: str) -> bool:
    if not encoded_hash:
        return False
    try:
        return _PASSWORD_HASHER.verify(encoded_hash, password)
    except (VerifyMismatchError, Exception):
        return False


def encrypt_preview_bytes(plaintext: bytes, key: bytes, aad: bytes = b"") -> bytes:
    nonce = secrets.token_bytes(NONCE_LEN)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return VHENC_MAGIC + nonce + ct


def decrypt_preview_bytes(blob: bytes, key: bytes, aad: bytes = b"") -> bytes:
    magic = VHENC_MAGIC if blob.startswith(VHENC_MAGIC) else LEGACY_VHENC_MAGIC if blob.startswith(LEGACY_VHENC_MAGIC) else b""
    if not magic or len(blob) < len(magic) + NONCE_LEN + 16:
        raise ValueError("Invalid encrypted preview payload")
    nonce = blob[len(magic) : len(magic) + NONCE_LEN]
    ct = blob[len(magic) + NONCE_LEN :]
    return AESGCM(key).decrypt(nonce, ct, aad)


def write_profile_asset(
    path: Path,
    raw_bytes: bytes,
    *,
    profile: str,
    preview_key: Optional[bytes],
    aad_label: str = "",
    fsync: bool = False,
) -> Path:
    """Write a preview/crop/sheet atomically. Encrypts automatically for Super User.

    `fsync=False` avoids 80-120 synchronous NTFS flush barriers per video for regenerable
    cache crops/previews while still performing atomic temp-file + `os.replace`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if profile == "superuser":
        if not preview_key:
            raise PermissionError("Super User preview encryption key is required")
        plain = path.with_name(strip_encrypted_suffix(path.name)) if is_encrypted_asset_name(path.name) else path
        target = plain if plain.suffix == ENC_SUFFIX else Path(str(plain) + ENC_SUFFIX)
        aad = f"superuser:{aad_label or target.name}".encode("utf-8")
        payload = encrypt_preview_bytes(raw_bytes, preview_key, aad=aad)
    else:
        target = path
        payload = raw_bytes

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def _fallback_aad_candidates(path: Path, aad_label: str) -> list[bytes]:
    """Build deterministic AAD candidates for legacy/renamed Super User assets."""
    orig_name = strip_encrypted_suffix(path.name)
    labels: list[str] = []
    if aad_label:
        labels.append(aad_label)
    if orig_name.startswith("v") and "_" in orig_name:
        vid_part = orig_name[1:].split("_", 1)[0]
        if vid_part.isdigit():
            labels.extend([f"thumb:{vid_part}:{orig_name}", f"still:{vid_part}:{orig_name}"])
    if orig_name.startswith("video_") and "_" in orig_name[6:]:
        vid_part = orig_name[6:].split("_", 1)[0]
        if vid_part.isdigit():
            labels.extend([f"sheet:{vid_part}:{orig_name}", f"sheet_preview:{vid_part}:{orig_name}"])
    labels.extend([orig_name, path.name, f"crop:{orig_name}", f"legacy:{orig_name}"])

    seen: set[bytes] = set()
    out: list[bytes] = []
    for lbl in labels:
        encoded = f"superuser:{lbl}".encode("utf-8")
        if encoded not in seen:
            seen.add(encoded)
            out.append(encoded)
    return out


def read_profile_asset(
    path: Path,
    *,
    profile: str,
    preview_key: Optional[bytes],
    aad_label: str = "",
) -> bytes:
    """Read a preview/crop/sheet. Decrypts in memory for Super User."""
    raw = path.read_bytes()
    if profile == "superuser" or path.suffix in {ENC_SUFFIX, LEGACY_ENC_SUFFIX} or raw.startswith(VHENC_MAGIC) or raw.startswith(LEGACY_VHENC_MAGIC):
        if not preview_key:
            raise PermissionError("Super User preview key required to decrypt private asset")
        last_exc: Optional[Exception] = None
        for aad in _fallback_aad_candidates(path, aad_label):
            try:
                return decrypt_preview_bytes(raw, preview_key, aad=aad)
            except Exception as exc:
                last_exc = exc
        raise last_exc or ValueError("Invalid encrypted preview payload")
    return raw


# ---- Windows DPAPI helper for Default profile secret vault ----

class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi_protect(data: bytes) -> bytes:
    if os.name != "nt":
        return data
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(data, len(data))
    in_blob = _DATA_BLOB(len(data), buf)
    out_blob = _DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "VHotpotVault", None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(data: bytes) -> bytes:
    if os.name != "nt":
        return data
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(data, len(data))
    in_blob = _DATA_BLOB(len(data), buf)
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


class ProfileSecretStore:
    """Profile-isolated encrypted credential store (e.g. Google Cloud Vision API key)."""

    def __init__(self, profile_dir: Path, profile: str, vault_key: Optional[bytes] = None):
        self.profile = profile
        self.vault_key = vault_key
        self.path = profile_dir / "secrets.vault"

    def _load_dict(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        blob = self.path.read_bytes()
        if self.profile == "superuser":
            if not self.vault_key:
                raise PermissionError("Super User vault key required")
            raw = decrypt_preview_bytes(blob, self.vault_key, aad=b"framekeep:superuser:vault")
        else:
            raw = _dpapi_unprotect(blob)
        return json.loads(raw.decode("utf-8"))

    def _save_dict(self, data: dict[str, str]) -> None:
        raw = json.dumps(data, sort_keys=True).encode("utf-8")
        if self.profile == "superuser":
            if not self.vault_key:
                raise PermissionError("Super User vault key required")
            blob = encrypt_preview_bytes(raw, self.vault_key, aad=b"framekeep:superuser:vault")
        else:
            blob = _dpapi_protect(raw)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".vault.", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(blob)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def get(self, key: str) -> Optional[str]:
        return self._load_dict().get(key)

    def set(self, key: str, value: str) -> None:
        d = self._load_dict()
        d[key] = value
        self._save_dict(d)

    def delete(self, key: str) -> None:
        d = self._load_dict()
        if key in d:
            del d[key]
            self._save_dict(d)

    def has(self, key: str) -> bool:
        return bool(self._load_dict().get(key))


# ---- LAN TLS Self-Signed Certificate & Pinning ----

@dataclass(frozen=True)
class TLSCertInfo:
    cert_path: Path
    key_path: Path
    cert_sha256: str   # Colon-less lowercase hex SHA-256 of DER cert
    spki_sha256: str   # Base64 SHA-256 of SubjectPublicKeyInfo (for HPKP/iOS pinning)


def _local_lan_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        import psutil
        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address and not addr.address.startswith("169.254."):
                    ips.add(addr.address)
    except Exception:
        try:
            host = socket.gethostname()
            for info in socket.getaddrinfo(host, None, socket.AF_INET):
                ips.add(info[4][0])
        except Exception:
            pass
    return sorted(ips)


def compute_cert_pins(cert_pem: bytes) -> tuple[str, str]:
    cert = x509.load_pem_x509_certificate(cert_pem)
    cert_der = cert.public_bytes(serialization.Encoding.DER)
    cert_sha256 = hashlib.sha256(cert_der).hexdigest()
    spki_der = cert.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    spki_sha256 = base64.b64encode(hashlib.sha256(spki_der).digest()).decode("ascii")
    return cert_sha256, spki_sha256


def ensure_tls_certificate(tls_dir: Path, extra_ips: Optional[list[str]] = None) -> TLSCertInfo:
    """Create or load the persistent self-signed LAN TLS certificate, keeping SPKI stable across SAN updates."""
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert_path = tls_dir / "vhotpot-lan.crt.pem"
    key_path = tls_dir / "vhotpot-lan.key.pem"
    legacy_cert = tls_dir / "framekeep-lan.crt.pem"
    legacy_key = tls_dir / "framekeep-lan.key.pem"
    if not cert_path.exists() and legacy_cert.exists():
        legacy_cert.replace(cert_path)
    if not key_path.exists() and legacy_key.exists():
        legacy_key.replace(key_path)

    all_ips = set(_local_lan_ips())
    if extra_ips:
        all_ips.update(extra_ips)
    valid_ip_objs: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    for ip_str in all_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            if not ip_obj.is_unspecified:
                valid_ip_objs.add(ip_obj)
        except ValueError:
            pass

    private_key = None
    now = datetime.datetime.now(datetime.timezone.utc)
    if cert_path.exists() and key_path.exists():
        try:
            cert_pem = cert_path.read_bytes()
            cert_obj = x509.load_pem_x509_certificate(cert_pem)
            san_ext = cert_obj.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            existing_ips = set(san_ext.get_values_for_type(x509.IPAddress))
            not_before = cert_obj.not_valid_before_utc if hasattr(cert_obj, "not_valid_before_utc") else cert_obj.not_valid_before.replace(tzinfo=datetime.timezone.utc)
            not_after = cert_obj.not_valid_after_utc if hasattr(cert_obj, "not_valid_after_utc") else cert_obj.not_valid_after.replace(tzinfo=datetime.timezone.utc)
            validity_days = (not_after - not_before).days
            existing_dns = set(san_ext.get_values_for_type(x509.DNSName))
            # Apple HT210176 rejects TLS server certificates issued with >825 days validity.
            if (
                valid_ip_objs.issubset(existing_ips)
                and "vhotpot.local" in existing_dns
                and validity_days <= 820
                and not_after > now + datetime.timedelta(days=30)
            ):
                cert_sha256, spki_sha256 = compute_cert_pins(cert_pem)
                return TLSCertInfo(
                    cert_path=cert_path,
                    key_path=key_path,
                    cert_sha256=cert_sha256,
                    spki_sha256=spki_sha256,
                )
            # Reuse existing private key so SPKI pin stays invariant even if LAN IPs changed or cert renewed!
            private_key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        except Exception:
            private_key = None

    if private_key is None:
        private_key = ec.generate_private_key(ec.SECP256R1())
    hostname = socket.gethostname() or "framekeep-pc"
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.DNSName(hostname),
        x509.DNSName(f"{hostname}.local"),
        x509.DNSName("vhotpot.local"),
        x509.DNSName("gframekeep.local"),
        x509.DNSName("framekeep.local"),
    ]
    for ip_obj in sorted(valid_ip_objs, key=str):
        san_entries.append(x509.IPAddress(ip_obj))

    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "vHotpot Local"),
        x509.NameAttribute(NameOID.COMMON_NAME, f"vHotpot ({hostname})"),
    ])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=730))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    cert_path.write_bytes(cert_pem)
    key_path.write_bytes(key_pem)
    cert_sha256, spki_sha256 = compute_cert_pins(cert_pem)
    return TLSCertInfo(
        cert_path=cert_path,
        key_path=key_path,
        cert_sha256=cert_sha256,
        spki_sha256=spki_sha256,
    )
