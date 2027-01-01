"""Master password + TOTP 2FA authentication and signed session management."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque

import pyotp

from finance.storage import FinanceStore

SESSION_COOKIE_NAME = "visi_fin_session"
_PBKDF2_ITERATIONS = 600_000
_SESSION_TTL_SECONDS = 12 * 3600
_RATE_LIMIT_MAX_ATTEMPTS = 8
_RATE_LIMIT_WINDOW_SECONDS = 600


class FinanceAuthManager:
    """Protects /finance with PBKDF2 password hashing, TOTP 2FA, and signed cookies."""

    def __init__(self, store: FinanceStore, session_secret: str = "") -> None:
        self.store = store
        self._session_secret = (session_secret or "").strip() or self._load_or_create_secret()
        self._failed_attempts: dict[str, deque[float]] = defaultdict(deque)

    def _load_or_create_secret(self) -> str:
        secret_file = self.store.data_dir / ".session.key"
        if secret_file.is_file():
            return secret_file.read_text(encoding="utf-8").strip()
        generated = secrets.token_urlsafe(32)
        secret_file.write_text(generated, encoding="utf-8")
        try:
            import os

            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        return generated

    @staticmethod
    def _hash_password(password: str, salt: bytes) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            _PBKDF2_ITERATIONS,
        )
        return base64.b64encode(digest).decode("ascii")

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def is_initialized(self) -> bool:
        cfg = self.store.get_auth_config()
        return bool(cfg and cfg.get("totp_verified"))

    def has_pending_setup(self) -> bool:
        cfg = self.store.get_auth_config()
        return bool(cfg and not cfg.get("totp_verified"))

    def has_ingest_token(self) -> bool:
        cfg = self.store.get_auth_config()
        return bool(cfg and cfg.get("ingest_token_hash"))

    def begin_setup(self, password: str) -> dict[str, str]:
        """Initialize master password and generate a fresh TOTP secret."""
        if self.is_initialized():
            raise PermissionError("Finance portal is already configured.")
        if len(password or "") < 10:
            raise ValueError("Master password must be at least 10 characters.")

        salt = secrets.token_bytes(16)
        password_hash = self._hash_password(password, salt)
        salt_b64 = base64.b64encode(salt).decode("ascii")
        totp_secret = pyotp.random_base32()
        ingest_raw = secrets.token_urlsafe(24)

        self.store.save_auth_setup(
            password_hash=password_hash,
            password_salt=salt_b64,
            totp_secret=totp_secret,
            ingest_token_hash=self._hash_token(ingest_raw),
            ingest_token=ingest_raw,
        )
        uri = pyotp.TOTP(totp_secret).provisioning_uri(
            name="VISI Finance",
            issuer_name="VISI",
        )
        import segno

        qr_svg_data_url = segno.make(uri).svg_data_uri(
            scale=6,
            border=4,
            dark="#000000",
            light="#ffffff",
        )
        return {
            "totp_secret": totp_secret,
            "otpauth_uri": uri,
            "qr_svg_data_url": qr_svg_data_url,
            "ingest_token": ingest_raw,
        }

    def verify_totp_code(self, totp_code: str) -> bool:
        cfg = self.store.get_auth_config()
        if not cfg:
            return False
        cleaned = "".join(ch for ch in (totp_code or "") if ch.isdigit())
        if len(cleaned) != 6:
            return False
        secret = self.store.decrypt_text(cfg["totp_secret_enc"])
        return pyotp.TOTP(secret).verify(cleaned, valid_window=1)

    def complete_setup(self, totp_code: str) -> str:
        """Confirm first 6-digit TOTP code, lock setup, and return a session cookie value."""
        if self.is_initialized():
            raise PermissionError("Finance portal is already configured.")
        if not self.verify_totp_code(totp_code):
            raise ValueError("Invalid 6-digit authenticator code.")
        self.store.mark_totp_verified()
        return self.issue_session_token()

    def check_rate_limit(self, client_ip: str) -> bool:
        now = time.time()
        bucket = self._failed_attempts[client_ip or "unknown"]
        while bucket and now - bucket[0] > _RATE_LIMIT_WINDOW_SECONDS:
            bucket.popleft()
        return len(bucket) < _RATE_LIMIT_MAX_ATTEMPTS

    def _record_failure(self, client_ip: str) -> None:
        self._failed_attempts[client_ip or "unknown"].append(time.time())

    def _clear_failures(self, client_ip: str) -> None:
        self._failed_attempts.pop(client_ip or "unknown", None)

    def verify_login(self, password: str, totp_code: str, client_ip: str = "unknown") -> str:
        if not self.check_rate_limit(client_ip):
            raise RuntimeError("Too many failed attempts. Please wait 10 minutes.")
        cfg = self.store.get_auth_config()
        if not cfg or not cfg.get("totp_verified"):
            self._record_failure(client_ip)
            raise ValueError("Finance portal setup is not complete.")
        salt = base64.b64decode(cfg["password_salt"].encode("ascii"))
        candidate = self._hash_password(password or "", salt)
        password_ok = hmac.compare_digest(candidate, cfg["password_hash"])
        totp_ok = self.verify_totp_code(totp_code)
        if not (password_ok and totp_ok):
            self._record_failure(client_ip)
            raise ValueError("Invalid password or 2FA code.")
        self._clear_failures(client_ip)
        return self.issue_session_token()

    def issue_session_token(self, ttl_seconds: int = _SESSION_TTL_SECONDS) -> str:
        exp = int(time.time()) + int(ttl_seconds)
        nonce = secrets.token_urlsafe(16)
        payload = f"{exp}.{nonce}"
        sig = hmac.new(
            self._session_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{payload}.{sig}"

    def validate_session_token(self, token: str | None) -> bool:
        if not token:
            return False
        parts = token.split(".")
        if len(parts) != 3:
            return False
        exp_str, nonce, sig = parts
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        payload = f"{exp_str}.{nonce}"
        expected = hmac.new(
            self._session_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(sig, expected)

    def rotate_ingest_token(self) -> str:
        raw_token = secrets.token_urlsafe(24)
        self.store.save_ingest_token(self._hash_token(raw_token), raw_token)
        return raw_token

    def verify_ingest_token(self, token: str | None) -> bool:
        if not token:
            return False
        cfg = self.store.get_auth_config()
        stored_hash = (cfg or {}).get("ingest_token_hash") or ""
        if not stored_hash:
            return False
        return hmac.compare_digest(self._hash_token(token.strip()), stored_hash)
