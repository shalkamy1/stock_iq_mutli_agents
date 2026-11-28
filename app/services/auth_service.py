"""
auth_service.py — Password hashing and JWT Token generation/validation service.
"""
import os
import hmac
import hashlib
import time
import json
import base64
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any

from app.config import settings

logger = logging.getLogger(__name__)

# Try importing pyjwt, fallback to custom HMAC-SHA256 JWT implementation if pyjwt not installed
try:
    import jwt as pyjwt
    HAS_PYJWT = True
except ImportError:
    HAS_PYJWT = False


# ── Password Hashing (PBKDF2 HMAC-SHA256) ──────────────────────────────────────

def hash_password(password: str) -> str:
    """Hashes a plain-text password using PBKDF2 HMAC-SHA256 with a random 16-byte salt."""
    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100_000)
    # Format: salt_hex:key_hex
    return f"{salt.hex()}:{key.hex()}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain-text password against the stored PBKDF2 salt:key hash."""
    try:
        salt_hex, key_hex = hashed_password.split(':')
        salt = bytes.fromhex(salt_hex)
        stored_key = bytes.fromhex(key_hex)
        computed_key = hashlib.pbkdf2_hmac('sha256', plain_password.encode('utf-8'), salt, 100_000)
        return hmac.compare_digest(stored_key, computed_key)
    except Exception as e:
        logger.error(f"Password verification error: {e}")
        return False


# ── JWT Token Management ───────────────────────────────────────────────────────

def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('utf-8')

def _base64url_decode(data: str) -> bytes:
    padding = '=' * (4 - (len(data) % 4))
    return base64.urlsafe_b64encode(data + padding)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Creates a signed JWT access token containing subject (user_id) and expiration."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)

    to_encode.update({"exp": int(expire.timestamp())})

    if HAS_PYJWT:
        return pyjwt.encode(to_encode, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    else:
        # Standard HMAC-SHA256 JWT encoding fallback
        header = {"alg": "HS256", "typ": "JWT"}
        header_b64 = _base64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))
        payload_b64 = _base64url_encode(json.dumps(to_encode, separators=(',', ':')).encode('utf-8'))
        signing_input = f"{header_b64}.{payload_b64}".encode('utf-8')
        signature = hmac.new(settings.jwt_secret.encode('utf-8'), signing_input, hashlib.sha256).digest()
        sig_b64 = _base64url_encode(signature)
        return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes and validates a signed JWT access token."""
    try:
        if HAS_PYJWT:
            payload = pyjwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
            return payload
        else:
            parts = token.split('.')
            if len(parts) != 3:
                return None
            header_b64, payload_b64, sig_b64 = parts
            signing_input = f"{header_b64}.{payload_b64}".encode('utf-8')
            expected_sig = hmac.new(settings.jwt_secret.encode('utf-8'), signing_input, hashlib.sha256).digest()
            if not hmac.compare_digest(_base64url_encode(expected_sig), sig_b64):
                return None
            
            # Decode payload json
            padding = '=' * ((4 - len(payload_b64) % 4) % 4)
            payload_json = base64.urlsafe_b64decode(payload_b64 + padding).decode('utf-8')
            payload = json.loads(payload_json)
            
            # Expiration check
            if "exp" in payload and time.time() > payload["exp"]:
                return None
            return payload
    except Exception as e:
        logger.warning(f"Failed to decode JWT token: {e}")
        return None
