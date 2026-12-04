"""Sign-in for the test-case screen (/api/test-cases/, /api/evals/).

Testers sign in to the Keycloak realm at TEST_CASES_LOGIN_ISSUER through its public client
TEST_CASES_LOGIN_CLIENT_ID and send the access token. get_tester checks it with the realm's
keys and gives {sub, id}: id is the username, which is unique in the realm (two testers can
share a first name) and is what the cases already name their testers by ("suraj"). Unset: 503.
"""
import asyncio
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.config import settings
from helpers.utils import get_logger

logger = get_logger(__name__)

_scheme = OAuth2PasswordBearer(tokenUrl="token", auto_error=False)
_keys: dict = {}  # issuer -> PyJWKClient, which keeps the realm's keys and refetches on a new key id


def login_config() -> Optional[dict]:
    """{issuer, client_id} for the screen, or None while either is unset."""
    issuer = (settings.test_cases_login_issuer or "").strip().rstrip("/")
    client_id = (settings.test_cases_login_client_id or "").strip()
    return {"issuer": issuer, "client_id": client_id} if issuer and client_id else None


def _claims(token: str, issuer: str) -> dict:
    if issuer not in _keys:
        _keys[issuer] = jwt.PyJWKClient(f"{issuer}/protocol/openid-connect/certs", timeout=10)
    key = _keys[issuer].get_signing_key_from_jwt(token).key
    return jwt.decode(token, key, algorithms=["RS256"], issuer=issuer,
                      options={"verify_aud": False, "require": ["exp", "iss", "sub"]})


async def get_tester(token: Optional[str] = Depends(_scheme)) -> dict:
    config = login_config()
    if config is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Sign-in for test cases is not configured")
    refused = HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in again", headers={"WWW-Authenticate": "Bearer"})
    if not token:
        raise refused
    try:
        claims = await asyncio.to_thread(_claims, token, config["issuer"])
    except jwt.PyJWKClientConnectionError as exc:
        logger.error("tester sign-in keys unavailable error=%s", type(exc).__name__)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Sign-in could not be checked. Try again.")
    except (jwt.InvalidTokenError, jwt.PyJWKClientError) as exc:
        logger.warning("tester token refused error=%s", type(exc).__name__)
        raise refused
    # An access token this screen asked for: not an ID token, nor one of another client.
    username = str(claims.get("preferred_username") or "").strip()
    if claims.get("typ") != "Bearer" or claims.get("azp") != config["client_id"] or not username:
        raise refused
    return {"sub": claims["sub"], "id": username.lower()}
