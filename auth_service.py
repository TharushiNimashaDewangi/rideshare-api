"""
auth_service.py
─────────────────────────────────────────────────────────────
Firebase ID-token verification for the API's write endpoints
(cost-share persistence, training-candidate capture and the three
blockchain write endpoints).

Why: these endpoints change stored data. Without authentication,
anyone who knows the URL could add fake training candidates or
write fake rides and ratings to the ledger.

How a client authenticates: sign in with Firebase Authentication,
get the user's ID token, and send it as
    Authorization: Bearer <ID token>

Modes (environment variable REQUIRE_AUTH)
  REQUIRE_AUTH=false (default)  A missing token is accepted, so
      clients that do not send tokens yet keep working. A token
      that IS sent is still verified, and an invalid one is
      rejected with HTTP 401.
  REQUIRE_AUTH=true             A valid token is required; requests
      without one get HTTP 401.

The prediction endpoints (/trust/predict, /match/predict,
/cost/predict) stay open: they are read-only, store nothing, and
are the reusable model interface.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
import logging
import os

from fastapi import Header, HTTPException
from firebase_admin import auth

from firebase_app import get_app

logger = logging.getLogger(__name__)

REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").strip().lower() in ("1", "true", "yes")


def auth_status() -> dict:
    return {"write_endpoints_require_token": REQUIRE_AUTH}


async def verify_caller(
    authorization: str | None = Header(
        None, description="Firebase ID token: 'Bearer <token>'. Required when the server runs with REQUIRE_AUTH=true."),
) -> str | None:
    """
    FastAPI dependency. Returns the caller's Firebase uid, or None when
    no token was sent and authentication is not enforced.
    """
    if not authorization:
        if REQUIRE_AUTH:
            raise HTTPException(
                status_code=401,
                detail="Authentication required: send 'Authorization: Bearer <Firebase ID token>'.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Malformed Authorization header; expected 'Bearer <Firebase ID token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    app = get_app()
    if app is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured on this server.")
    try:
        decoded = auth.verify_id_token(token.strip(), app=app)
        return decoded["uid"]
    except Exception as e:
        logger.warning("auth: rejected token (%s)", type(e).__name__)
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Firebase ID token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
