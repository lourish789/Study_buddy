"""Verifies Google Identity Services ID tokens for "Continue with Google"."""

import httpx
from fastapi import HTTPException

from .config import settings

TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
ISSUERS = {"accounts.google.com", "https://accounts.google.com"}


async def verify_credential(credential: str) -> dict:
    """Returns the token's claims (email, name, sub...) or raises an HTTPException.

    Google's tokeninfo endpoint checks the signature and expiry; we check that the token was
    issued for this app's client ID by Google, and that the email address is verified.
    """
    if not settings.GOOGLE_CLIENT_ID:
        raise HTTPException(503, "Google sign-in is not set up yet. Add GOOGLE_CLIENT_ID to backend/.env and restart the backend.")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            res = await client.get(TOKENINFO_URL, params={"id_token": credential})
    except httpx.HTTPError:
        raise HTTPException(502, "Could not reach Google to confirm your sign-in. Check your connection and try again.")
    if res.status_code != 200:
        raise HTTPException(401, "Google could not confirm this sign-in. Please try again.")
    claims = res.json()
    if claims.get("aud") != settings.GOOGLE_CLIENT_ID or claims.get("iss") not in ISSUERS:
        raise HTTPException(401, "This Google sign-in was not issued for Study Buddy.")
    if str(claims.get("email_verified")).lower() != "true" or not claims.get("email"):
        raise HTTPException(401, "Your Google account's email address is not verified.")
    return claims
