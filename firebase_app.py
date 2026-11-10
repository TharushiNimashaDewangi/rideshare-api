"""
firebase_app.py
─────────────────────────────────────────────────────────────
One shared Firebase Admin initialisation for the whole API.

Before this module, cost_share_service.py and
training_capture_service.py each required a local
serviceAccountKey.json. That file is (correctly) never copied into
the Docker image, so on Cloud Run both services were permanently
disabled: no cost shares and no training candidates were ever
stored by the deployed API.

Credential order
  1. serviceAccountKey.json next to this file (local development).
  2. Application Default Credentials (the Cloud Run service's own
     identity). Only attempted on Cloud Run, or when
     GOOGLE_APPLICATION_CREDENTIALS or FIREBASE_USE_ADC=1 is set, so
     a laptop without credentials does not wait on a metadata-server
     timeout at startup.
  3. Neither: Firestore is disabled and callers degrade gracefully,
     exactly as before.

The Cloud Run service runs in a different Google Cloud project from
the Firebase project, so the Firebase project ID is passed
explicitly (FIREBASE_PROJECT_ID, default below), and the Cloud Run
service account must be granted roles/datastore.user on the
Firebase project (one-time setup, see the deployment notes).

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
import logging
import os

import firebase_admin
from firebase_admin import credentials, firestore

logger = logging.getLogger(__name__)

SERVICE_ACCOUNT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "serviceAccountKey.json"
)
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "rideshareapp-4d675")

_state = {"initialised": False, "app": None, "db": None, "source": None, "reason": None}


def _adc_allowed() -> bool:
    return bool(
        os.getenv("K_SERVICE")                          # set by Cloud Run
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        or os.getenv("FIREBASE_USE_ADC") == "1"
    )


def _initialise() -> None:
    if _state["initialised"]:
        return
    _state["initialised"] = True
    try:
        if firebase_admin._apps:                         # already set up in this process
            _state["app"] = firebase_admin.get_app()
            _state["source"] = "existing_app"
        elif os.path.exists(SERVICE_ACCOUNT_PATH):
            _state["app"] = firebase_admin.initialize_app(
                credentials.Certificate(SERVICE_ACCOUNT_PATH))
            _state["source"] = "service_account_key"
        elif _adc_allowed():
            _state["app"] = firebase_admin.initialize_app(
                credentials.ApplicationDefault(), {"projectId": FIREBASE_PROJECT_ID})
            _state["source"] = "application_default_credentials"
        else:
            # No credentials. A project-ID-only app is still enough to verify
            # Firebase ID tokens (public keys), but not to use Firestore.
            _state["app"] = firebase_admin.initialize_app(options={"projectId": FIREBASE_PROJECT_ID})
            _state["source"] = "project_id_only"
            _state["reason"] = ("no serviceAccountKey.json and not running with "
                                "Application Default Credentials")
            logger.warning("⚠️  firebase_app: %s — Firestore disabled.", _state["reason"])
            return

        _state["db"] = firestore.client(_state["app"])
        logger.info("✅ firebase_app: Firestore connected via %s (project %s).",
                    _state["source"], FIREBASE_PROJECT_ID)
    except Exception as e:
        _state["db"] = None
        _state["reason"] = f"{type(e).__name__}: {e}"
        logger.warning("⚠️  firebase_app: Firestore init failed: %s", _state["reason"])


def get_firestore_client():
    """Return a Firestore client, or None if Firestore is unavailable."""
    _initialise()
    return _state["db"]


def get_app():
    """Return the Firebase app (used for ID-token verification), or None."""
    _initialise()
    return _state["app"]


def firestore_status() -> dict:
    _initialise()
    return {
        "connected": _state["db"] is not None,
        "credential_source": _state["source"],
        "project_id": FIREBASE_PROJECT_ID,
        "reason": _state["reason"],
    }
