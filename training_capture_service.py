"""
training_capture_service.py
─────────────────────────────────────────────────────────────
Firestore persistence for continuous-learning training candidates.

Captures a snapshot of a user's raw behavioural fields into the
`training_candidates` collection whenever a ride is rated -- i.e. the
"Capture" stage of the continuous retraining pipeline (project
requirement: "Store completed rides, ratings, trust updates, and
feedback in Firebase" / "Collect new validated ride records").

This module writes RAW snapshots only. Filtering, feature
engineering, label derivation, and everything downstream happens in
retraining_pipeline/retrain_trust_model.py, not here -- this service's
only job is landing the data.

Uses the Firebase Admin SDK, same as cost_share_service.py, and
follows the identical graceful-degradation pattern used throughout
this project (blockchain_service.py, cost_share_service.py): if the
service-account credential is missing, capture is disabled and
callers get captured=False with a reason instead of a crash, so the
live API keeps working even without Firestore write access.

Credentials: loads serviceAccountKey.json from this same directory
(shared with cost_share_service.py -- firebase_admin only ever
initialises one app per process, guarded below the same way).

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

_SERVICE_ACCOUNT_PATH = os.path.join(
    os.path.dirname(__file__), "serviceAccountKey.json"
)


class TrainingCaptureService:
    """
    Persists raw behavioural-feature snapshots to the
    `training_candidates` Firestore collection, one document per
    rated ride.

    Usage:
        training_capture_service.capture_training_candidate(
            user_id="uid1",
            ride_id="ride123",
            features={
                "avg_rating": 4.6, "completed_trips": 47,
                "cancellation_rate": 0.03, "sentiment_score": 0.65,
                "complaint_count": 0, "account_age_days": 240,
                "acceptance_rate": 0.92,
            },
        )
    """

    def __init__(self):
        self.is_connected = False
        self.db = None
        self._connect()

    def _connect(self):
        """Initialise the Firebase Admin SDK and Firestore client."""
        if not os.path.exists(_SERVICE_ACCOUNT_PATH):
            logger.warning(
                "⚠️  training_capture_service: serviceAccountKey.json not found "
                "at %s — Firestore capture disabled. Training candidates will "
                "not be recorded until a valid credential is present.",
                _SERVICE_ACCOUNT_PATH,
            )
            return

        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(_SERVICE_ACCOUNT_PATH)
                firebase_admin.initialize_app(cred)

            self.db = firestore.client()
            self.is_connected = True
            logger.info("✅ training_capture_service: Firestore Admin SDK connected.")

        except Exception as e:
            logger.warning("⚠️  training_capture_service: Firestore init failed: %s", e)
            self.is_connected = False

    def capture_training_candidate(self, user_id: str, ride_id: str, features: dict) -> dict:
        """
        Write one `training_candidates` document: a raw behavioural-
        feature snapshot for `user_id`, taken at the moment ride
        `ride_id` was rated. Required keys in `features`: avg_rating,
        completed_trips, cancellation_rate, sentiment_score,
        complaint_count, account_age_days, acceptance_rate.

        Returns {"captured": bool, "doc_id": str | None, "reason": str | None}.
        """
        if not self.is_connected:
            return {
                "captured": False,
                "doc_id": None,
                "reason": "Firestore not connected (missing or invalid serviceAccountKey.json)",
            }

        required = (
            "avg_rating", "completed_trips", "cancellation_rate",
            "sentiment_score", "complaint_count", "account_age_days",
            "acceptance_rate",
        )
        missing = [k for k in required if k not in features]
        if missing:
            return {
                "captured": False,
                "doc_id": None,
                "reason": f"Missing required feature(s): {', '.join(missing)}",
            }

        try:
            doc_ref = self.db.collection("training_candidates").document()
            doc_ref.set({
                "user_id":  user_id,
                "ride_id":  ride_id,
                "avg_rating":        features["avg_rating"],
                "completed_trips":   features["completed_trips"],
                "cancellation_rate": features["cancellation_rate"],
                "sentiment_score":    features["sentiment_score"],
                "complaint_count":    features["complaint_count"],
                "account_age_days":  features["account_age_days"],
                "acceptance_rate":    features["acceptance_rate"],
                "source":     "rating_submitted",
                "consumed":   False,   # flips to True once a retrain run exports it
                "created_at": firestore.SERVER_TIMESTAMP,
            })
            logger.info(
                "training_capture_service: captured training candidate %s "
                "for user_id=%s (ride_id=%s)", doc_ref.id, user_id, ride_id,
            )
            return {"captured": True, "doc_id": doc_ref.id, "reason": None}

        except Exception as e:
            logger.error(
                "training_capture_service: write failed for user_id=%s: %s",
                user_id, e,
            )
            return {"captured": False, "doc_id": None, "reason": str(e)}


# Module-level singleton — same pattern as blockchain_service.py's `blockchain`
# and cost_share_service.py's `cost_share_service`.
training_capture_service = TrainingCaptureService()
