"""
cost_share_service.py
─────────────────────────────────────────────────────────────
Firestore persistence for Shapley-value cost allocations.

The Shapley calculation itself (compute_shapley) already lives in
main.py and powers the live /shapley/calculate endpoint used by the
Flutter app's "Fair Cost Split" card. This module does one thing
only: take an already-computed allocation and write it to the
`cost_shares` Firestore collection as a durable, queryable record —
one document per participant — so the fairness layer's output can
be evaluated after the fact, not just displayed once and discarded.

Uses the Firebase Admin SDK (distinct from the Flutter app's
client-side SDK) so the backend can write with its own service
identity, independent of any signed-in user's security rules.

Credentials: provided by firebase_app.py (local serviceAccountKey.json,
or the Cloud Run service identity when deployed).
If that file is missing, Firestore persistence is disabled and
callers get persisted=False with a reason instead of a crash —
the same "optional service degrades gracefully" rule this project
already applies to blockchain_service.py, so a machine without the
key can still run the API and get correct Shapley numbers back,
just without the write.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""

import logging

from firebase_admin import firestore

from firebase_app import get_firestore_client, firestore_status

logger = logging.getLogger(__name__)



class CostShareService:
    """
    Persists Shapley-value cost allocations to the `cost_shares`
    Firestore collection.

    Usage:
        cost_share_service.persist_cost_shares(
            ride_id="abc123",
            match_id="abc123",
            allocations=[
                {"participant_uid": "uid1", "shapley_value": 0.41, "amount_due": 471.5},
                ...
            ],
        )
    """

    def __init__(self):
        self.is_connected = False
        self.db = None
        self._connect()

    def _connect(self):
        """
        Get the shared Firestore client from firebase_app.py: the local
        serviceAccountKey.json when present, otherwise the Cloud Run
        service identity (Application Default Credentials).
        """
        self.db = get_firestore_client()
        self.is_connected = self.db is not None
        if self.is_connected:
            logger.info("✅ cost_share_service: Firestore connected (%s).",
                        firestore_status()["credential_source"])
        else:
            logger.warning("⚠️  cost_share_service: Firestore unavailable (%s). Cost-share amounts will still be calculated and returned, just not saved.",
                           firestore_status()["reason"])

    def persist_cost_shares(self, ride_id: str, match_id: str,
                             allocations: list[dict]) -> dict:
        """
        Write one `cost_shares` document per participant, in a single
        atomic batch (all documents succeed or none do).

        allocations: list of dicts, each with:
            participant_uid  (str)   — the passenger/driver Firestore uid
            shapley_value    (float) — this participant's share of total
                                        cost, as a fraction (e.g. 0.41)
            amount_due       (float) — this participant's share in LKR

        Returns:
            {
              "persisted": bool,
              "doc_ids":   list[str],   # empty if persisted is False
              "reason":    str | None,  # why it failed, if it did
            }
        """
        if not self.is_connected:
            return {
                "persisted": False,
                "doc_ids": [],
                "reason": "Firestore not connected (no service account key or default credentials)",
            }

        if not allocations:
            return {
                "persisted": False,
                "doc_ids": [],
                "reason": "No allocations to persist",
            }

        try:
            batch = self.db.batch()
            doc_ids = []

            for alloc in allocations:
                doc_ref = self.db.collection("cost_shares").document()
                doc_ids.append(doc_ref.id)
                batch.set(doc_ref, {
                    "match_id":          match_id,
                    "trip_id":           ride_id,
                    "participant_uid":   alloc["participant_uid"],
                    "allocation_method": "shapley",
                    "shapley_value":     alloc["shapley_value"],
                    "amount_due":        alloc["amount_due"],
                    "created_at":        firestore.SERVER_TIMESTAMP,
                })

            batch.commit()
            logger.info(
                "cost_share_service: persisted %d cost_shares document(s) "
                "for ride_id=%s", len(doc_ids), ride_id,
            )
            return {"persisted": True, "doc_ids": doc_ids, "reason": None}

        except Exception as e:
            logger.error(
                "cost_share_service: write failed for ride_id=%s: %s",
                ride_id, e,
            )
            return {"persisted": False, "doc_ids": [], "reason": str(e)}


# Module-level singleton — same pattern as blockchain_service.py's `blockchain`,
# so main.py can `from cost_share_service import cost_share_service` and use
# it immediately, the same way it already does with `blockchain`.
cost_share_service = CostShareService()
