"""
model_registry.py
─────────────────────────────────────────────────────────────
Loads the three trained models (trust, ride matching, trip cost)
independently, each with its scaler and its manifest file.

Why this exists
  * Reusability: every prediction can report which model version
    produced it, and GET /models lets any client discover each
    model's version, features, thresholds, training ranges and test
    metrics without reading the source code.
  * Robustness: one missing or corrupt model file no longer stops
    the whole API from starting. The affected endpoint returns
    HTTP 503; every other endpoint keeps working, and /health
    reports exactly which model is unavailable.

Each model lives in models/ as three files:
    <prefix>_model_xgb.pkl, <prefix>_scaler.pkl, <prefix>_model_manifest.json
The manifest is written by the training notebook (v2.x) and records
the model version, training date, data, features, best parameters,
test metrics and library versions.

Trust model from Cloud Storage (optional)
  The retraining pipeline promotes a new trust model by writing it to
      gs://<MODEL_BUCKET>/models/trust/current/
  When the MODEL_BUCKET environment variable is set, the API loads the
  trust model from there, so a promoted model reaches the running API
  without rebuilding the Docker image:
    * at startup, after the bundled model has been loaded;
    * afterwards at most once every MODEL_REFRESH_SECONDS (default 300),
      checked when a trust prediction is requested. The check reads only
      the manifest's generation number; the model is downloaded only
      when that number has changed. Every Cloud Run instance does this
      on its own, so all instances converge on the new model.
  A bucket model is used only if it passes three checks: the model
  file's MD5 equals the one in its manifest (guards against reading
  while the pipeline is still writing), its feature list equals the
  bundled model's (the API builds the feature vector in that order),
  and it scores a sample row. If anything fails, the model already in
  memory keeps serving and /health reports the reason.
  The ride matching and trip cost models always come from the image.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
import hashlib
import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ── Trust model from Cloud Storage (disabled when MODEL_BUCKET is empty) ──
MODEL_BUCKET = os.getenv("MODEL_BUCKET", "").strip()
TRUST_BUCKET_PREFIX = "models/trust/current"
BUCKET_TIMEOUT_SECONDS = 10          # per Cloud Storage call; never stalls startup for long
MIN_FORCED_REFRESH_SECONDS = 10      # spacing between forced checks (POST /models/trust/refresh)
try:
    MODEL_REFRESH_SECONDS = max(30, int(os.getenv("MODEL_REFRESH_SECONDS", "300")))
except ValueError:
    MODEL_REFRESH_SECONDS = 300


@dataclass
class LoadedModel:
    name: str                       # "trust" | "ride" | "cost"
    endpoint: str
    model: Any = None
    scaler: Any = None
    manifest: dict = field(default_factory=dict)
    error: str | None = None
    source: str = "image"           # "image" (bundled in the container) | "bucket"

    @property
    def available(self) -> bool:
        return self.model is not None and self.scaler is not None

    @property
    def version(self) -> str:
        return self.manifest.get("model_version", f"{self.name}-unversioned")

    def check_ranges(self, values: dict) -> list[str]:
        """
        Compare request values with the training ranges recorded in the
        manifest. Out-of-range inputs are still scored (rejecting them
        would break real users, e.g. someone with 600 completed trips),
        but the caller is told the prediction is an extrapolation.
        """
        warnings = []
        for feature, bounds in (self.manifest.get("training_ranges") or {}).items():
            if feature not in values or values[feature] is None:
                continue
            low, high = bounds
            value = values[feature]
            if value < low or value > high:
                warnings.append(
                    f"{feature}={value} is outside the training range [{low}, {high}]; "
                    f"the prediction is an extrapolation and may be less reliable."
                )
        return warnings

    def public_info(self) -> dict:
        m = self.manifest
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "status": "available" if self.available else "unavailable",
            "error": self.error,
            "source": self.source,
            "model_version": self.version,
            "model_name": m.get("model_name"),
            "algorithm": m.get("algorithm"),
            "trained_at_utc": m.get("trained_at_utc"),
            "notebook": m.get("notebook"),
            "n_rows": m.get("n_rows"),
            "features": m.get("features"),
            "training_ranges": m.get("training_ranges"),
            "thresholds": {k: v for k, v in {
                "match_threshold": m.get("match_threshold_api"),
                "trust_tiers": m.get("tier_thresholds"),
            }.items() if v is not None},
            "test_metrics": m.get("test_metrics") or m.get("test_metrics_threshold_0_5"),
            "library_versions": m.get("library_versions"),
        }


def _load_one(name: str, prefix: str, endpoint: str) -> LoadedModel:
    entry = LoadedModel(name=name, endpoint=endpoint)
    manifest_path = os.path.join(MODEL_DIR, f"{prefix}_model_manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            entry.manifest = json.load(f)
    except FileNotFoundError:
        logger.warning(f"⚠️  {name}: no manifest at {manifest_path}; version will show as unversioned")
    except Exception as e:  # malformed JSON must not stop the model from loading
        logger.warning(f"⚠️  {name}: manifest could not be read ({e})")

    try:
        entry.model = joblib.load(os.path.join(MODEL_DIR, f"{prefix}_model_xgb.pkl"))
        entry.scaler = joblib.load(os.path.join(MODEL_DIR, f"{prefix}_scaler.pkl"))
        expected = entry.manifest.get("features")
        n_in = getattr(entry.model, "n_features_in_", None)
        if expected and n_in is not None and n_in != len(expected):
            raise ValueError(f"model expects {n_in} features but the manifest lists {len(expected)}")
        logger.info(f"✅ {name} model loaded ({entry.version})")
    except Exception as e:
        entry.model = entry.scaler = None
        entry.error = f"{type(e).__name__}: {e}"
        logger.error(f"❌ {name} model unavailable: {entry.error}")
    return entry


class ModelRegistry:
    def __init__(self):
        self.models = {
            "trust": _load_one("trust", "trust", "/trust/predict"),
            "ride":  _load_one("ride",  "ride",  "/match/predict"),
            "cost":  _load_one("cost",  "cost",  "/cost/predict"),
        }
        # The bundled trust model's feature list is the contract the API
        # code is written against; a bucket model must match it exactly.
        self._trust_features = list(self.models["trust"].manifest.get("features") or [])
        self._bundled_trust_ranges = self.models["trust"].manifest.get("training_ranges")
        self._refresh_lock = threading.Lock()
        self._gcs_bucket = None
        self._bucket_state = {
            "enabled": bool(MODEL_BUCKET),
            "bucket": MODEL_BUCKET or None,
            "refresh_seconds": MODEL_REFRESH_SECONDS if MODEL_BUCKET else None,
            "loaded_generation": None,      # manifest generation of the model in memory
            "last_checked_utc": None,
            "last_result": "disabled" if not MODEL_BUCKET else "not_checked_yet",
            "last_error": None,
        }
        self._last_check_monotonic = None
        if MODEL_BUCKET:
            self.refresh_trust(force=True)

    def get(self, name: str) -> LoadedModel:
        return self.models[name]

    # ── Trust model from Cloud Storage ───────────────────────
    def _bucket(self):
        if self._gcs_bucket is None:
            from google.cloud import storage      # imported lazily: not needed without a bucket
            self._gcs_bucket = storage.Client().bucket(MODEL_BUCKET)
        return self._gcs_bucket

    def _load_trust_from_bucket(self, manifest_blob) -> LoadedModel:
        """Download, verify and build the trust model. Raises on any problem."""
        bucket = self._bucket()
        manifest = json.loads(manifest_blob.download_as_bytes(timeout=BUCKET_TIMEOUT_SECONDS))
        model_bytes = bucket.blob(f"{TRUST_BUCKET_PREFIX}/trust_model_xgb.pkl") \
                            .download_as_bytes(timeout=BUCKET_TIMEOUT_SECONDS)
        scaler_bytes = bucket.blob(f"{TRUST_BUCKET_PREFIX}/trust_scaler.pkl") \
                             .download_as_bytes(timeout=BUCKET_TIMEOUT_SECONDS)

        expected_md5 = manifest.get("model_file_md5")
        if not expected_md5:
            raise ValueError("bucket manifest has no model_file_md5")
        actual_md5 = hashlib.md5(model_bytes).hexdigest()
        if actual_md5 != expected_md5:
            raise ValueError("model file does not match its manifest (MD5 differs); "
                             "the pipeline may still be writing")

        features = list(manifest.get("features") or [])
        if self._trust_features and features != self._trust_features:
            raise ValueError("bucket model's feature list differs from the one this API was built for")

        model = joblib.load(io.BytesIO(model_bytes))
        scaler = joblib.load(io.BytesIO(scaler_bytes))
        n_in = getattr(model, "n_features_in_", None)
        if features and n_in is not None and n_in != len(features):
            raise ValueError(f"model expects {n_in} features but the manifest lists {len(features)}")

        # Score one row end to end before the model is allowed to serve.
        width = len(features) or n_in
        probability = float(model.predict_proba(scaler.transform(np.zeros((1, width))))[0][1])
        if not 0.0 <= probability <= 1.0:
            raise ValueError("sample prediction is not a probability")

        if not manifest.get("training_ranges") and self._bundled_trust_ranges:
            manifest["training_ranges"] = self._bundled_trust_ranges
        return LoadedModel(name="trust", endpoint="/trust/predict", model=model,
                           scaler=scaler, manifest=manifest, source="bucket")

    def refresh_trust(self, force: bool = False) -> dict:
        """
        Check the bucket for a newer trust model and load it if there is one.
        Never raises: on any failure the model already in memory keeps serving.
        force=False  rate-limited to once per MODEL_REFRESH_SECONDS (request path).
        force=True   checks now (startup and POST /models/trust/refresh), with a
                     short minimum spacing so repeated calls cannot hammer the bucket.
        """
        state = self._bucket_state
        if not MODEL_BUCKET:
            return self.trust_bucket_status()

        now = time.monotonic()
        wait = MIN_FORCED_REFRESH_SECONDS if force else MODEL_REFRESH_SECONDS
        if self._last_check_monotonic is not None and now - self._last_check_monotonic < wait:
            return self.trust_bucket_status()
        if not self._refresh_lock.acquire(blocking=False):
            return self.trust_bucket_status()      # another request is already checking
        try:
            self._last_check_monotonic = now
            state["last_checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            manifest_blob = self._bucket().get_blob(
                f"{TRUST_BUCKET_PREFIX}/trust_model_manifest.json", timeout=BUCKET_TIMEOUT_SECONDS)
            if manifest_blob is None:
                raise FileNotFoundError(f"no trust model at gs://{MODEL_BUCKET}/{TRUST_BUCKET_PREFIX}/")
            if manifest_blob.generation == state["loaded_generation"]:
                state["last_result"] = "unchanged"
                state["last_error"] = None
                return self.trust_bucket_status()

            entry = self._load_trust_from_bucket(manifest_blob)
            previous = self.models["trust"].version
            self.models["trust"] = entry             # single assignment: requests see old or new, never a mix
            state["loaded_generation"] = manifest_blob.generation
            state["last_result"] = "loaded"
            state["last_error"] = None
            logger.info(f"✅ trust model loaded from gs://{MODEL_BUCKET} "
                        f"({previous} → {entry.version})")
        except Exception as e:
            state["last_result"] = "failed_kept_current_model"
            state["last_error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"⚠️  trust model bucket check failed, keeping "
                           f"{self.models['trust'].version}: {state['last_error']}")
        finally:
            self._refresh_lock.release()
        return self.trust_bucket_status()

    def trust_bucket_status(self) -> dict:
        trust = self.models["trust"]
        return {**self._bucket_state, "serving_version": trust.version, "serving_source": trust.source}

    @property
    def all_available(self) -> bool:
        return all(m.available for m in self.models.values())

    def status(self) -> dict:
        return {name: {"available": m.available, "model_version": m.version,
                       "source": m.source, "error": m.error}
                for name, m in self.models.items()}


registry = ModelRegistry()
