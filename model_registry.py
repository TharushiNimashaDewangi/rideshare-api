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

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import joblib

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


@dataclass
class LoadedModel:
    name: str                       # "trust" | "ride" | "cost"
    endpoint: str
    model: Any = None
    scaler: Any = None
    manifest: dict = field(default_factory=dict)
    error: str | None = None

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

    def get(self, name: str) -> LoadedModel:
        return self.models[name]

    @property
    def all_available(self) -> bool:
        return all(m.available for m in self.models.values())

    def status(self) -> dict:
        return {name: {"available": m.available, "model_version": m.version, "error": m.error}
                for name, m in self.models.items()}


registry = ModelRegistry()
