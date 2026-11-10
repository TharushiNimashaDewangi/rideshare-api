"""
test_model_bucket.py
─────────────────────────────────────────────────────────────
Offline checks for loading the trust model from Cloud Storage
(model_registry.py). No network and no Google credentials are
needed: the bucket is replaced by an in-memory fake that holds
copies of the bundled model files.

Run from the rideshare_api folder:
    venv/bin/python test_model_bucket.py
─────────────────────────────────────────────────────────────
"""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
PREFIX = "models/trust/current"

results = []


def check(name, condition, detail=""):
    results.append(bool(condition))
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not condition else ""))


class FakeBlob:
    def __init__(self, bucket, key):
        self.bucket, self.key = bucket, key

    @property
    def generation(self):
        return self.bucket.files[self.key][1]

    def download_as_bytes(self, timeout=None):
        if self.bucket.fail:
            raise ConnectionError("simulated bucket outage")
        return self.bucket.files[self.key][0]


class FakeBucket:
    def __init__(self):
        self.files, self.fail, self.calls = {}, False, 0

    def put(self, key, data: bytes):
        generation = self.files.get(key, (None, 0))[1] + 1
        self.files[key] = (data, generation)

    def blob(self, key):
        return FakeBlob(self, key)

    def get_blob(self, key, timeout=None):
        self.calls += 1
        if self.fail:
            raise ConnectionError("simulated bucket outage")
        return FakeBlob(self, key) if key in self.files else None


def bundled_files(version=None):
    model = (MODELS / "trust_model_xgb.pkl").read_bytes()
    scaler = (MODELS / "trust_scaler.pkl").read_bytes()
    manifest = json.loads((MODELS / "trust_model_manifest.json").read_text())
    manifest["model_file_md5"] = hashlib.md5(model).hexdigest()
    if version:
        manifest["model_version"] = version
    return model, scaler, manifest


def publish(bucket, model, scaler, manifest):
    """Same order as the pipeline: model, scaler, then manifest last."""
    bucket.put(f"{PREFIX}/trust_model_xgb.pkl", model)
    bucket.put(f"{PREFIX}/trust_scaler.pkl", scaler)
    bucket.put(f"{PREFIX}/trust_model_manifest.json", json.dumps(manifest).encode())


def fresh_registry(bucket_name, fake=None):
    """
    Import model_registry with no bucket (so the import itself never
    touches the network), then build a registry that uses the fake bucket.
    """
    os.environ.pop("MODEL_BUCKET", None)
    sys.modules.pop("model_registry", None)
    module = importlib.import_module("model_registry")
    if not bucket_name:
        return module, module.registry
    module.MODEL_BUCKET = bucket_name
    module.ModelRegistry._bucket = lambda self: fake
    return module, module.ModelRegistry()


def allow_next_check(registry):
    registry._last_check_monotonic = None


print("\n1. No bucket configured (default behaviour unchanged)")
module, reg = fresh_registry("")
check("all three models load from the image", reg.all_available)
check("trust source is 'image'", reg.get("trust").source == "image")
check("bucket status is disabled", reg.trust_bucket_status()["last_result"] == "disabled")
check("refresh is a no-op", reg.refresh_trust(force=True)["serving_source"] == "image")
bundled_version = reg.get("trust").version

print("\n2. Bucket holds a promoted model at startup")
fake = FakeBucket()
publish(fake, *bundled_files(version="trust-v2.0-r1"))
module, reg = fresh_registry("fake-bucket", fake)
status = reg.trust_bucket_status()
check("trust model comes from the bucket", reg.get("trust").source == "bucket", str(status))
check("serving the promoted version", reg.get("trust").version == "trust-v2.0-r1", reg.get("trust").version)
check("ride and cost still come from the image",
      reg.get("ride").source == "image" and reg.get("cost").source == "image")
check("training ranges are present", bool(reg.get("trust").manifest.get("training_ranges")))

import numpy as np                                                    # noqa: E402
row = np.array([[4.5, 120, 0.05, 0.6, 1, 400, 0.9, 0, 0, 0, 0, 0, 0]], dtype=float)
bundled = module._load_one("trust", "trust", "/trust/predict")
p_bucket = reg.get("trust").model.predict_proba(reg.get("trust").scaler.transform(row))[0][1]
p_image = bundled.model.predict_proba(bundled.scaler.transform(row))[0][1]
check("bucket model gives the same prediction as the identical bundled model",
      abs(float(p_bucket) - float(p_image)) < 1e-12, f"{p_bucket} vs {p_image}")

print("\n3. Automatic refresh")
calls = fake.calls
reg.refresh_trust()
check("a check inside the refresh interval does not touch the bucket", fake.calls == calls)
allow_next_check(reg)
reg.refresh_trust()
check("unchanged model is not downloaded again", reg.trust_bucket_status()["last_result"] == "unchanged")
publish(fake, *bundled_files(version="trust-v2.0-r2"))
allow_next_check(reg)
reg.refresh_trust()
check("a newly promoted model is picked up", reg.get("trust").version == "trust-v2.0-r2", reg.get("trust").version)

print("\n4. Bad or unreachable bucket never breaks the API")
model, scaler, manifest = bundled_files(version="trust-v2.0-r3")
publish(fake, model[:-10] + b"corrupted!", scaler, manifest)          # MD5 no longer matches
allow_next_check(reg)
reg.refresh_trust()
check("model whose MD5 differs from its manifest is rejected",
      reg.get("trust").version == "trust-v2.0-r2" and "MD5" in (reg.trust_bucket_status()["last_error"] or ""),
      str(reg.trust_bucket_status()))

model, scaler, manifest = bundled_files(version="trust-v2.0-r4")
manifest["features"] = manifest["features"][::-1]                     # different feature order
publish(fake, model, scaler, manifest)
allow_next_check(reg)
reg.refresh_trust()
check("model with a different feature list is rejected",
      reg.get("trust").version == "trust-v2.0-r2" and "feature" in (reg.trust_bucket_status()["last_error"] or ""))

fake.fail = True
allow_next_check(reg)
reg.refresh_trust()
check("bucket outage keeps the current model serving",
      reg.get("trust").available and reg.get("trust").version == "trust-v2.0-r2")
fake.fail = False

publish(fake, *bundled_files(version="trust-v2.0-r5"))
allow_next_check(reg)
reg.refresh_trust()
check("recovers and loads the next good model", reg.get("trust").version == "trust-v2.0-r5")

print("\n5. Bucket unreachable or empty at startup")
down = FakeBucket(); down.fail = True
module, reg = fresh_registry("fake-bucket", down)
check("API starts on the bundled model", reg.all_available and reg.get("trust").source == "image")
check("serving the bundled version", reg.get("trust").version == bundled_version)
check("/health reason is recorded", reg.trust_bucket_status()["last_result"] == "failed_kept_current_model")
module, reg = fresh_registry("fake-bucket", FakeBucket())
check("empty bucket also falls back to the bundled model",
      reg.get("trust").source == "image" and reg.all_available)

print("\n6. API endpoints (called directly, so no HTTP test client is needed)")
import asyncio                                                        # noqa: E402

fake = FakeBucket()
publish(fake, *bundled_files(version="trust-v2.0-r1"))
module, reg = fresh_registry("fake-bucket", fake)
module.registry = reg                      # main.py imports this object
sys.modules.pop("main", None)
import main                                                           # noqa: E402

health = asyncio.run(main.health())
check("/health reports the bucket and the served version",
      health["trust_model_bucket"]["serving_version"] == "trust-v2.0-r1"
      and health["models"]["trust"]["source"] == "bucket", str(health.get("trust_model_bucket")))

request = main.TrustRequest(avg_rating=4.6, completed_trips=80, cancellation_rate=0.04,
                            sentiment_score=0.5, complaint_count=0, account_age_days=300,
                            acceptance_rate=0.92)
response = asyncio.run(main.predict_trust(request))
response = response if isinstance(response, dict) else response.model_dump()
check("/trust/predict answers with the bucket model's version",
      response.get("model_version") == "trust-v2.0-r1", str(response)[:200])

publish(fake, *bundled_files(version="trust-v2.0-r2"))
allow_next_check(reg)
refreshed = asyncio.run(main.refresh_trust_model(caller_uid=None))
check("POST /models/trust/refresh loads the new model",
      refreshed["serving_version"] == "trust-v2.0-r2", str(refreshed)[:200])
check("/models/trust shows source 'bucket'",
      asyncio.run(main.get_model("trust"))["source"] == "bucket")
routes = {(r.path, m) for r in main.app.routes for m in getattr(r, "methods", [])}
check("refresh route is registered", ("/models/trust/refresh", "POST") in routes)

passed, total = sum(results), len(results)
print(f"\n{passed}/{total} checks passed")
sys.exit(0 if passed == total else 1)
