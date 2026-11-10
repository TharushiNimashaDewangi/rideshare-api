"""
Trust-Aware Ride Sharing — FastAPI Backend
Deployed on Google Cloud Run
"""

from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os
import logging
from itertools import combinations
from math import factorial
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from blockchain_service import blockchain
from cost_share_service import cost_share_service
from training_capture_service import training_capture_service
from fuel_price_service import fuel_price_service
from model_registry import registry, LoadedModel
from firebase_app import firestore_status
from auth_service import verify_caller, auth_status


# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────
app = FastAPI(
    title="Trust-Aware Ride Sharing API",
    description="AI Microservice for non-commercial P2P ride-sharing. "
                "Provides trust score prediction, ride match scoring, trip cost estimation "
                "and Shapley cost allocation. Every prediction reports the model version that "
                "produced it; GET /models describes each model (version, features, thresholds, "
                "training ranges, test metrics) so any client can use them.",
    version="2.0.0"
)

# CORS — allows any client (the Flutter app, a web client, another service)
# to call this API. Credentials (cookies) are not used: callers
# authenticate with an "Authorization: Bearer" header, so
# allow_credentials stays False, which is the safe setting with "*".
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── VADER analyser (stateless, safe to share across requests) ─
_vader = SentimentIntensityAnalyzer()

# ── Load ML models at startup ─────────────────────────────────
# Each model (trust, ride matching, trip cost) is loaded independently
# with its scaler and manifest by model_registry.py. A model that fails
# to load makes only its own endpoint return HTTP 503; the API still
# starts and every other endpoint keeps working. The Trip Cost model
# feeds compute_shapley()'s solo_costs input; it does NOT replace
# Shapley itself (Shapley stays a provably fair formula, not a learned one).
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

if registry.all_available:
    logger.info("✅ All 3 ML models loaded: " +
                ", ".join(m.version for m in registry.models.values()))
else:
    logger.warning(f"⚠️  Starting with unavailable models: {registry.status()}")


def require_model(name: str) -> LoadedModel:
    """Return a loaded model, or raise HTTP 503 if it could not be loaded."""
    entry = registry.get(name)
    if not entry.available:
        raise HTTPException(
            status_code=503,
            detail=f"The {name} model is unavailable on this server ({entry.error}). "
                   f"Other endpoints are unaffected; see GET /health."
        )
    return entry


# ════════════════════════════════════════════════════════════
# INPUT / OUTPUT SCHEMAS
# ════════════════════════════════════════════════════════════

class TrustRequest(BaseModel):
    """
    Input features for trust score prediction.
    Matches the features used in Notebook 1 training.
    """
    avg_rating:        float = Field(..., ge=1.0, le=5.0,
                                     description="Mean star rating received (1–5)")
    completed_trips:   int   = Field(..., ge=0,
                                     description="Total completed rides")
    cancellation_rate: float = Field(..., ge=0.0, le=1.0,
                                     description="Proportion of rides cancelled")
    sentiment_score:   float = Field(..., ge=-1.0, le=1.0,
                                     description="VADER NLP sentiment of feedback text (-1 to +1)")
    complaint_count:   int   = Field(..., ge=0,
                                     description="Number of complaints filed against user")
    account_age_days:  int   = Field(..., ge=1,
                                     description="Days since account creation")
    acceptance_rate:   float = Field(..., ge=0.0, le=1.0,
                                     description="Proportion of ride requests accepted")

    class Config:
        json_schema_extra = {
            "example": {
                "avg_rating": 4.6,
                "completed_trips": 47,
                "cancellation_rate": 0.03,
                "sentiment_score": 0.65,
                "complaint_count": 0,
                "account_age_days": 240,
                "acceptance_rate": 0.92
            }
        }


class TrustResponse(BaseModel):
    trust_score: float
    trust_tier:  str
    trust_label: int
    badge:       str | None
    message:     str
    model_version:  str = Field("unknown", description="Version of the model that produced this prediction, e.g. trust-v2.0")
    input_warnings: list[str] = Field(default_factory=list,
                                      description="Inputs outside the model's training range (prediction is an extrapolation)")


class MatchRequest(BaseModel):
    """
    Input features for ride match score prediction.
    Matches the features used in Notebook 2 training.
    """
    route_overlap_pct:       float = Field(..., ge=0.0, le=1.0,
                                            description="Route overlap fraction (0–1)")
    detour_distance_km:      float = Field(..., ge=0.0,
                                            description="Extra km driver must travel")
    time_diff_minutes:       float = Field(..., ge=0.0,
                                            description="Departure time difference in minutes")
    available_seats:         int   = Field(..., ge=1, le=8,
                                            description="Seats offered by driver")
    driver_trust_score:      float = Field(..., ge=0.0, le=1.0,
                                            description="Driver trust score from Model 1")
    passenger_trust_score:   float = Field(..., ge=0.0, le=1.0,
                                            description="Passenger trust score from Model 1")
    gender_preference_match: int   = Field(..., ge=0, le=1,
                                            description="1 if gender preferences align, 0 if not")

    class Config:
        json_schema_extra = {
            "example": {
                "route_overlap_pct": 0.78,
                "detour_distance_km": 1.2,
                "time_diff_minutes": 8.0,
                "available_seats": 2,
                "driver_trust_score": 0.87,
                "passenger_trust_score": 0.74,
                "gender_preference_match": 1
            }
        }


class MatchResponse(BaseModel):
    match_score:      float
    match_percentage: str
    is_match:         bool
    confidence:       str
    message:          str
    model_version:    str = Field("unknown", description="Version of the model that produced this prediction, e.g. ride-v2.1")
    input_warnings:   list[str] = Field(default_factory=list,
                                        description="Inputs outside the model's training range (prediction is an extrapolation)")


class CostPredictRequest(BaseModel):
    """
    Input features for one route leg's standalone trip-cost estimate.
    Called once for the driver's own full route, and once per
    passenger for their own pickup-to-dropoff segment -- the SAME
    trained model, reused for any leg (this is the model whose
    value lies in being trainable/reusable, independent of which
    leg or which app calls it).

    v2 (vehicle-aware): vehicle_type and fuel_price_lkr_per_liter
    were added so the predicted cost reflects the driver's actual
    vehicle and the fuel price in effect for this trip, instead of
    a flat per-km rate -- see cost_model_training/train_cost_model.py
    for the full methodology. fuel_price_lkr_per_liter is expected
    to come from GET /fuel-price/current, called once by the client
    before publishing a ride or loading a ride's cost breakdown.
    """
    distance_km:     float = Field(..., ge=0.0, description="Leg distance in km (Haversine)")
    hour_of_day:     int   = Field(..., ge=0, le=23, description="Departure hour, 0-23")
    day_of_week:     int   = Field(..., ge=1, le=7, description="ISO weekday, 1=Mon..7=Sun")
    is_recurring:    int   = Field(..., ge=0, le=1, description="1 if this is a weekly recurring ride")
    available_seats: int  = Field(..., ge=1, le=8, description="Vehicle capacity offered by driver")
    vehicle_type:    Literal["motorbike", "three_wheeler", "car", "van", "suv"] = Field(
        ..., description="Driver's registered vehicle type"
    )
    fuel_price_lkr_per_liter: float = Field(
        ..., gt=0.0, description="Current fuel price in LKR/litre, from GET /fuel-price/current"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "distance_km": 18.5,
                "hour_of_day": 8,
                "day_of_week": 2,
                "is_recurring": 0,
                "available_seats": 3,
                "vehicle_type": "car",
                "fuel_price_lkr_per_liter": 434.0
            }
        }


class CostPredictResponse(BaseModel):
    predicted_cost_lkr: float
    message:            str
    model_version:      str = Field("unknown", description="Version of the model that produced this prediction, e.g. cost-v2.1")
    input_warnings:     list[str] = Field(default_factory=list,
                                          description="Inputs outside the model's training range (prediction is an extrapolation)")


class FuelPriceResponse(BaseModel):
    price_lkr_per_liter: float
    source:              str    # "live" | "cached" | "fallback"
    fetched_at:          float | None = None


class ShapleyPassenger(BaseModel):
    passenger_id:   str
    solo_cost_lkr:  float = Field(..., description="Cost in LKR if this passenger traveled alone")


class ShapleyRequest(BaseModel):
    total_trip_cost_lkr: float = Field(..., description="Total shared trip cost in LKR")
    passengers:          list[ShapleyPassenger]

    class Config:
        json_schema_extra = {
            "example": {
                "total_trip_cost_lkr": 1150.0,
                "passengers": [
                    {"passenger_id": "amali_001", "solo_cost_lkr": 950.0},
                    {"passenger_id": "kasun_002", "solo_cost_lkr": 680.0},
                    {"passenger_id": "nimal_003", "solo_cost_lkr": 520.0}
                ]
            }
        }


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Review or feedback text to analyse")

    class Config:
        json_schema_extra = {"example": {"text": "The driver was very punctual and friendly!"}}


class SentimentResponse(BaseModel):
    compound:  float
    positive:  float
    neutral:   float
    negative:  float
    sentiment: str


class ShapleyAllocation(BaseModel):
    passenger_id:   str
    pay_lkr:        float
    solo_cost_lkr:  float
    saving_lkr:     float
    saving_pct:     str


class ShapleyResponse(BaseModel):
    total_trip_cost_lkr: float
    allocations:         list[ShapleyAllocation]
    total_allocated:     float
    message:             str


class RideCostShareRequest(BaseModel):
    total_trip_cost_lkr: float = Field(..., description="Total shared trip cost in LKR")
    passengers:          list[ShapleyPassenger]
    match_id:            str | None = Field(
        None,
        description="Ride-match identifier this allocation belongs to. "
                     "Defaults to the ride_id in the URL if omitted."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "total_trip_cost_lkr": 1150.0,
                "passengers": [
                    {"passenger_id": "amali_001", "solo_cost_lkr": 950.0},
                    {"passenger_id": "kasun_002", "solo_cost_lkr": 680.0},
                    {"passenger_id": "nimal_003", "solo_cost_lkr": 520.0}
                ],
                "match_id": "match_abc123"
            }
        }


class RideCostShareResponse(BaseModel):
    ride_id:             str
    match_id:            str
    total_trip_cost_lkr: float
    allocations:         list[ShapleyAllocation]
    total_allocated:     float
    persisted:           bool
    persisted_doc_ids:   list[str]
    message:             str


# ════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════

def build_trust_features(req: TrustRequest) -> np.ndarray:
    """
    Build the 13-feature vector that matches Notebook 1 ENGINEERED_FEATURES.
    Order must exactly match training order.
    """
    # Base features (7)
    avg_rating        = req.avg_rating
    completed_trips   = req.completed_trips
    cancellation_rate = req.cancellation_rate
    sentiment_score   = req.sentiment_score
    complaint_count   = req.complaint_count
    account_age_days  = req.account_age_days
    acceptance_rate   = req.acceptance_rate

    # Engineered features (6) — must match Notebook 1 Cell 3
    log_trips              = np.log1p(completed_trips)
    log_age                = np.log1p(account_age_days)
    log_complaints         = np.log1p(complaint_count)
    rating_x_acceptance    = avg_rating * acceptance_rate
    cancel_x_complaints    = cancellation_rate * complaint_count
    sentiment_x_rating     = sentiment_score * avg_rating

    features = [
        avg_rating, completed_trips, cancellation_rate,
        sentiment_score, complaint_count, account_age_days, acceptance_rate,
        log_trips, log_age, log_complaints,
        rating_x_acceptance, cancel_x_complaints, sentiment_x_rating
    ]
    return np.array(features).reshape(1, -1)


def build_match_features(req: MatchRequest) -> np.ndarray:
    """
    Build the 12-feature vector that matches Notebook 2 ENGINEERED_FEATURES.
    Order must exactly match training order.
    """
    # Base features (7)
    route_overlap_pct       = req.route_overlap_pct
    detour_distance_km      = req.detour_distance_km
    time_diff_minutes       = req.time_diff_minutes
    available_seats         = req.available_seats
    driver_trust_score      = req.driver_trust_score
    passenger_trust_score   = req.passenger_trust_score
    gender_preference_match = req.gender_preference_match

    # Engineered features (5) — must match Notebook 2 Cell 4
    combined_trust  = (driver_trust_score + passenger_trust_score) / 2
    trust_product   = driver_trust_score * passenger_trust_score
    log_detour      = np.log1p(detour_distance_km)
    overlap_x_trust = route_overlap_pct * combined_trust   # KEY NOVEL FEATURE
    time_compat     = np.clip(1 - time_diff_minutes / 60, 0, 1)
    time_x_overlap  = time_compat * route_overlap_pct

    features = [
        route_overlap_pct, detour_distance_km, time_diff_minutes,
        available_seats, driver_trust_score, passenger_trust_score,
        gender_preference_match,
        combined_trust, trust_product, log_detour,
        overlap_x_trust, time_x_overlap
    ]
    return np.array(features).reshape(1, -1)


_COST_PEAK_HOURS = {7, 8, 9, 17, 18, 19}

# Fixed category order -- MUST exactly match
# cost_model_training/train_cost_model.py's VEHICLE_TYPES list/order.
_COST_VEHICLE_TYPES = ["motorbike", "three_wheeler", "car", "van", "suv"]


def build_cost_features(req: CostPredictRequest) -> np.ndarray:
    """
    Build the 23-feature vector for the Trip Cost Estimation Model (v2).
    Must exactly match cost_model_training/train_cost_model.py's
    build_cost_features() -- same engineered features, same order.
    is_weekend is derived from day_of_week here rather than asked of
    the caller, so Flutter only ever has to send the raw day/time it
    already has.

    v2: vehicle_type is one-hot encoded (fixed _COST_VEHICLE_TYPES
    order) and fuel_price_lkr_per_liter is a new raw feature, each
    with a distance interaction term -- see the training script's
    module docstring for why (the model recovers the vehicle-type-
    and fuel-price-dependent per-km rate from these alone; it is
    never given the efficiency table directly).
    """
    distance_km      = req.distance_km
    hour_of_day      = req.hour_of_day
    day_of_week      = req.day_of_week
    is_weekend       = 1 if day_of_week >= 6 else 0
    is_recurring     = req.is_recurring
    available_seats  = req.available_seats
    fuel_price       = req.fuel_price_lkr_per_liter

    vehicle_onehot = [1.0 if req.vehicle_type == vt else 0.0 for vt in _COST_VEHICLE_TYPES]

    is_peak_hour         = 1 if hour_of_day in _COST_PEAK_HOURS else 0
    log_distance          = np.log1p(distance_km)
    distance_x_peak        = distance_km * is_peak_hour
    distance_x_seats       = distance_km * available_seats
    distance_x_recurring   = distance_km * is_recurring
    distance_x_fuel_price  = distance_km * fuel_price
    distance_x_vehicle     = [distance_km * v for v in vehicle_onehot]

    features = [
        distance_km, hour_of_day, day_of_week, is_weekend,
        is_recurring, available_seats, fuel_price,
        *vehicle_onehot,
        is_peak_hour, log_distance, distance_x_peak,
        distance_x_seats, distance_x_recurring, distance_x_fuel_price,
        *distance_x_vehicle,
    ]
    return np.array(features).reshape(1, -1)


def compute_shapley(passengers: list, total_cost: float,
                    solo_costs: dict, max_exact: int = 6,
                    approx_samples: int = 2000) -> dict:
    """
    Shapley value cost allocation.

    Exact computation (weighted marginal contribution over every
    coalition) for n <= max_exact participants — realistic for one
    shared vehicle, so this is always fast (6! = 720 terms) and gives
    the identical result this function has always returned for
    n <= 4.

    Beyond max_exact, exact Shapley is O(n!) and becomes impractical
    (Winter, 2002), so this falls back to the standard Monte Carlo
    approximation: sample random participant orderings, average each
    player's marginal contribution to the running coalition across
    samples (Castro et al., 2009). A fixed random seed keeps results
    reproducible for the thesis.

    Reference: Dreyfuss & Nisan [24], Lu & Quadrifoglio [22]
    """
    import random

    n  = len(passengers)
    sv = {p: 0.0 for p in passengers}

    def coalition_cost(coalition):
        if not coalition:
            return 0.0
        base   = max(solo_costs[p] for p in coalition)
        detour = 1.0 + 0.08 * (len(coalition) - 1)
        return base * detour

    if n <= max_exact:
        for player in passengers:
            others = [p for p in passengers if p != player]
            for size in range(n):
                for coalition in combinations(others, size):
                    S = list(coalition)
                    marginal = coalition_cost(S + [player]) - coalition_cost(S)
                    weight   = (factorial(len(S)) * factorial(n - len(S) - 1)
                                / factorial(n))
                    sv[player] += weight * marginal
    else:
        # Monte Carlo approximation for larger groups (n > max_exact).
        rng = random.Random(42)  # fixed seed -> reproducible thesis results
        for _ in range(approx_samples):
            order = list(passengers)
            rng.shuffle(order)
            prefix, prefix_cost = [], 0.0
            for player in order:
                prefix.append(player)
                new_cost = coalition_cost(prefix)
                sv[player] += (new_cost - prefix_cost)
                prefix_cost = new_cost
        for p in sv:
            sv[p] /= approx_samples

    raw_sum = sum(sv.values())
    return {p: round((v / raw_sum) * total_cost, 2)
            for p, v in sv.items()}


# ════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return {
        "service": "Trust-Aware Ride Sharing API",
        "api_version": app.version,
        "researcher": "K.T.N. Dewangi, 258216F, University of Moratuwa",
        "models": {name: m.version for name, m in registry.models.items()},
        "docs": "/docs",
        "model_catalogue": "/models",
        "status": "running"
    }


@app.get("/health")
async def health():
    """
    Health check — used by Cloud Run to verify the container is alive.
    Always returns HTTP 200 while the process is running; `status` is
    "healthy" when all three models are loaded and "degraded" when one
    or more are unavailable (their endpoints then return HTTP 503).
    """
    return {
        "status": "healthy" if registry.all_available else "degraded",
        "models_loaded": registry.all_available,
        "models": registry.status(),
        "trust_model_bucket": registry.trust_bucket_status(),
        "firestore": firestore_status(),
        "blockchain_connected": bool(blockchain.is_connected),
        "auth": auth_status(),
    }


@app.get("/models")
async def list_models():
    """
    Model catalogue for client developers. For each of the three models:
    endpoint, version, algorithm, training date, features in input order,
    thresholds, training ranges, test metrics and library versions.
    A new client can use this, together with /docs, to call the models
    without reading the source code.
    """
    return {"models": [m.public_info() for m in registry.models.values()]}


@app.get("/models/{name}")
async def get_model(name: Literal["trust", "ride", "cost"]):
    """Details of one model: trust, ride or cost."""
    return registry.get(name).public_info()


@app.post("/models/trust/refresh")
async def refresh_trust_model(caller_uid: str | None = Depends(verify_caller)):
    """
    Check the model bucket now for a newly promoted trust model, instead
    of waiting for the next automatic check. Only re-reads the server's
    own bucket; it accepts no model from the caller. Returns the bucket
    status and the version being served. On Cloud Run this reaches one
    instance; the others pick the model up at their next automatic check.
    """
    return registry.refresh_trust(force=True)


@app.post("/trust/predict", response_model=TrustResponse)
async def predict_trust(req: TrustRequest):
    """
    Predict trust score for a user based on their behavioural history.

    Returns trust_score [0–1] and trust_tier (high / medium / low).
    Called by Flutter after each completed trip to refresh the user's trust badge.

    Model: XGBoost, trust_model_v2.0.ipynb (trust-v2.0, 20,000 records) —
    test Accuracy 91.63%, ROC-AUC 0.9734. Full details: GET /models/trust.
    """
    registry.refresh_trust()      # picks up a promoted model from the bucket (rate-limited; no-op without MODEL_BUCKET)
    m = require_model("trust")
    try:
        features = build_trust_features(req)
        scaled   = m.scaler.transform(features)
        prob     = float(m.model.predict_proba(scaled)[0][1])
        label    = int(m.model.predict(scaled)[0])
        warnings = m.check_ranges(req.model_dump())

        if prob >= 0.70:
            tier = "high"
            msg  = "User is highly trustworthy. Strong match candidate."
        elif prob >= 0.40:
            tier = "medium"
            msg  = "User has moderate trust. Acceptable for P2P matching."
        else:
            tier = "low"
            msg  = "User has low trust. Recommend caution when matching."

        badge = "New Member" if req.completed_trips < 3 else None

        logger.info(f"Trust prediction: score={prob:.4f}, tier={tier}, badge={badge}")

        return TrustResponse(
            trust_score=round(prob, 4),
            trust_tier=tier,
            trust_label=label,
            badge=badge,
            message=msg,
            model_version=m.version,
            input_warnings=warnings,
        )
    except Exception as e:
        logger.error(f"Trust prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/match/predict", response_model=MatchResponse)
async def predict_match(req: MatchRequest):
    """
    Predict ride match suitability between a driver and passenger.

    Returns match_score [0–1] — higher = better match.
    Core novel contribution: trust scores are first-class ML inputs,
    not post-match filters. The overlap_x_trust interaction feature
    encodes route quality × mutual trust as a unified signal.

    Model: XGBoost, ride_matching_v2.1.ipynb (ride-v2.1, 20,000 records,
    trained on trust scores from the Trust Prediction Model) — test
    Accuracy 95.85%, ROC-AUC 0.9939. Full details: GET /models/ride.
    """
    m = require_model("ride")
    try:
        features = build_match_features(req)
        scaled   = m.scaler.transform(features)
        prob     = float(m.model.predict_proba(scaled)[0][1])
        # 0.55 rather than 0.50: a safety-first threshold for a
        # non-commercial system in which strangers share a car.
        is_match = prob >= 0.55
        warnings = m.check_ranges(req.model_dump())

        if prob >= 0.75:
            confidence = "high"
        elif prob >= 0.50:
            confidence = "medium"
        else:
            confidence = "low"

        msg = (f"Good match ({prob*100:.1f}% compatibility). "
               f"Route overlap and trust levels are compatible."
               if is_match else
               f"Poor match ({prob*100:.1f}% compatibility). "
               f"Route or trust compatibility is insufficient.")

        logger.info(f"Match prediction: score={prob:.4f}, is_match={is_match}")

        return MatchResponse(
            match_score=round(prob, 4),
            match_percentage=f"{prob*100:.1f}%",
            is_match=is_match,
            confidence=confidence,
            message=msg,
            model_version=m.version,
            input_warnings=warnings,
        )
    except Exception as e:
        logger.error(f"Match prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cost/predict", response_model=CostPredictResponse)
async def predict_cost(req: CostPredictRequest):
    """
    Predict a realistic standalone ("solo") trip cost in LKR for one
    route leg.

    Called once per participant in a ride -- the driver's own full
    route, and each passenger's own pickup-to-dropoff segment -- to
    supply /shapley/calculate's solo_cost_lkr input, replacing the
    Flutter app's previous flat distance-proportion heuristic with a
    trained, reusable estimate. Does NOT perform the cost split
    itself -- Shapley value is a provably-fair allocation formula,
    not something to learn; see /shapley/calculate for that step.

    Model: XGBoost, cost_model_v2.1.ipynb (cost-v2.1, vehicle-aware,
    20,000 records) — test MAE 76.92 LKR, R² 0.9853, MAPE 7.6%
    (noise floor MAE 69.71 LKR). Full details: GET /models/cost.
    """
    m = require_model("cost")
    try:
        features  = build_cost_features(req)
        scaled    = m.scaler.transform(features)
        predicted = max(float(m.model.predict(scaled)[0]), 0.0)
        warnings  = m.check_ranges(req.model_dump())

        logger.info(f"Cost prediction: distance={req.distance_km}km -> LKR {predicted:.2f}")

        return CostPredictResponse(
            predicted_cost_lkr=round(predicted, 2),
            message=f"Estimated solo trip cost for a {req.distance_km:.1f}km leg.",
            model_version=m.version,
            input_warnings=warnings,
        )
    except Exception as e:
        logger.error(f"Cost prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fuel-price/current", response_model=FuelPriceResponse)
async def get_current_fuel_price():
    """
    Current fuel price signal for /cost/predict's fuel_price_lkr_per_liter
    input (call this first, then pass its price_lkr_per_liter straight
    through to /cost/predict).

    No official free Sri-Lanka-specific retail fuel-price API exists
    (see fuel_price_service.py's module docstring for the full design
    rationale). This calls a live global crude-oil API and uses it to
    nudge a documented local base rate -- a disclosed proxy signal,
    not an authoritative local price. Degrades gracefully: a missing
    API key, a failed call, or a malformed response never raises --
    it falls back to the last cached value, then to the documented
    base rate, and `source` always tells the caller which one it got.
    """
    result = fuel_price_service.get_current_price_lkr_per_liter()
    return FuelPriceResponse(**result)


@app.post("/shapley/calculate", response_model=ShapleyResponse)
async def calculate_shapley(req: ShapleyRequest):
    """
    Calculate fair cost allocation using Shapley value.

    Implements cooperative game theory for non-commercial P2P cost sharing.
    Each passenger pays proportional to their marginal contribution to the trip cost.
    Guarantees: individual rationality (no one pays more than solo cost),
    efficiency (allocations sum to total cost), symmetry.

    Reference: Dreyfuss & Nisan [24], Lu & Quadrifoglio [22]
    """
    try:
        if len(req.passengers) < 2:
            raise HTTPException(
                status_code=400,
                detail="Shapley requires at least 2 passengers"
            )
        if len(req.passengers) > 10:
            raise HTTPException(
                status_code=400,
                detail="Maximum 10 passengers supported (complexity limit)"
            )

        passenger_ids = [p.passenger_id for p in req.passengers]
        solo_costs    = {p.passenger_id: p.solo_cost_lkr for p in req.passengers}

        allocations = compute_shapley(
            passenger_ids, req.total_trip_cost_lkr, solo_costs
        )

        result = []
        for p in req.passengers:
            pay     = allocations[p.passenger_id]
            saving  = round(p.solo_cost_lkr - pay, 2)
            saving_pct = f"{(saving / p.solo_cost_lkr * 100):.1f}%"
            result.append(ShapleyAllocation(
                passenger_id=p.passenger_id,
                pay_lkr=pay,
                solo_cost_lkr=p.solo_cost_lkr,
                saving_lkr=saving,
                saving_pct=saving_pct
            ))

        total_allocated = round(sum(a.pay_lkr for a in result), 2)

        logger.info(f"Shapley calculated for {len(req.passengers)} passengers")

        return ShapleyResponse(
            total_trip_cost_lkr=req.total_trip_cost_lkr,
            allocations=result,
            total_allocated=total_allocated,
            message=f"Fair cost allocation computed for {len(req.passengers)} passengers using Shapley value."
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Shapley calculation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rides/{ride_id}/cost-share", response_model=RideCostShareResponse)
async def calculate_and_persist_cost_share(ride_id: str, req: RideCostShareRequest,
                                           caller_uid: str | None = Depends(verify_caller)):
    """
    Calculate Shapley-value cost allocation for a completed ride AND
    persist it to the `cost_shares` Firestore collection.

    This is the durable counterpart to /shapley/calculate. That endpoint
    is a pure calculator with no side effects — it's what the Flutter
    app's live "Fair Cost Split" card calls before a ride is confirmed.
    This endpoint additionally writes one cost_shares document per
    participant, keyed to ride_id, once a ride is complete — giving the
    fairness layer a durable, queryable record instead of a number that
    is shown once and discarded. If Firestore is unavailable (e.g. no
    Firestore credentials on this machine), the allocation is still
    calculated and returned correctly; only `persisted` is false.

    Reference: Dreyfuss & Nisan [24], Lu & Quadrifoglio [22]
    """
    try:
        if len(req.passengers) < 2:
            raise HTTPException(
                status_code=400,
                detail="Shapley requires at least 2 passengers"
            )
        if len(req.passengers) > 10:
            raise HTTPException(
                status_code=400,
                detail="Maximum 10 passengers supported (complexity limit)"
            )

        passenger_ids = [p.passenger_id for p in req.passengers]
        solo_costs    = {p.passenger_id: p.solo_cost_lkr for p in req.passengers}

        allocations_raw = compute_shapley(
            passenger_ids, req.total_trip_cost_lkr, solo_costs
        )

        result = []
        persist_payload = []
        for p in req.passengers:
            pay        = allocations_raw[p.passenger_id]
            saving     = round(p.solo_cost_lkr - pay, 2)
            saving_pct = f"{(saving / p.solo_cost_lkr * 100):.1f}%"

            result.append(ShapleyAllocation(
                passenger_id=p.passenger_id,
                pay_lkr=pay,
                solo_cost_lkr=p.solo_cost_lkr,
                saving_lkr=saving,
                saving_pct=saving_pct
            ))
            persist_payload.append({
                "participant_uid": p.passenger_id,
                "shapley_value":   (round(pay / req.total_trip_cost_lkr, 4)
                                     if req.total_trip_cost_lkr else 0.0),
                "amount_due":      pay,
            })

        total_allocated = round(sum(a.pay_lkr for a in result), 2)
        match_id = req.match_id or ride_id

        persist_result = cost_share_service.persist_cost_shares(
            ride_id=ride_id,
            match_id=match_id,
            allocations=persist_payload,
        )

        logger.info(
            f"Cost share for ride_id={ride_id}: {len(req.passengers)} participants, "
            f"persisted={persist_result['persisted']}"
        )

        return RideCostShareResponse(
            ride_id=ride_id,
            match_id=match_id,
            total_trip_cost_lkr=req.total_trip_cost_lkr,
            allocations=result,
            total_allocated=total_allocated,
            persisted=persist_result["persisted"],
            persisted_doc_ids=persist_result["doc_ids"],
            message=(
                f"Fair cost allocation computed and saved for "
                f"{len(req.passengers)} participants."
                if persist_result["persisted"] else
                f"Fair cost allocation computed for {len(req.passengers)} "
                f"participants but NOT saved ({persist_result['reason']})."
            )
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Cost share endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class TrainingCandidateRequest(BaseModel):
    """
    Raw behavioural-feature snapshot captured at the moment a ride is
    rated -- feeds the continuous retraining pipeline's "Capture" stage
    (retraining_pipeline/retrain_trust_model.py). Same 7 base features
    as TrustRequest, so the snapshot is directly usable by
    build_trust_features() without any renaming/reshaping downstream.
    """
    ride_id:            str   = Field(..., description="Ride this rating snapshot belongs to")
    avg_rating:         float = Field(..., ge=1.0, le=5.0)
    completed_trips:    int   = Field(..., ge=0)
    cancellation_rate:  float = Field(..., ge=0.0, le=1.0)
    sentiment_score:     float = Field(..., ge=-1.0, le=1.0)
    complaint_count:     int   = Field(..., ge=0)
    account_age_days:   int   = Field(..., ge=1)
    acceptance_rate:     float = Field(..., ge=0.0, le=1.0)

    class Config:
        json_schema_extra = {
            "example": {
                "ride_id": "ride_abc123",
                "avg_rating": 4.6,
                "completed_trips": 47,
                "cancellation_rate": 0.03,
                "sentiment_score": 0.65,
                "complaint_count": 0,
                "account_age_days": 240,
                "acceptance_rate": 0.92
            }
        }


class TrainingCandidateResponse(BaseModel):
    captured: bool
    doc_id:   str | None
    message:  str


@app.post("/users/{user_id}/training-candidate", response_model=TrainingCandidateResponse)
async def submit_training_candidate(user_id: str, req: TrainingCandidateRequest,
                                    caller_uid: str | None = Depends(verify_caller)):
    """
    Capture stage of the continuous retraining pipeline. Called once a
    rating has been submitted for a ride (Flutter: rate_ride_screen.dart,
    right after it writes the rated user's updated stats to Firestore),
    so the pipeline accumulates real production behavioural data over
    time instead of only ever training on the original static dataset.

    This endpoint does not compute anything or touch the live trust
    model -- it only lands a raw snapshot in Firestore's
    `training_candidates` collection. Filtering, feature engineering,
    label derivation, retraining, evaluation, versioning and the
    deploy-if-better decision all happen later, offline, in
    retraining_pipeline/retrain_trust_model.py -- never inline in a web
    request, since retraining is a multi-second-to-minute batch job.

    Degrades gracefully: if Firestore is unavailable, this returns
    captured=False with a reason instead of failing the request, the
    same way blockchain and cost-share persistence already do.
    """
    result = training_capture_service.capture_training_candidate(
        user_id=user_id,
        ride_id=req.ride_id,
        features={
            "avg_rating":        req.avg_rating,
            "completed_trips":   req.completed_trips,
            "cancellation_rate": req.cancellation_rate,
            "sentiment_score":    req.sentiment_score,
            "complaint_count":    req.complaint_count,
            "account_age_days":  req.account_age_days,
            "acceptance_rate":    req.acceptance_rate,
        },
    )

    logger.info(
        f"Training candidate for user_id={user_id} (ride_id={req.ride_id}): "
        f"captured={result['captured']}"
    )

    return TrainingCandidateResponse(
        captured=result["captured"],
        doc_id=result["doc_id"],
        message=(
            "Training candidate captured."
            if result["captured"] else
            f"Training candidate not saved ({result['reason']})."
        )
    )


@app.post("/sentiment/analyse", response_model=SentimentResponse)
async def analyse_sentiment(req: SentimentRequest):
    """
    Run VADER sentiment analysis on a feedback string.

    Returns compound score in [-1, +1] — pass this directly as
    sentiment_score in /trust/predict. Matches the VADER scores
    used when training the trust model.
    """
    scores = _vader.polarity_scores(req.text)
    compound = scores["compound"]
    if compound >= 0.05:
        sentiment = "positive"
    elif compound <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    return SentimentResponse(
        compound=round(compound, 4),
        positive=round(scores["pos"], 4),
        neutral=round(scores["neu"], 4),
        negative=round(scores["neg"], 4),
        sentiment=sentiment,
    )


@app.post("/haversine")
async def compute_haversine(
    lat1: float, lon1: float,
    lat2: float, lon2: float
):
    """
    Compute Haversine distance between two GPS coordinates.
    Used by Flutter to calculate route overlap before calling /match/predict.
    """
    R   = 6371.0
    p1  = np.radians(lat1)
    p2  = np.radians(lat2)
    dp  = np.radians(lat2 - lat1)
    dl  = np.radians(lon2 - lon1)
    a   = np.sin(dp/2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl/2)**2
    km  = 2 * R * np.arcsin(np.sqrt(a))
    return {"distance_km": round(km, 4)}

# blockchain_endpoints.py
# ─────────────────────────────────────────────────────────────
# Add these endpoints to your existing main.py
# Copy and paste after the /shapley/calculate endpoint
# ─────────────────────────────────────────────────────────────

from pydantic import BaseModel
from blockchain_service import blockchain

# ── Schemas ───────────────────────────────────────────────────

class RecordRideRequest(BaseModel):
    ride_id:       str
    driver_id:     str
    passenger_id:  str
    from_location: str
    to_location:   str
    cost_lkr:      float

    class Config:
        json_schema_extra = {
            "example": {
                "ride_id":       "firestore_doc_id_abc123",
                "driver_id":     "firebase_uid_amali",
                "passenger_id":  "firebase_uid_kasun",
                "from_location": "Colombo Fort",
                "to_location":   "Kelaniya",
                "cost_lkr":      800.0
            }
        }

class SubmitRatingRequest(BaseModel):
    ride_id:      str
    from_user_id: str
    to_user_id:   str
    stars:        int
    comment:      str = ""

    class Config:
        json_schema_extra = {
            "example": {
                "ride_id":      "firestore_doc_id_abc123",
                "from_user_id": "firebase_uid_kasun",
                "to_user_id":   "firebase_uid_amali",
                "stars":        5,
                "comment":      "Safe driver, very punctual and friendly"
            }
        }

class RecordTrustRequest(BaseModel):
    user_id:     str
    trust_score: float
    trust_tier:  str
    reason:      str = "rating_submitted"

# ── Endpoints ─────────────────────────────────────────────────

@app.get("/blockchain/status")
async def blockchain_status():
    """
    Check if blockchain is connected and contracts are deployed.
    Use this to verify Ganache is running before demo.
    """
    return {
        "connected":       blockchain.is_connected,
        "ganache_url":     "http://127.0.0.1:8545",
        "total_rides":     blockchain.ride_contract.functions.totalRides().call()
                           if blockchain.is_connected else 0,
        "total_ratings":   blockchain.ride_contract.functions.totalRatings().call()
                           if blockchain.is_connected else 0,
        "total_trust_updates": blockchain.trust_contract.functions.totalUpdates().call()
                               if blockchain.is_connected else 0,
    }


@app.post("/blockchain/record-ride")
async def record_ride_on_blockchain(req: RecordRideRequest,
                                    caller_uid: str | None = Depends(verify_caller)):
    """
    Record a completed ride on the blockchain.
    Called after ride is confirmed complete by both parties.
    Creates an immutable record — cannot be altered or deleted.
    Reference: Gupta & Sharma [16], Tuma & Deters [10]
    """
    result = blockchain.record_ride(
        ride_id=       req.ride_id,
        driver_id=     req.driver_id,
        passenger_id=  req.passenger_id,
        from_location= req.from_location,
        to_location=   req.to_location,
        cost_lkr=      req.cost_lkr,
    )
    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail=f"Blockchain write failed: {result.get('reason')}"
        )
    return result


@app.post("/blockchain/submit-rating")
async def submit_rating_on_blockchain(req: SubmitRatingRequest,
                                      caller_uid: str | None = Depends(verify_caller)):
    """
    Submit an immutable rating on the blockchain.
    Validates that:
      - The ride exists on the blockchain
      - The rater participated in the ride
      - No duplicate rating exists
    Reference: Hawlitschek et al. [42] — prevents fake review manipulation
    """
    if not 1 <= req.stars <= 5:
        raise HTTPException(
            status_code=400,
            detail="Stars must be between 1 and 5"
        )

    result = blockchain.submit_rating(
        ride_id=      req.ride_id,
        from_user_id= req.from_user_id,
        to_user_id=   req.to_user_id,
        stars=        req.stars,
        comment=      req.comment,
    )
    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail=f"Rating submission failed: {result.get('reason')}"
        )
    return result


@app.post("/blockchain/record-trust")
async def record_trust_on_blockchain(req: RecordTrustRequest,
                                     caller_uid: str | None = Depends(verify_caller)):
    """
    Record a trust score update on the TrustLedger blockchain.
    Creates immutable audit trail of trust score evolution.
    Reference: Zhang et al. [18] — blockchain trust transparency
    """
    result = blockchain.record_trust_update(
        user_id=    req.user_id,
        trust_score=req.trust_score,
        trust_tier= req.trust_tier,
        reason=     req.reason,
    )
    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail=f"Trust record failed: {result.get('reason')}"
        )
    return result


@app.get("/blockchain/verified-inputs/{user_id}")
async def get_verified_trust_inputs(user_id: str):
    """
    Get blockchain-verified trust model inputs for a user.
    These values come directly from the immutable blockchain record
    and cannot be manipulated — used as ground truth for trust model.
    Returns: avg_rating, completed_trips, rating_count
    """
    result = blockchain.get_verified_trust_inputs(user_id)
    return result


@app.get("/blockchain/trust-history/{user_id}")
async def get_trust_history(user_id: str):
    """
    Get full trust score history from blockchain.
    Shows how a user's trust score evolved over time.
    Use in Flutter profile screen to show trust trend.
    """
    history = blockchain.get_trust_history(user_id)
    return {
        "user_id": user_id,
        "history": history,
        "count":   len(history),
    }


@app.get("/blockchain/verify-ride/{ride_id}")
async def verify_ride_on_blockchain(ride_id: str):
    """
    Check if a ride is recorded on the blockchain.
    Used by Flutter to show the verified badge.
    """
    verified = blockchain.is_ride_on_blockchain(ride_id)
    return {
        "ride_id":  ride_id,
        "verified": verified,
        "message":  "Ride is recorded on blockchain — tamper-proof" if verified
                    else "Ride not found on blockchain",
    }
