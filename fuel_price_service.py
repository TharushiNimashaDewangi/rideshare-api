"""
fuel_price_service.py
─────────────────────────────────────────────────────────────
Live fuel price signal for the vehicle-aware Cost Prediction
Model (see cost_model_training/train_cost_model.py, v2).

No official, free, Sri-Lanka-specific retail pump-price API
exists -- CEYPETCO (the state fuel corporation) publishes price
revisions only via its own JavaScript-rendered website and press
releases, with no public API, and its pages return no price
content to a plain HTTP fetch (confirmed while building this
module: every CEYPETCO price page fetched came back as an empty
HTML shell with no price text, the signature of a client-side-
rendered page a backend scraper would also see, so a real scrape
was not built here).

This service instead calls oilpriceapi.com's free-tier Brent
crude oil API and uses TODAY's published day-over-day percentage
change to nudge a documented, periodically-updated LOCAL base
LKR/litre rate up or down. This is a disclosed PROXY signal, not
a claim that Sri Lankan retail price tracks world crude 1:1 --
retail here is government-set by CEYPETCO and revised in discrete
jumps every few weeks, not daily. The percentage move is clipped
to +/-5% per call so a single volatile crude-market day can't
swing the quoted fare further than CEYPETCO's own periodic
revisions typically do -- cite this limitation directly in the
thesis's data section.

Same "optional service degrades gracefully" rule as
blockchain_service.py and cost_share_service.py: if the API key
is missing, the call fails, times out, or the response is
malformed, this falls back to the last successfully fetched value
for this process, and if there is none yet, to the documented
base rate -- it NEVER raises, so a dead or rate-limited third-
party API can never take down Cloud Run or block a ride from
being published. Every result tells the caller which source it
actually got ("live" / "cached" / "fallback") via
GET /fuel-price/current's `source` field.

One-time setup (do this yourself -- never share the key in chat
or commit it to the repo):
  1. Sign up free at https://www.oilpriceapi.com/auth/signup
  2. Set the OILPRICEAPI_KEY environment variable (Cloud Run: as
     a secret / env var in the service config; locally: a .env
     file or `export OILPRICEAPI_KEY=...` before running main.py).
Free tier: a 7-day/10,000-request trial, then 50 requests/day --
the 30-minute cache below keeps this project comfortably under
that limit even with regular use.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""

import logging
import os
import time

import requests

logger = logging.getLogger(__name__)

OILPRICEAPI_KEY = os.getenv("OILPRICEAPI_KEY", "")
OILPRICEAPI_URL = "https://api.oilpriceapi.com/v1/prices/latest"
BRENT_CODE = "BRENT_CRUDE_USD"   # commodity code per docs.oilpriceapi.com (checked 10 Nov 2026)
REQUEST_TIMEOUT_S = 5

# Disclosed assumption (see cost_model_training/train_cost_model.py's
# module docstring for the full citation) -- documented local base
# rate, anchored to CEYPETCO's most recent public revision (Petrol 92
# Octane, effective 30 May 2026: Rs. 434/l). Update this constant by
# hand whenever CEYPETCO revises prices; it is the floor this whole
# service degrades to whenever the live signal is unavailable.
BASE_PETROL_LKR_PER_LITER = 434.0
MAX_ADJUSTMENT_PCT = 5.0   # clip crude's day-over-day swing to +/-5%

# Cache TTL -- the free tier is 50 requests/day after the trial week,
# so a shared ride app must not call the live API on every single
# /fuel-price/current hit.
CACHE_TTL_S = 30 * 60   # 30 minutes


class FuelPriceService:
    """
    Usage:
        fuel_price_service.get_current_price_lkr_per_liter()
        -> {"price_lkr_per_liter": 437.2, "source": "live",
            "fetched_at": 1716000000.0}
    """

    def __init__(self):
        self._cached_price = None
        self._cached_at = None

    @property
    def _cache_is_fresh(self) -> bool:
        return (
            self._cached_price is not None
            and self._cached_at is not None
            and (time.time() - self._cached_at) < CACHE_TTL_S
        )

    def get_current_price_lkr_per_liter(self) -> dict:
        if self._cache_is_fresh:
            return {
                "price_lkr_per_liter": self._cached_price,
                "source": "cached",
                "fetched_at": self._cached_at,
            }

        if not OILPRICEAPI_KEY:
            logger.warning(
                "⚠️  OILPRICEAPI_KEY not set -- fuel price service disabled, "
                "using documented base rate."
            )
            return self._fallback()

        try:
            resp = requests.get(
                OILPRICEAPI_URL,
                params={"by_code": BRENT_CODE},
                headers={
                    "Authorization": f"Token {OILPRICEAPI_KEY}",
                    "Content-Type": "application/json",
                },
                timeout=REQUEST_TIMEOUT_S,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            # The API reports the move under data.changes["24h"].percent and
            # omits the window when no honest comparison exists. A missing
            # value must NOT be treated as 0% and reported as "live".
            change_24h = (data.get("changes") or {}).get("24h") or {}
            raw_pct = change_24h.get("percent")
            if raw_pct is None:
                logger.warning("⚠️  Fuel price API returned no 24h change for %s -- "
                               "using cached/base rate.", BRENT_CODE)
                return self._fallback()
            raw_pct = float(raw_pct)
            change_pct = max(-MAX_ADJUSTMENT_PCT, min(MAX_ADJUSTMENT_PCT, raw_pct))

            price = round(BASE_PETROL_LKR_PER_LITER * (1 + change_pct / 100), 2)
            self._cached_price = price
            self._cached_at = time.time()

            logger.info(
                "✅ Fuel price live: Brent 24h change %.2f%% (applied %.2f%%, limit ±%.0f%%) -> %.2f LKR/l",
                raw_pct, change_pct, MAX_ADJUSTMENT_PCT, price,
            )
            return {
                "price_lkr_per_liter": price,
                "source": "live",
                "fetched_at": self._cached_at,
            }

        except Exception as e:
            logger.warning("⚠️  Fuel price API call failed: %s", e)
            return self._fallback()

    def _fallback(self) -> dict:
        if self._cached_price is not None:
            return {
                "price_lkr_per_liter": self._cached_price,
                "source": "cached",
                "fetched_at": self._cached_at,
            }
        return {
            "price_lkr_per_liter": BASE_PETROL_LKR_PER_LITER,
            "source": "fallback",
            "fetched_at": None,
        }


# Module-level singleton -- same pattern as blockchain_service.py's
# `blockchain` and cost_share_service.py's `cost_share_service`.
fuel_price_service = FuelPriceService()
