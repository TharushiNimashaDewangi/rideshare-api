# blockchain_service.py
# ─────────────────────────────────────────────────────────────
# Web3.py service — connects FastAPI to Ganache blockchain
#
# Handles all smart contract interactions:
#   - Recording completed rides
#   - Submitting immutable ratings
#   - Reading verified trust data
#   - Recording trust score updates
#
# Research: A Trust-Aware Hybrid Architecture for
#           Non-Commercial Peer-to-Peer Ride-Sharing
# Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
# ─────────────────────────────────────────────────────────────

import json
import os
import logging
from web3 import Web3
try:
    from web3.middleware import geth_poa_middleware
except ImportError:
    try:
        from web3.middleware import ExtraDataToPOAMiddleware as geth_poa_middleware
    except ImportError:
        geth_poa_middleware = None

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────
GANACHE_URL = os.getenv("GANACHE_URL", "http://127.0.0.1:8545")
CONTRACTS_DIR    = os.path.join(os.path.dirname(__file__), "build", "contracts")

# ── Load contract ABI and address from Truffle build files ───
def _load_contract(w3: Web3, contract_name: str):
    """Load a deployed contract using Truffle build artifacts."""
    artifact_path = os.path.join(CONTRACTS_DIR, f"{contract_name}.json")

    if not os.path.exists(artifact_path):
        raise FileNotFoundError(
            f"Contract artifact not found: {artifact_path}\n"
            f"Run 'truffle migrate' first to deploy contracts."
        )

    with open(artifact_path) as f:
        artifact = json.load(f)

    abi = artifact["abi"]

    # Get the deployed network ID
    network_id = str(w3.eth.chain_id)
    networks   = artifact.get("networks", {})

    # Find the deployment for this network
    deployment = None
    for net_id, net_data in networks.items():
        deployment = net_data
        break  # use the first (and only) deployment

    if not deployment:
        raise ValueError(
            f"Contract {contract_name} not deployed. Run 'truffle migrate'."
        )

    address = deployment["address"]
    return w3.eth.contract(address=address, abi=abi)


class BlockchainService:
    """
    Service class for all blockchain interactions.

    Usage:
        bc = BlockchainService()
        bc.record_ride(ride_id="abc123", driver_id="uid1", ...)
        bc.submit_rating(ride_id="abc123", from_user="uid2", ...)
    """

    def __init__(self):
        self._connected = False
        self.w3         = None
        self.ride_contract  = None
        self.trust_contract = None
        self._connect()

    def _connect(self):
        """Connect to Ganache and load smart contracts."""
        try:
            self.w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
            if geth_poa_middleware is not None:
                try:
                    self.w3.middleware_onion.inject(geth_poa_middleware, layer=0)
                except Exception as e:
                    logger.warning("⚠️  Failed to inject POA middleware: %s", e)

            if not self.w3.is_connected():
                logger.warning(
                    "⚠️  Cannot connect to Ganache at %s. "
                    "Blockchain features disabled. Start Ganache first.",
                    GANACHE_URL
                )
                return

            # Use the first Ganache account as the contract owner
            self.account = self.w3.eth.accounts[0]

            # Load deployed contracts
            self.ride_contract  = _load_contract(self.w3, "RideRecord")
            self.trust_contract = _load_contract(self.w3, "TrustLedger")

            self._connected = True
            logger.info(
                "✅ Blockchain connected: %s | "
                "RideRecord: %s | TrustLedger: %s",
                GANACHE_URL,
                self.ride_contract.address,
                self.trust_contract.address,
            )

        except FileNotFoundError as e:
            logger.warning("⚠️  Contracts not deployed: %s", e)
        except Exception as e:
            logger.warning("⚠️  Blockchain connection failed: %s", e)

    @property
    def is_connected(self) -> bool:
        return self._connected and self.w3 is not None

    def _tx_opts(self) -> dict:
        """Standard transaction options."""
        return {
            "from":     self.account,
            "gas":      500_000,
            "gasPrice": self.w3.to_wei("20", "gwei"),
        }

    # ══════════════════════════════════════════════════════════
    # WRITE — RIDES
    # ══════════════════════════════════════════════════════════

    def record_ride(
        self,
        ride_id:       str,
        driver_id:     str,
        passenger_id:  str,
        from_location: str,
        to_location:   str,
        cost_lkr:      float,
    ) -> dict:
        """
        Record a completed ride on the blockchain.
        Called after both parties confirm the ride is complete.

        Returns dict with transaction hash and block number.
        """
        if not self.is_connected:
            return {"success": False, "reason": "Blockchain not connected"}

        try:
            # Check if already recorded
            exists = self.ride_contract.functions.rideExists(ride_id).call()
            if exists:
                return {
                    "success":  True,
                    "reason":   "Already recorded",
                    "verified": True,
                }

            # Convert LKR to integer (× 100 to handle decimals)
            cost_int = int(cost_lkr * 100)

            tx_hash = self.ride_contract.functions.recordRide(
                ride_id,
                driver_id,
                passenger_id,
                from_location,
                to_location,
                cost_int,
            ).transact(self._tx_opts())

            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)

            logger.info(
                "✅ Ride recorded on blockchain: %s (block %s)",
                ride_id, receipt.blockNumber
            )

            return {
                "success":      True,
                "tx_hash":      tx_hash.hex(),
                "block_number": receipt.blockNumber,
                "verified":     True,
            }

        except Exception as e:
            logger.error("❌ record_ride failed: %s", e)
            return {"success": False, "reason": str(e)}

    # ══════════════════════════════════════════════════════════
    # WRITE — RATINGS
    # ══════════════════════════════════════════════════════════

    def submit_rating(
        self,
        ride_id:      str,
        from_user_id: str,
        to_user_id:   str,
        stars:        int,
        comment:      str,
    ) -> dict:
        """
        Submit an immutable rating on the blockchain.
        Rating cannot be changed or deleted after submission.

        Validates:
          - Ride must exist on blockchain
          - Rater must have been part of the ride
          - No duplicate ratings allowed
        """
        if not self.is_connected:
            return {"success": False, "reason": "Blockchain not connected"}

        try:
            # Check for duplicate
            already_rated = self.ride_contract.functions.ratingExists(
                ride_id, from_user_id
            ).call()

            if already_rated:
                return {
                    "success": False,
                    "reason":  "Rating already submitted for this ride",
                }

            tx_hash = self.ride_contract.functions.submitRating(
                ride_id,
                from_user_id,
                to_user_id,
                stars,
                comment,
            ).transact(self._tx_opts())

            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)

            logger.info(
                "✅ Rating recorded: %s → %s (%d stars, block %s)",
                from_user_id, to_user_id, stars, receipt.blockNumber
            )

            return {
                "success":      True,
                "tx_hash":      tx_hash.hex(),
                "block_number": receipt.blockNumber,
                "immutable":    True,
            }

        except Exception as e:
            logger.error("❌ submit_rating failed: %s", e)
            return {"success": False, "reason": str(e)}

    # ══════════════════════════════════════════════════════════
    # WRITE — TRUST SCORES
    # ══════════════════════════════════════════════════════════

    def record_trust_update(
        self,
        user_id:     str,
        trust_score: float,
        trust_tier:  str,
        reason:      str = "rating_submitted",
    ) -> dict:
        """
        Record a trust score update on the TrustLedger blockchain.
        Creates an immutable audit trail of how trust evolved.
        """
        if not self.is_connected:
            return {"success": False, "reason": "Blockchain not connected"}

        try:
            # Convert float to integer (× 1000)
            score_int = int(trust_score * 1000)

            tx_hash = self.trust_contract.functions.recordTrustUpdate(
                user_id,
                score_int,
                trust_tier,
                reason,
            ).transact(self._tx_opts())

            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)

            logger.info(
                "✅ Trust updated on blockchain: %s = %.3f (%s, block %s)",
                user_id, trust_score, trust_tier, receipt.blockNumber
            )

            return {
                "success":      True,
                "tx_hash":      tx_hash.hex(),
                "block_number": receipt.blockNumber,
                "trust_score":  trust_score,
                "trust_tier":   trust_tier,
            }

        except Exception as e:
            logger.error("❌ record_trust_update failed: %s", e)
            return {"success": False, "reason": str(e)}

    # ══════════════════════════════════════════════════════════
    # READ — VERIFIED DATA
    # ══════════════════════════════════════════════════════════

    def get_verified_trust_inputs(self, user_id: str) -> dict:
        """
        Read verified trust model inputs directly from blockchain.
        These values cannot be manipulated — used for trust computation.

        Returns:
            avg_rating:      float (1.0–5.0)
            completed_trips: int
            rating_count:    int
        """
        if not self.is_connected:
            return {"verified": False}

        try:
            # Get average rating from blockchain
            avg_x100, rating_count = (
                self.ride_contract.functions
                    .getUserAverageRating(user_id).call()
            )

            # Get trip count from blockchain
            trip_count = (
                self.ride_contract.functions
                    .getUserTripCount(user_id).call()
            )

            avg_rating = avg_x100 / 100.0

            return {
                "verified":       True,
                "avg_rating":     avg_rating,
                "completed_trips": trip_count,
                "rating_count":   rating_count,
            }

        except Exception as e:
            logger.error("❌ get_verified_trust_inputs failed: %s", e)
            return {"verified": False, "reason": str(e)}

    def get_latest_trust_score(self, user_id: str) -> dict:
        """Get the latest blockchain-verified trust score."""
        if not self.is_connected:
            return {"verified": False}

        try:
            score_x1000, tier = (
                self.trust_contract.functions
                    .getLatestTrustScore(user_id).call()
            )
            return {
                "verified":    True,
                "trust_score": score_x1000 / 1000.0,
                "trust_tier":  tier,
            }
        except Exception as e:
            logger.error("❌ get_latest_trust_score failed: %s", e)
            return {"verified": False, "reason": str(e)}

    def get_trust_history(self, user_id: str) -> list:
        """Get full trust score history for a user from blockchain."""
        if not self.is_connected:
            return []

        try:
            scores, tiers, timestamps, reasons = (
                self.trust_contract.functions
                    .getTrustHistory(user_id).call()
            )
            return [
                {
                    "trust_score": s / 1000.0,
                    "trust_tier":  t,
                    "timestamp":   ts,
                    "reason":      r,
                }
                for s, t, ts, r in zip(scores, tiers, timestamps, reasons)
            ]
        except Exception as e:
            logger.error("❌ get_trust_history failed: %s", e)
            return []

    def is_ride_on_blockchain(self, ride_id: str) -> bool:
        """Check if a ride is verified on blockchain."""
        if not self.is_connected:
            return False
        try:
            return self.ride_contract.functions.rideExists(ride_id).call()
        except Exception:
            return False


# ── Singleton instance ─────────────────────────────────────────
# Imported by main.py — one connection shared across all requests
blockchain = BlockchainService()
