"""Supabase service — seller wallet, preferences, and generation history."""

import os
from dataclasses import dataclass
from utils.logger import logger

_SUPABASE_URL = os.getenv("SUPABASE_URL", "")
_SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

CREDITS_PER_TIER = {
    "commerce": 1,
    "professional": 2,
    "editorial": 3,
}


@dataclass
class SellerPreferences:
    user_id: str
    default_tier: str = "commerce"
    default_background: str = "minimal_grey"
    default_pose: str = "standing_front"
    brand_name: str = ""
    logo_key: str = ""
    watermark_enabled: bool = True
    credits: int = 0


@dataclass
class GenerationRecord:
    user_id: str
    generation_id: str
    garment_key: str
    output_key: str
    quality_score: int
    tier: str
    credits_deducted: int
    seed: int = 0


class SupabaseService:
    """Wraps Supabase client. All methods are no-ops when SUPABASE_URL/KEY not set."""

    def __init__(self) -> None:
        self._available = bool(_SUPABASE_URL and _SUPABASE_KEY)
        self._client = None
        if self._available:
            self._client = self._init_client()
        else:
            logger.warning(
                "SUPABASE_URL or SUPABASE_SERVICE_KEY not set — "
                "DB operations are no-ops (dev mode: unlimited credits)"
            )

    def _init_client(self):
        try:
            from supabase import create_client
            return create_client(_SUPABASE_URL, _SUPABASE_KEY)
        except ImportError:
            logger.warning("supabase package not installed — run: pip install supabase")
            self._available = False
            return None

    # ── Seller Preferences ──────────────────────────────────────────────────

    def get_seller_preferences(self, user_id: str) -> SellerPreferences:
        if not self._available:
            return SellerPreferences(user_id=user_id, credits=999)
        try:
            resp = (
                self._client.table("seller_preferences")
                .select("*")
                .eq("user_id", user_id)
                .maybe_single()
                .execute()
            )
            row = resp.data or {}
            return SellerPreferences(
                user_id=user_id,
                default_tier=row.get("default_tier", "commerce"),
                default_background=row.get("default_background", "minimal_grey"),
                default_pose=row.get("default_pose", "standing_front"),
                brand_name=row.get("brand_name", ""),
                logo_key=row.get("logo_key", ""),
                watermark_enabled=row.get("watermark_enabled", True),
                credits=row.get("credits", 0),
            )
        except Exception as e:
            logger.error(f"get_seller_preferences failed for {user_id}: {e}")
            return SellerPreferences(user_id=user_id)

    # ── Credits / Wallet ────────────────────────────────────────────────────

    def get_credits(self, user_id: str) -> int:
        """Return current credit balance. Returns 999 in dev mode (no Supabase)."""
        if not self._available:
            return 999
        return self.get_seller_preferences(user_id).credits

    def has_sufficient_credits(self, user_id: str, tier: str) -> bool:
        cost = CREDITS_PER_TIER.get(tier, 1)
        return self.get_credits(user_id) >= cost

    def deduct_credits(self, user_id: str, tier: str) -> bool:
        """Atomically deduct credits via Supabase RPC. Returns False if balance is too low."""
        if not self._available:
            return True
        cost = CREDITS_PER_TIER.get(tier, 1)
        try:
            resp = self._client.rpc(
                "deduct_seller_credits",
                {"p_user_id": user_id, "p_amount": cost},
            ).execute()
            return resp.data is True
        except Exception as e:
            logger.error(f"deduct_credits failed for {user_id}: {e}")
            return False

    def add_credits(self, user_id: str, amount: int) -> None:
        """Add credits (called after Razorpay payment confirmation)."""
        if not self._available:
            return
        try:
            self._client.rpc(
                "add_seller_credits",
                {"p_user_id": user_id, "p_amount": amount},
            ).execute()
        except Exception as e:
            logger.error(f"add_credits failed for {user_id}: {e}")

    # ── Generation History ───────────────────────────────────────────────────

    def save_generation(self, record: GenerationRecord) -> None:
        if not self._available:
            return
        try:
            self._client.table("generations").insert({
                "user_id": record.user_id,
                "generation_id": record.generation_id,
                "garment_key": record.garment_key,
                "output_key": record.output_key,
                "quality_score": record.quality_score,
                "tier": record.tier,
                "credits_deducted": record.credits_deducted,
                "seed": record.seed,
            }).execute()
        except Exception as e:
            logger.error(f"save_generation failed: {e}")


supabase_service = SupabaseService()
