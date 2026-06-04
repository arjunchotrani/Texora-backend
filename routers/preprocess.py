"""Preprocessing router — compatibility queries and image preprocessing."""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from services.compatibility import compatibility_engine
from services.background_removal import background_removal_service
from services.quality_check import quality_check_service
from services.gemini_vision import gemini_vision_service
from utils.logger import logger

router = APIRouter(prefix="/preprocess", tags=["preprocess"])

HARDCODED_BACKGROUNDS = [
    {"id": "bg_001", "key": "baroque_palace", "name": "Baroque Palace", "hindi_name": "Mahal Interior", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["kurti", "anarkali", "lehenga", "salwar", "bridal", "sherwani"]},
    {"id": "bg_002", "key": "palace_interior", "name": "Palace Interior", "hindi_name": "Rajasthani Mahal", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "anarkali", "lehenga", "salwar", "saree", "bridal"]},
    {"id": "bg_003", "key": "luxury_interior", "name": "Luxury Interior", "hindi_name": "Luxury Room", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "salwar", "anarkali", "saree"]},
    {"id": "bg_004", "key": "garden_soft", "name": "Garden", "hindi_name": "Bageeche Mein", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "salwar", "anarkali", "saree"]},
    {"id": "bg_005", "key": "festive_red", "name": "Festive Red", "hindi_name": "Utsav", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["lehenga", "bridal", "anarkali", "saree"]},
    {"id": "bg_006", "key": "marble_floor", "name": "Marble Floor", "hindi_name": "Sangmarmar", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["saree", "lehenga", "bridal", "sherwani"]},
    {"id": "bg_007", "key": "outdoor_natural", "name": "Outdoor Natural", "hindi_name": "Bahar", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "salwar", "anarkali", "saree"]},
    {"id": "bg_008", "key": "minimal_grey", "name": "Minimal Grey", "hindi_name": "Saada", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "salwar", "anarkali", "saree", "lehenga", "bridal"]},
    {"id": "bg_009", "key": "haveli_courtyard", "name": "Haveli Courtyard", "hindi_name": "Haveli", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["kurti", "salwar", "anarkali", "saree", "kurta_pajama"]},
    {"id": "bg_010", "key": "royal_durbar", "name": "Royal Durbar", "hindi_name": "Darbar Hall", "thumbnail_url": "", "tier": "editorial", "compatible_categories": ["bridal", "sherwani", "lehenga", "saree"]},
]

HARDCODED_POSES = [
    {"id": "pose_001", "key": "standing_front", "name": "Standing Front", "hindi_name": "Seedhi Khadi", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "saree", "anarkali", "lehenga", "salwar", "bridal", "sherwani", "kurta_pajama"]},
    {"id": "pose_002", "key": "hands_joined", "name": "Hands Joined", "hindi_name": "Haath Jode", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["kurti", "saree", "anarkali", "lehenga", "salwar", "bridal", "sherwani", "kurta_pajama"]},
    {"id": "pose_003", "key": "arms_open", "name": "Arms Open", "hindi_name": "Baahein Phaili", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["kurti", "anarkali", "salwar", "kurta_pajama"]},
    {"id": "pose_004", "key": "hands_on_hip", "name": "Hands on Hip", "hindi_name": "Haath Kamar Pe", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["kurti", "salwar", "anarkali"]},
    {"id": "pose_005", "key": "walking", "name": "Walking", "hindi_name": "Chalte Hue", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["anarkali", "kurti", "salwar"]},
    {"id": "pose_006", "key": "dupatta_spread", "name": "Dupatta Spread", "hindi_name": "Dupatta Faila", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["saree", "anarkali", "salwar", "lehenga"]},
    {"id": "pose_007", "key": "dupatta_flying", "name": "Dupatta Flying", "hindi_name": "Dupatta Udta", "thumbnail_url": "", "tier": "editorial", "compatible_categories": ["anarkali", "salwar", "saree"]},
    {"id": "pose_008", "key": "sitting_chair", "name": "Sitting", "hindi_name": "Baithe Hue", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["kurti", "salwar"]},
    {"id": "pose_009", "key": "hands_folded_male", "name": "Hands Folded", "hindi_name": "Haath Jode (Male)", "thumbnail_url": "", "tier": "commerce", "compatible_categories": ["sherwani", "kurta_pajama", "pathani"]},
    {"id": "pose_010", "key": "sherwani_pose", "name": "Groom Pose", "hindi_name": "Dulha Pose", "thumbnail_url": "", "tier": "professional", "compatible_categories": ["sherwani"]},
]

HARDCODED_MODELS = [
    {"id": "model_001", "name": "Indian Young Female 1", "type": "indian_young", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "commerce"},
    {"id": "model_002", "name": "Indian Young Female 2", "type": "indian_young", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "commerce"},
    {"id": "model_003", "name": "Indian Young Female 3", "type": "indian_young", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "professional"},
    {"id": "model_004", "name": "Indian Mature Female", "type": "indian_mature", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "professional"},
    {"id": "model_005", "name": "Indian Bridal Female", "type": "indian_bridal", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "professional"},
    {"id": "model_006", "name": "Indian Premium Female", "type": "indian_premium", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "editorial"},
    {"id": "model_007", "name": "Indian Young Male", "type": "indian_young_male", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "commerce"},
    {"id": "model_008", "name": "Indian Groom", "type": "indian_groom", "thumbnail_url": "", "full_image_url": "", "skin_tone": "wheatish", "tier": "professional"},
]

_TIER_ORDER = {"commerce": 0, "professional": 1, "editorial": 2}


@router.get("/compatibility")
async def get_compatibility(category: str, fabric: str):
    """Return allowed poses and backgrounds for a category+fabric combo.

    Query params:
        category: Garment category (e.g. saree, kurti).
        fabric: Fabric type (e.g. silk, cotton).
    """
    try:
        allowed_poses = compatibility_engine.get_allowed_poses(category, fabric)
        allowed_backgrounds = compatibility_engine.get_allowed_backgrounds(category, fabric)
        return {
            "category": category,
            "fabric": fabric,
            "allowed_poses": allowed_poses,
            "allowed_backgrounds": allowed_backgrounds,
        }
    except Exception as e:
        logger.error(f"Compatibility query failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch compatibility rules")


@router.post("")
async def preprocess_image(image: UploadFile = File(...)):
    """Run background removal and quality check on uploaded image.

    Returns preview quality score and signals background was removed.
    """
    try:
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image")

        image_bytes = await image.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")

        logger.info(f"Preprocessing image: {image.filename}, size={len(image_bytes)}")

        quality_score = quality_check_service.score(image_bytes)
        logger.info(f"Input quality score: {quality_score}")

        cleaned_bytes = background_removal_service.remove_background(image_bytes)
        logger.info("Background removed for preview")

        return JSONResponse({
            "quality_score": quality_score,
            "background_removed": True,
            "needs_refinery": quality_score < int(70),
            "file_size_original": len(image_bytes),
            "file_size_cleaned": len(cleaned_bytes),
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Preprocess endpoint failed: {e}")
        raise HTTPException(status_code=500, detail="Preprocessing failed")


@router.get("/assets/backgrounds")
async def get_backgrounds(category: str, fabric: str, tier: str = "commerce"):
    try:
        user_tier_level = _TIER_ORDER.get(tier, 0)

        # rules.json has legacy keys — use compatible_categories for category filtering
        filtered = [
            bg for bg in HARDCODED_BACKGROUNDS
            if category in bg["compatible_categories"]
            and _TIER_ORDER.get(bg["tier"], 0) <= user_tier_level
        ]

        logger.info(f"Backgrounds returned: {len(filtered)} for {category}/{fabric}/{tier}")
        return {"backgrounds": filtered, "total": len(filtered)}
    except Exception as e:
        logger.error(f"Get backgrounds failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch backgrounds")


@router.get("/assets/poses")
async def get_poses(category: str, fabric: str, tier: str = "commerce"):
    try:
        user_tier_level = _TIER_ORDER.get(tier, 0)

        # rules.json has legacy keys — use compatible_categories for category filtering
        filtered = [
            pose for pose in HARDCODED_POSES
            if category in pose["compatible_categories"]
            and _TIER_ORDER.get(pose["tier"], 0) <= user_tier_level
        ]

        logger.info(f"Poses returned: {len(filtered)} for {category}/{fabric}/{tier}")
        return {"poses": filtered, "total": len(filtered)}
    except Exception as e:
        logger.error(f"Get poses failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch poses")


@router.get("/assets/models")
async def get_models(tier: str = "commerce", model_type: str = ""):
    try:
        user_tier_level = _TIER_ORDER.get(tier, 0)

        filtered = [
            model for model in HARDCODED_MODELS
            if _TIER_ORDER.get(model["tier"], 0) <= user_tier_level
        ]

        if model_type:
            filtered = [m for m in filtered if m["type"] == model_type]

        logger.info(f"Models returned: {len(filtered)} for tier={tier}")
        return {"models": filtered, "total": len(filtered)}
    except Exception as e:
        logger.error(f"Get models failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch models")


@router.post("/analyze")
async def analyze_garment(image: UploadFile = File(...)):
    """Gemini Vision auto-detection — returns detected garment details for seller confirmation.

    Frontend shows this to the seller before generation starts.
    Falls back to mock data when GEMINI_API_KEY is not set.
    """
    try:
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image")

        image_bytes = await image.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")

        logger.info(f"Gemini analysis request: {image.filename}, size={len(image_bytes)}")

        analysis = gemini_vision_service.analyze_garment(image_bytes)

        return JSONResponse({
            "garment_type": analysis.garment_type,
            "primary_color": analysis.primary_color,
            "secondary_colors": analysis.secondary_colors,
            "fabric_estimate": analysis.fabric_estimate,
            "has_embroidery": analysis.has_embroidery,
            "embroidery_type": analysis.embroidery_type,
            "embroidery_coverage": analysis.embroidery_coverage,
            "has_print": analysis.has_print,
            "print_type": analysis.print_type,
            "neckline": analysis.neckline,
            "sleeve_type": analysis.sleeve_type,
            "occasion": analysis.occasion,
            "confidence": analysis.confidence,
            "source": analysis.source,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Garment analysis failed: {e}")
        raise HTTPException(status_code=500, detail="Garment analysis failed")


@router.get("/assets/all")
async def get_all_assets(category: str, fabric: str, tier: str = "commerce"):
    backgrounds = await get_backgrounds(category, fabric, tier)
    poses = await get_poses(category, fabric, tier)
    models = await get_models(tier)

    return {
        "backgrounds": backgrounds["backgrounds"],
        "poses": poses["poses"],
        "models": models["models"],
        "category": category,
        "fabric": fabric,
        "tier": tier,
    }
