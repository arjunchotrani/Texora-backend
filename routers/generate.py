"""Generation router — full pipeline from garment image to branded output."""

import os
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from models.garment import GarmentCategory, FabricType, GenerationTier
from services.compatibility import compatibility_engine
from services.background_removal import background_removal_service
from services.quality_check import quality_check_service
from services.storage import storage_service
from services.fashn import tryon_service, GenerationFailed, GenerationTimeout
from services.prompt_builder import prompt_builder
from services.poster import poster_service
from utils.logger import logger

router = APIRouter(prefix="/generate", tags=["generate"])

QUALITY_THRESHOLD = int(os.getenv("QUALITY_THRESHOLD", "70"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))


@router.post("")
async def generate_image(
    garment_image: UploadFile = File(...),
    category: GarmentCategory = Form(...),
    fabric: FabricType = Form(...),
    tier: GenerationTier = Form(...),
    model_id: str = Form(...),
    pose: str = Form(...),
    background: str = Form(...),
    shot_style: str = Form(default="full_body"),
    collection_name: str = Form(default=""),
    user_id: str = Form(...),
    logo_key: str = Form(default=""),
    is_trial: bool = Form(default=False),
):
    """Run the full generation pipeline.

    Steps:
    1. Validate compatibility
    2. Read garment bytes
    3. Quality check input
    4. Background removal
    5. Upload cleaned garment to R2
    6. Build prompt
    7. Call TryOnService
    8. Quality check output
    9. Retry once if quality < threshold
    10. Apply branding
    11. Upload final to R2
    12. Return results
    """
    try:
        # Step 1: Validate combination
        logger.info(f"Generation request: category={category}, fabric={fabric}, pose={pose}, background={background}, tier={tier}, user={user_id}")
        if not compatibility_engine.is_valid_combination(category.value, fabric.value, pose, background):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid combination: pose '{pose}' and background '{background}' not allowed for {category.value}/{fabric.value}",
            )

        # Step 2: Read garment image
        if not garment_image.content_type or not garment_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Garment file must be an image")
        garment_bytes = await garment_image.read()
        if not garment_bytes:
            raise HTTPException(status_code=400, detail="Empty garment image")
        logger.info(f"Garment image read: {len(garment_bytes)} bytes")

        # Step 3: Quality check input
        input_quality = quality_check_service.score(garment_bytes)
        logger.info(f"Input quality score: {input_quality}")

        # Step 4: Perfect input pipeline for FASHN AI
        logger.info("Running perfect input pipeline")
        cleaned_bytes = background_removal_service.create_perfect_input_for_fashn(
            image_bytes=garment_bytes,
            input_type=shot_style,  # "mannequin" / "flat_lay" / "model"
            tier=tier.value         # "commerce" / "professional" / "editorial"
        )

        # Step 5: Upload cleaned garment to R2
        garment_key = storage_service.upload_image(cleaned_bytes, folder="garments")
        garment_url = storage_service.get_signed_url(garment_key)
        logger.info(f"Cleaned garment uploaded: {garment_key}")

        # Step 6: Build prompt (metadata — passed to FASHN via category)
        prompt_data = prompt_builder.build(category.value, fabric.value, pose, background, tier=tier.value)
        logger.debug(f"Prompt built: {prompt_data['prompt'][:80]}...")

        # Step 7: Call TryOnService (model_id acts as model URL reference)
        logger.info(f"Calling TryOnService with model_id={model_id}")
        model_url = model_id  # model_id is expected to be a URL or R2-signed URL

        # Determine garment_photo_type
        garment_photo_type = "on-model"
        if shot_style in ["mannequin", "flat_lay"]:
            garment_photo_type = "flat-lay"

        output_bytes = await tryon_service.generate(
            garment_url=garment_url,
            model_url=model_url,
            category=category.value,
            garment_photo_type=garment_photo_type,
            restore_clothes=True,
            quality="quality",
            model_version="v1.6"
        )

        # Step 8: Quality check output
        output_quality = quality_check_service.score(output_bytes)
        logger.info(f"Output quality score: {output_quality}")

        # Step 9: Retry once if below threshold
        if output_quality < QUALITY_THRESHOLD:
            logger.warning(f"Output quality {output_quality} below threshold {QUALITY_THRESHOLD}, retrying silently")
            try:
                output_bytes = await tryon_service.generate(
                    garment_url=garment_url,
                    model_url=model_url,
                    category=category.value,
                    garment_photo_type=garment_photo_type,
                    restore_clothes=True,
                    quality="quality",
                    model_version="v1.6"
                )
                output_quality = quality_check_service.score(output_bytes)
                logger.info(f"Retry output quality score: {output_quality}")
            except Exception as retry_err:
                logger.warning(f"Retry failed: {retry_err}, using first result")

        # Step 10: Fetch seller logo if provided
        logo_bytes = None
        if logo_key and not is_trial:
            try:
                logo_url = storage_service.get_signed_url(logo_key)
                import httpx
                async with httpx.AsyncClient(timeout=15) as client:
                    resp = await client.get(logo_url)
                    resp.raise_for_status()
                    logo_bytes = resp.content
                logger.info("Seller logo fetched for branding")
            except Exception as logo_err:
                logger.warning(f"Could not fetch seller logo: {logo_err}")

        # Apply branding
        branded_bytes = poster_service.apply_branding(
            output_bytes,
            logo_bytes=logo_bytes,
            collection_name=collection_name,
            use_texora_watermark=is_trial or (logo_bytes is None),
        )

        # Step 11: Upload final to R2
        final_key = storage_service.upload_image(branded_bytes, folder="generated")
        final_url = storage_service.get_signed_url(final_key)
        logger.info(f"Final image uploaded: {final_key}")

        # Step 12: Return results
        return JSONResponse({
            "output_url": final_url,
            "quality_score": output_quality,
            "input_quality": input_quality,
            "needs_refinery": output_quality < QUALITY_THRESHOLD,
            "storage_key": final_key,
        })

    except HTTPException:
        raise
    except (GenerationFailed, GenerationTimeout) as e:
        logger.error(f"FASHN generation error: {e}")
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.error(f"Generation pipeline failed: {e}")
        raise HTTPException(status_code=500, detail="Generation pipeline failed")
