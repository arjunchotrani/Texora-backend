"""Generation router — full pipeline from garment image to branded output."""

import os
import uuid
import random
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
from services.upscaling import upscaling_service
from services.gemini_vision import gemini_vision_service
from services.supabase_service import supabase_service, GenerationRecord, CREDITS_PER_TIER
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
    1.  Validate compatibility
    2.  Check seller credits
    3.  Read garment bytes
    4.  Quality check input
    5.  Gemini Vision — auto-detect garment details
    6.  Background removal (ISNet perfect-input pipeline)
    7.  Upload cleaned garment to R2
    8.  Build prompt (enhanced with Gemini analysis)
    9.  Call TryOnService with seed
    10. ESRGAN 4x upscale output
    11. Full QA (sharpness + resolution + delta-E + SSIM vs input)
    12. Retry once if quality < threshold
    13. Deduct credits + save generation record
    14. Apply branding
    15. Upload final to R2
    16. Return results
    """
    try:
        # Step 1: Validate combination
        logger.info(
            f"Generation request: category={category}, fabric={fabric}, "
            f"pose={pose}, background={background}, tier={tier}, user={user_id}"
        )
        if not compatibility_engine.is_valid_combination(category.value, fabric.value, pose, background):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid combination: pose '{pose}' and background '{background}' "
                    f"not allowed for {category.value}/{fabric.value}"
                ),
            )

        # Step 2: Check seller credits
        if not is_trial and not supabase_service.has_sufficient_credits(user_id, tier.value):
            cost = CREDITS_PER_TIER.get(tier.value, 1)
            raise HTTPException(
                status_code=402,
                detail=f"Insufficient credits. This generation requires {cost} credit(s).",
            )

        # Step 3: Read garment image
        if not garment_image.content_type or not garment_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Garment file must be an image")
        garment_bytes = await garment_image.read()
        if not garment_bytes:
            raise HTTPException(status_code=400, detail="Empty garment image")
        logger.info(f"Garment image read: {len(garment_bytes)} bytes")

        # Step 4: Quality check input
        input_quality = quality_check_service.score(garment_bytes)
        logger.info(f"Input quality score: {input_quality}")

        # Step 5: Gemini Vision auto-detect (non-blocking — never fails the pipeline)
        analysis = gemini_vision_service.analyze_garment(garment_bytes)
        logger.info(
            f"Gemini analysis: type={analysis.garment_type}, "
            f"embroidery={analysis.embroidery_type}/{analysis.embroidery_coverage}, "
            f"source={analysis.source}, confidence={analysis.confidence:.2f}"
        )

        # Step 6: Perfect input pipeline for FASHN AI
        logger.info("Running perfect input pipeline")
        cleaned_bytes = background_removal_service.create_perfect_input_for_fashn(
            image_bytes=garment_bytes,
            input_type=shot_style,
            tier=tier.value,
        )

        # Step 7: Upload cleaned garment to R2
        garment_key = storage_service.upload_image(cleaned_bytes, folder="garments")
        garment_url = storage_service.get_signed_url(garment_key)
        logger.info(f"Cleaned garment uploaded: {garment_key}")

        # Step 8: Build prompt — append Gemini fashn_prompt_addition if available
        prompt_data = prompt_builder.build(
            category.value, fabric.value, pose, background, tier=tier.value
        )
        if analysis.fashn_prompt_addition and analysis.source == "gemini":
            prompt_data["prompt"] = f"{prompt_data['prompt']}, {analysis.fashn_prompt_addition}"
        logger.debug(f"Prompt built: {prompt_data['prompt'][:80]}...")

        # Step 9: Call TryOnService with a fixed seed for consistency
        generation_seed = random.randint(1, 2_147_483_647)
        logger.info(f"Calling TryOnService with model_id={model_id}, seed={generation_seed}")
        garment_photo_type = "flat-lay" if shot_style in ("mannequin", "flat_lay") else "on-model"

        output_bytes = await tryon_service.generate(
            garment_url=garment_url,
            model_url=model_id,
            category=category.value,
            garment_photo_type=garment_photo_type,
            restore_clothes=True,
            quality="quality",
            model_version="v1.6",
            seed=generation_seed,
        )

        # Step 10: ESRGAN 4x upscale
        logger.info("Upscaling FASHN output with ESRGAN")
        output_bytes = upscaling_service.upscale(output_bytes, scale=4)

        # Step 11: Full QA with input as color/structure reference
        qa = quality_check_service.full_qa(
            output_bytes=output_bytes,
            reference_bytes=garment_bytes,
            threshold=QUALITY_THRESHOLD,
        )
        output_quality = qa.final_score
        logger.info(
            f"Full QA: score={output_quality}, delta_e={qa.color_delta_e:.2f}, ssim={qa.ssim_score:.3f}"
        )

        # Step 12: Retry once if below threshold
        if not qa.pass_threshold:
            logger.warning(
                f"Output quality {output_quality} below {QUALITY_THRESHOLD}, retrying"
            )
            try:
                retry_seed = random.randint(1, 2_147_483_647)
                retry_bytes = await tryon_service.generate(
                    garment_url=garment_url,
                    model_url=model_id,
                    category=category.value,
                    garment_photo_type=garment_photo_type,
                    restore_clothes=True,
                    quality="quality",
                    model_version="v1.6",
                    seed=retry_seed,
                )
                retry_bytes = upscaling_service.upscale(retry_bytes, scale=4)
                retry_qa = quality_check_service.full_qa(
                    output_bytes=retry_bytes,
                    reference_bytes=garment_bytes,
                    threshold=QUALITY_THRESHOLD,
                )
                if retry_qa.final_score >= output_quality:
                    output_bytes = retry_bytes
                    output_quality = retry_qa.final_score
                    generation_seed = retry_seed
                    logger.info(f"Retry improved quality to {output_quality}")
                else:
                    logger.info("Retry did not improve — keeping first result")
            except Exception as retry_err:
                logger.warning(f"Retry failed: {retry_err}, using first result")

        # Step 13: Deduct credits + save generation record
        if not is_trial:
            deducted = supabase_service.deduct_credits(user_id, tier.value)
            if not deducted:
                logger.warning(f"Credit deduction failed for {user_id} — generation still returned")

        generation_id = str(uuid.uuid4())

        # Step 14: Fetch seller logo and apply branding
        logo_bytes = None
        if logo_key and not is_trial:
            try:
                import httpx
                logo_url = storage_service.get_signed_url(logo_key)
                async with httpx.AsyncClient(timeout=15) as client:
                    resp = await client.get(logo_url)
                    resp.raise_for_status()
                    logo_bytes = resp.content
                logger.info("Seller logo fetched for branding")
            except Exception as logo_err:
                logger.warning(f"Could not fetch seller logo: {logo_err}")

        branded_bytes = poster_service.apply_branding(
            output_bytes,
            logo_bytes=logo_bytes,
            collection_name=collection_name,
            use_texora_watermark=is_trial or (logo_bytes is None),
        )

        # Step 15: Upload final to R2
        final_key = storage_service.upload_image(branded_bytes, folder="generated")
        final_url = storage_service.get_signed_url(final_key)
        logger.info(f"Final image uploaded: {final_key}")

        # Save generation record (non-blocking)
        supabase_service.save_generation(GenerationRecord(
            user_id=user_id,
            generation_id=generation_id,
            garment_key=garment_key,
            output_key=final_key,
            quality_score=output_quality,
            tier=tier.value,
            credits_deducted=0 if is_trial else CREDITS_PER_TIER.get(tier.value, 1),
            seed=generation_seed,
        ))

        # Step 16: Return results
        return JSONResponse({
            "output_url": final_url,
            "quality_score": output_quality,
            "input_quality": input_quality,
            "needs_refinery": output_quality < QUALITY_THRESHOLD,
            "storage_key": final_key,
            "generation_id": generation_id,
            "seed": generation_seed,
            "garment_analysis": {
                "garment_type": analysis.garment_type,
                "has_embroidery": analysis.has_embroidery,
                "embroidery_type": analysis.embroidery_type,
                "occasion": analysis.occasion,
                "confidence": analysis.confidence,
                "source": analysis.source,
            },
        })

    except HTTPException:
        raise
    except (GenerationFailed, GenerationTimeout) as e:
        logger.error(f"FASHN generation error: {e}")
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.error(f"Generation pipeline failed: {e}")
        raise HTTPException(status_code=500, detail="Generation pipeline failed")
