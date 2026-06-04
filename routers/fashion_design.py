"""Fashion Design router — fabric swatch → styled garment poster variants."""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from services.fashion_design import fashion_design_service
from services.storage import storage_service
from utils.logger import logger

router = APIRouter(prefix="/fashion-design", tags=["fashion-design"])


@router.post("/generate")
async def generate_from_fabric(
    fabric_image: UploadFile = File(...),
    garment_type: str = Form(default="kurti"),
    color_theme: str = Form(default=""),
    occasion: str = Form(default="casual"),
    style_notes: str = Form(default=""),
    num_variants: int = Form(default=3),
    user_id: str = Form(...),
):
    """Generate garment design variants from a fabric swatch image.

    Calls Gemini Image API to render how the fabric looks as a finished
    garment. Returns 1–3 variants uploaded to R2.

    Falls back to placeholder images when GEMINI_API_KEY is not set.
    """
    try:
        if not fabric_image.content_type or not fabric_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="fabric_image must be an image file")

        fabric_bytes = await fabric_image.read()
        if not fabric_bytes:
            raise HTTPException(status_code=400, detail="Empty fabric image")

        num_variants = max(1, min(num_variants, 3))

        logger.info(
            f"Fashion design request: garment={garment_type}, occasion={occasion}, "
            f"variants={num_variants}, user={user_id}"
        )

        results = fashion_design_service.generate_from_fabric(
            fabric_bytes=fabric_bytes,
            garment_type=garment_type,
            color_theme=color_theme,
            occasion=occasion,
            style_notes=style_notes,
            num_variants=num_variants,
        )

        variants = []
        for result in results:
            key = storage_service.upload_image(result.image_bytes, folder="fashion-design")
            url = storage_service.get_signed_url(key)
            variants.append({
                "variant_index": result.variant_index,
                "url": url,
                "storage_key": key,
                "source": result.source,
            })
            logger.info(f"Fashion design variant {result.variant_index} uploaded: {key}")

        return JSONResponse({
            "garment_type": garment_type,
            "color_theme": color_theme,
            "occasion": occasion,
            "variants": variants,
            "total": len(variants),
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Fashion design generation failed: {e}")
        raise HTTPException(status_code=500, detail="Fashion design generation failed")
