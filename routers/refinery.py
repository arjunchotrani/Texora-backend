"""Refinery router — tiered image enhancement."""

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from services.storage import storage_service
from services.refinery_service import refinery_service
from utils.logger import logger

router = APIRouter(prefix="/refinery", tags=["refinery"])


class RefineryRequest(BaseModel):
    """Request body for image refinery."""
    image_key: str
    tier: str  # basic | pro | editorial
    user_id: str
    logo_key: Optional[str] = None


@router.post("")
async def run_refinery(request: RefineryRequest):
    """Apply image refinery at the requested tier.

    Tiers:
        basic — Rs.2, Pillow only
        pro — Rs.5, Real-ESRGAN (Pillow fallback)
        editorial — Rs.9, SiliconFlow FLUX
    """
    try:
        valid_tiers = {"basic", "pro", "editorial"}
        if request.tier not in valid_tiers:
            raise HTTPException(status_code=400, detail=f"Invalid tier. Must be one of: {valid_tiers}")

        logger.info(f"Refinery request: key={request.image_key}, tier={request.tier}, user={request.user_id}")

        image_url = storage_service.get_signed_url(request.image_key)
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(image_url)
            resp.raise_for_status()
            image_bytes = resp.content

        logo_bytes = None
        if request.logo_key:
            try:
                logo_url = storage_service.get_signed_url(request.logo_key)
                async with httpx.AsyncClient(timeout=15) as client:
                    logo_resp = await client.get(logo_url)
                    logo_resp.raise_for_status()
                    logo_bytes = logo_resp.content
            except Exception as e:
                logger.warning(f"Could not fetch logo for refinery: {e}")

        if request.tier == "basic":
            refined_bytes = refinery_service.basic_refinery(image_bytes, logo_bytes)
        elif request.tier == "pro":
            refined_bytes = refinery_service.pro_refinery(image_bytes, logo_bytes)
        elif request.tier == "editorial":
            refined_bytes = await refinery_service.editorial_refinery(image_bytes, logo_bytes)
        else:
            raise HTTPException(status_code=400, detail="Invalid tier")

        refined_key = storage_service.upload_image(refined_bytes, folder="refined")
        refined_url = storage_service.get_signed_url(refined_key)
        logger.info(f"Refinery complete: {refined_key}")

        return {"refined_url": refined_url, "storage_key": refined_key}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Refinery failed: {e}")
        raise HTTPException(status_code=500, detail="Refinery processing failed")
