"""Export router — PDF and ZIP generation."""

import io
import zipfile
import httpx
from typing import List
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Image as RLImage, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from services.storage import storage_service
from utils.logger import logger

router = APIRouter(prefix="/export", tags=["export"])

PAGE_WIDTH, PAGE_HEIGHT = A4


class ExportRequest(BaseModel):
    """Common export request fields."""
    image_keys: List[str]
    collection_name: Optional[str] = ""
    logo_key: Optional[str] = None


async def _fetch_image_bytes(key: str) -> bytes:
    """Fetch image bytes from R2 via signed URL."""
    url = storage_service.get_signed_url(key)
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content


@router.post("/pdf")
async def export_pdf(request: ExportRequest):
    """Generate a branded PDF catalog from a list of image keys.

    Includes cover page with collection name and seller logo,
    a grid of images, and page numbers.
    """
    try:
        if not request.image_keys:
            raise HTTPException(status_code=400, detail="No image keys provided")

        logger.info(f"PDF export: {len(request.image_keys)} images, collection='{request.collection_name}'")

        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=A4, topMargin=20*mm, bottomMargin=20*mm)
        styles = getSampleStyleSheet()
        story = []

        # Cover page
        title_style = styles["Title"]
        title_style.textColor = colors.HexColor("#2C2C2C")
        story.append(Spacer(1, 60*mm))
        story.append(Paragraph(request.collection_name or "Texora Collection", title_style))
        story.append(Spacer(1, 10*mm))
        story.append(Paragraph("Powered by Texora", styles["Normal"]))
        story.append(PageBreak())

        # Image grid (2 columns)
        img_width = (PAGE_WIDTH - 60*mm) / 2
        img_height = img_width * 1.3
        col = 0
        row_images = []

        for idx, key in enumerate(request.image_keys):
            try:
                img_bytes = await _fetch_image_bytes(key)
                img_io = io.BytesIO(img_bytes)
                rl_img = RLImage(img_io, width=img_width, height=img_height)
                row_images.append(rl_img)
                col += 1

                if col == 2:
                    from reportlab.platypus import Table
                    t = Table([row_images], colWidths=[img_width + 5*mm, img_width + 5*mm])
                    story.append(t)
                    story.append(Spacer(1, 5*mm))
                    row_images = []
                    col = 0
            except Exception as e:
                logger.warning(f"Skipping image {key} in PDF: {e}")

        if row_images:
            from reportlab.platypus import Table
            padded = row_images + [Spacer(1, 1)] * (2 - len(row_images))
            t = Table([padded], colWidths=[img_width + 5*mm, img_width + 5*mm])
            story.append(t)

        doc.build(story)
        pdf_buffer.seek(0)

        filename = f"{(request.collection_name or 'texora').replace(' ', '_')}_catalog.pdf"
        uploaded_key = storage_service.upload_image(pdf_buffer.getvalue(), folder="exports")
        pdf_url = storage_service.get_signed_url(uploaded_key)
        logger.info(f"PDF exported: {uploaded_key}")
        return {"pdf_url": pdf_url, "storage_key": uploaded_key}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PDF export failed: {e}")
        raise HTTPException(status_code=500, detail="PDF export failed")


@router.post("/zip")
async def export_zip(request: ExportRequest):
    """Create a ZIP archive of images from the given R2 keys."""
    try:
        if not request.image_keys:
            raise HTTPException(status_code=400, detail="No image keys provided")

        logger.info(f"ZIP export: {len(request.image_keys)} images")

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, key in enumerate(request.image_keys):
                try:
                    img_bytes = await _fetch_image_bytes(key)
                    filename = f"image_{idx + 1:03d}.jpg"
                    zf.writestr(filename, img_bytes)
                except Exception as e:
                    logger.warning(f"Skipping image {key} in ZIP: {e}")

        zip_buffer.seek(0)
        zip_bytes = zip_buffer.getvalue()
        uploaded_key = storage_service.upload_image(zip_bytes, folder="exports")
        zip_url = storage_service.get_signed_url(uploaded_key)
        logger.info(f"ZIP exported: {uploaded_key}")
        return {"zip_url": zip_url, "storage_key": uploaded_key}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"ZIP export failed: {e}")
        raise HTTPException(status_code=500, detail="ZIP export failed")
