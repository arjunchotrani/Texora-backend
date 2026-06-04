"""Image utility functions for resizing and compression."""

from io import BytesIO
from PIL import Image
from utils.logger import logger


def resize_for_whatsapp(image_bytes: bytes) -> bytes:
    """Resize image for WhatsApp sharing (max 800x1000, JPEG 85%)."""
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img.thumbnail((800, 1000), Image.LANCZOS)
        out = BytesIO()
        img.save(out, format="JPEG", quality=85, optimize=True)
        return out.getvalue()
    except Exception as e:
        logger.error(f"resize_for_whatsapp failed: {e}")
        raise


def resize_for_instagram(image_bytes: bytes) -> bytes:
    """Resize and square-crop image for Instagram (1080x1080, JPEG 90%)."""
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        min_dim = min(w, h)
        left = (w - min_dim) // 2
        top = (h - min_dim) // 2
        img = img.crop((left, top, left + min_dim, top + min_dim))
        img = img.resize((1080, 1080), Image.LANCZOS)
        out = BytesIO()
        img.save(out, format="JPEG", quality=90, optimize=True)
        return out.getvalue()
    except Exception as e:
        logger.error(f"resize_for_instagram failed: {e}")
        raise


def resize_for_website(image_bytes: bytes) -> bytes:
    """Resize image for website display (max 1200x1600, JPEG 90%, aspect ratio preserved)."""
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img.thumbnail((1200, 1600), Image.LANCZOS)
        out = BytesIO()
        img.save(out, format="JPEG", quality=90, optimize=True)
        return out.getvalue()
    except Exception as e:
        logger.error(f"resize_for_website failed: {e}")
        raise


def compress_for_storage(image_bytes: bytes) -> bytes:
    """Compress image for storage efficiency (JPEG 80%)."""
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        out = BytesIO()
        img.save(out, format="JPEG", quality=80, optimize=True)
        return out.getvalue()
    except Exception as e:
        logger.error(f"compress_for_storage failed: {e}")
        raise
