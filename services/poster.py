"""Poster and branding service using Pillow."""

from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from utils.logger import logger


class PosterService:
    """Applies branding overlays (logo, watermark, collection name) to generated images."""

    def apply_branding(
        self,
        image_bytes: bytes,
        logo_bytes: bytes | None = None,
        collection_name: str = "",
        use_texora_watermark: bool = True,
    ) -> bytes:
        """Apply branding to image and return JPEG bytes.

        Args:
            image_bytes: Raw generated image bytes.
            logo_bytes: Optional seller logo bytes.
            collection_name: Optional collection label for bottom-right.
            use_texora_watermark: If True, show Texora watermark instead of seller logo.

        Returns:
            JPEG bytes at quality=95.
        """
        try:
            img = Image.open(BytesIO(image_bytes)).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            width, height = img.size

            if not use_texora_watermark and logo_bytes:
                self._apply_logo(overlay, logo_bytes, width, height)
            elif use_texora_watermark:
                self._apply_texora_watermark(draw, width, height)

            if collection_name:
                self._apply_collection_name(draw, collection_name, width, height)

            combined = Image.alpha_composite(img, overlay).convert("RGB")
            out = BytesIO()
            combined.save(out, format="JPEG", quality=95, optimize=True)
            logger.info("Branding applied successfully")
            return out.getvalue()

        except Exception as e:
            logger.error(f"Branding application failed: {e}")
            raise

    def _apply_logo(self, overlay: Image.Image, logo_bytes: bytes, width: int, height: int) -> None:
        """Place seller logo at top-right corner (15% of image width)."""
        try:
            logo = Image.open(BytesIO(logo_bytes)).convert("RGBA")
            logo_width = int(width * 0.15)
            logo_height = int(logo.height * (logo_width / logo.width))
            logo = logo.resize((logo_width, logo_height), Image.LANCZOS)
            margin = int(width * 0.02)
            x = width - logo_width - margin
            y = margin
            overlay.paste(logo, (x, y), logo)
        except Exception as e:
            logger.warning(f"Logo application failed: {e}")

    def _apply_texora_watermark(self, draw: ImageDraw.Draw, width: int, height: int) -> None:
        """Place semi-transparent Texora watermark at bottom-left."""
        try:
            font_size = max(16, int(width * 0.025))
            try:
                font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                    font_size
                )
            except Exception:
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except Exception:
                    font = ImageFont.load_default()
            text = "Powered by Texora"
            margin = int(width * 0.02)
            x = margin
            y = height - font_size - margin - 10
            draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, 120))
            draw.text((x, y), text, font=font, fill=(255, 255, 255, 180))
        except Exception as e:
            logger.warning(f"Watermark application failed: {e}")

    def _apply_collection_name(self, draw: ImageDraw.Draw, name: str, width: int, height: int) -> None:
        """Place collection name at bottom-right corner."""
        try:
            font_size = max(14, int(width * 0.022))
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()
            margin = int(width * 0.02)
            bbox = draw.textbbox((0, 0), name, font=font)
            text_width = bbox[2] - bbox[0]
            x = width - text_width - margin
            y = height - font_size - margin - 10
            draw.text((x + 1, y + 1), name, font=font, fill=(0, 0, 0, 120))
            draw.text((x, y), name, font=font, fill=(255, 255, 255, 200))
        except Exception as e:
            logger.warning(f"Collection name application failed: {e}")


poster_service = PosterService()
