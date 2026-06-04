"""Fashion Design service — fabric swatch → styled garment poster via Gemini Image API."""

import os
import base64
from dataclasses import dataclass
from io import BytesIO
from PIL import Image
from utils.logger import logger

_PROMPT_TEMPLATE = (
    "You are a fashion design AI. Generate a professional ethnic Indian garment catalog poster. "
    "Garment: {garment_type}. Color theme: {color_theme}. Occasion: {occasion}. "
    "Style notes: {style_notes}. "
    "Use the provided fabric swatch texture. Show the garment on a clean white background, "
    "as a real e-commerce product photograph. Photorealistic, high quality."
)


@dataclass
class FashionDesignResult:
    image_bytes: bytes
    garment_type: str
    color_theme: str
    prompt_used: str
    variant_index: int
    source: str  # "gemini_image" | "placeholder"


class FashionDesignService:

    def __init__(self) -> None:
        self._api_key = os.getenv("GEMINI_API_KEY", "")
        self._available = bool(self._api_key)
        if not self._available:
            logger.warning(
                "GEMINI_API_KEY not set — fashion_design will return placeholder images"
            )

    def generate_from_fabric(
        self,
        fabric_bytes: bytes,
        garment_type: str = "kurti",
        color_theme: str = "",
        occasion: str = "casual",
        style_notes: str = "",
        num_variants: int = 3,
    ) -> list[FashionDesignResult]:
        """Generate num_variants garment design images from a fabric swatch.

        Falls back to solid-color placeholder when GEMINI_API_KEY not set.
        """
        if not self._available:
            return [self._placeholder(garment_type, color_theme, i) for i in range(num_variants)]

        results: list[FashionDesignResult] = []
        for i in range(num_variants):
            notes = f"{style_notes} Variant {i + 1}.".strip()
            try:
                result = self._call_gemini_image(
                    fabric_bytes, garment_type, color_theme, occasion, notes, i
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Fashion design variant {i + 1} failed: {e}")
                results.append(self._placeholder(garment_type, color_theme, i))

        return results

    def _call_gemini_image(
        self,
        fabric_bytes: bytes,
        garment_type: str,
        color_theme: str,
        occasion: str,
        style_notes: str,
        variant_index: int,
    ) -> FashionDesignResult:
        import httpx
        prompt = _PROMPT_TEMPLATE.format(
            garment_type=garment_type,
            color_theme=color_theme or "natural",
            occasion=occasion,
            style_notes=style_notes,
        )
        b64 = base64.b64encode(fabric_bytes).decode("utf-8")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "temperature": 0.7,
            },
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash-preview-image-generation:generateContent?key={self._api_key}"
        )
        resp = httpx.post(url, json=payload, timeout=90)
        resp.raise_for_status()
        parts = resp.json()["candidates"][0]["content"]["parts"]
        for part in parts:
            if "inline_data" in part:
                img_bytes = base64.b64decode(part["inline_data"]["data"])
                return FashionDesignResult(
                    image_bytes=img_bytes,
                    garment_type=garment_type,
                    color_theme=color_theme,
                    prompt_used=prompt,
                    variant_index=variant_index,
                    source="gemini_image",
                )
        raise ValueError("Gemini Image API returned no image data in response")

    def _placeholder(
        self, garment_type: str, color_theme: str, variant_index: int
    ) -> FashionDesignResult:
        img = Image.new("RGB", (800, 1000), color=(245, 245, 245))
        out = BytesIO()
        img.save(out, format="JPEG", quality=85)
        return FashionDesignResult(
            image_bytes=out.getvalue(),
            garment_type=garment_type,
            color_theme=color_theme,
            prompt_used="",
            variant_index=variant_index,
            source="placeholder",
        )


fashion_design_service = FashionDesignService()
