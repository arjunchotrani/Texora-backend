"""Gemini Vision auto-detection service for garment analysis."""

import os
import json
import base64
from dataclasses import dataclass, field
from typing import Optional
from utils.logger import logger

_ANALYZE_PROMPT = """You are a fashion expert analyzing ethnic Indian garments for a virtual try-on product catalog.

Analyze this garment image and return ONLY a valid JSON object with these exact fields:
{
  "garment_type": "saree|anarkali|kurti|lehenga|salwar|bridal|sherwani|kurta_pajama|pathani",
  "primary_color": "#RRGGBB hex string",
  "secondary_colors": ["#hex1", "#hex2"],
  "fabric_estimate": "silk|cotton|chiffon|georgette|velvet|polyester",
  "has_embroidery": true or false,
  "embroidery_type": "zari|resham|sequin|stone|mirror|none",
  "embroidery_coverage": "heavy|medium|light|none",
  "has_print": true or false,
  "print_type": "block_print|screen_print|digital_print|none",
  "neckline": "round|v_neck|boat_neck|collar|mandarin|none",
  "sleeve_type": "sleeveless|short|3_quarter|full|none",
  "occasion": "casual|festive|wedding|office|bridal",
  "fashn_prompt_addition": "one sentence description for generation prompt",
  "qa_fingerprint": {
    "dominant_colors": ["#hex1", "#hex2", "#hex3"],
    "embroidery_zones": ["upper_body", "lower_body", "border", "neck", "sleeve"],
    "texture_complexity": "high|medium|low"
  },
  "confidence": 0.0
}

Return ONLY valid JSON, no markdown code fences, no explanation."""


@dataclass
class GarmentAnalysis:
    garment_type: str
    primary_color: str
    secondary_colors: list
    fabric_estimate: str
    has_embroidery: bool
    embroidery_type: str
    embroidery_coverage: str
    has_print: bool
    print_type: str
    neckline: str
    sleeve_type: str
    occasion: str
    fashn_prompt_addition: str
    qa_fingerprint: dict
    confidence: float
    source: str = "gemini"


class GeminiVisionService:

    def __init__(self) -> None:
        self._api_key = os.getenv("GEMINI_API_KEY", "")
        self._available = bool(self._api_key)
        if not self._available:
            logger.warning("GEMINI_API_KEY not set — gemini_vision will use mock fallback")

    def analyze_garment(self, image_bytes: bytes) -> GarmentAnalysis:
        """Analyze garment with Gemini Vision. Falls back to mock if key absent."""
        if not self._available:
            return self._mock_analysis()
        try:
            return self._call_gemini(image_bytes)
        except Exception as e:
            logger.warning(f"Gemini vision failed, using mock: {e}")
            return self._mock_analysis()

    def _call_gemini(self, image_bytes: bytes) -> GarmentAnalysis:
        import httpx
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": _ANALYZE_PROMPT},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-pro:generateContent?key={self._api_key}"
        )
        resp = httpx.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        # Strip markdown fences if Gemini wraps in ```json
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        parsed = json.loads(text)
        return GarmentAnalysis(
            garment_type=parsed.get("garment_type", "kurti"),
            primary_color=parsed.get("primary_color", "#FFFFFF"),
            secondary_colors=parsed.get("secondary_colors", []),
            fabric_estimate=parsed.get("fabric_estimate", "cotton"),
            has_embroidery=parsed.get("has_embroidery", False),
            embroidery_type=parsed.get("embroidery_type", "none"),
            embroidery_coverage=parsed.get("embroidery_coverage", "none"),
            has_print=parsed.get("has_print", False),
            print_type=parsed.get("print_type", "none"),
            neckline=parsed.get("neckline", "round"),
            sleeve_type=parsed.get("sleeve_type", "3_quarter"),
            occasion=parsed.get("occasion", "casual"),
            fashn_prompt_addition=parsed.get("fashn_prompt_addition", ""),
            qa_fingerprint=parsed.get("qa_fingerprint", {}),
            confidence=float(parsed.get("confidence", 0.9)),
            source="gemini",
        )

    def _mock_analysis(self) -> GarmentAnalysis:
        return GarmentAnalysis(
            garment_type="kurti",
            primary_color="#C47ABA",
            secondary_colors=["#F5E6D3"],
            fabric_estimate="cotton",
            has_embroidery=False,
            embroidery_type="none",
            embroidery_coverage="none",
            has_print=False,
            print_type="none",
            neckline="round",
            sleeve_type="3_quarter",
            occasion="casual",
            fashn_prompt_addition="",
            qa_fingerprint={
                "dominant_colors": ["#C47ABA", "#F5E6D3"],
                "embroidery_zones": [],
                "texture_complexity": "low",
            },
            confidence=0.0,
            source="mock",
        )


gemini_vision_service = GeminiVisionService()
