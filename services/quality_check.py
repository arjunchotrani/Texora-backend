"""Image quality scoring service using OpenCV."""

import cv2
import numpy as np
from io import BytesIO
from PIL import Image
from utils.logger import logger


class QualityCheckService:
    """Scores image quality based on sharpness and resolution."""

    def score(self, image_bytes: bytes) -> int:
        """Score image quality from 0 to 100.

        Weighted: sharpness 60%, resolution 40%.

        Args:
            image_bytes: Raw image bytes.

        Returns:
            Integer quality score 0–100.
        """
        try:
            img_pil = Image.open(BytesIO(image_bytes)).convert("RGB")
            width, height = img_pil.size

            img_np = np.array(img_pil)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(100, int(laplacian_var / 5))

            total_pixels = width * height
            if total_pixels >= 2_000_000:
                resolution_score = 100
            elif total_pixels >= 1_000_000:
                resolution_score = 80
            elif total_pixels >= 500_000:
                resolution_score = 60
            elif total_pixels >= 200_000:
                resolution_score = 40
            else:
                resolution_score = 20

            final_score = int(sharpness_score * 0.6 + resolution_score * 0.4)
            final_score = max(0, min(100, final_score))

            logger.info(f"Quality score: {final_score} (sharpness={sharpness_score}, resolution={resolution_score}, size={width}x{height})")
            return final_score

        except Exception as e:
            logger.error(f"Quality check failed: {e}")
            return 50


quality_check_service = QualityCheckService()
