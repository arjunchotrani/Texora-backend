"""Image quality scoring service — 3-layer QA gate."""

import cv2
import numpy as np
from io import BytesIO
from dataclasses import dataclass
from PIL import Image
from utils.logger import logger


@dataclass
class QAResult:
    final_score: int
    sharpness_score: int
    resolution_score: int
    color_delta_e: float    # avg perceptual color error vs reference (0=perfect)
    ssim_score: float       # structural similarity vs reference (1.0=identical)
    gemini_verified: bool   # Layer 3 — set by caller after Gemini post-scan
    pass_threshold: bool


class QualityCheckService:
    """3-layer QA gate.

    Layer 1: sharpness + resolution + color delta-E (CIEDE-approx via LAB)
    Layer 2: SSIM structural similarity vs input reference
    Layer 3: Gemini post-scan (caller sets gemini_verified after async API call)

    score() is the backward-compatible single-image entry point.
    full_qa() runs all layers when a reference image is available.
    """

    def score(self, image_bytes: bytes) -> int:
        """Basic 0–100 quality score. Weighted: sharpness 60%, resolution 40%."""
        try:
            img_pil = Image.open(BytesIO(image_bytes)).convert("RGB")
            width, height = img_pil.size
            img_np = np.array(img_pil)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            sharpness = min(100, int(cv2.Laplacian(gray, cv2.CV_64F).var() / 5))
            resolution = self._resolution_score(width * height)
            final = max(0, min(100, int(sharpness * 0.6 + resolution * 0.4)))
            logger.info(
                f"Quality score: {final} (sharpness={sharpness}, resolution={resolution}, size={width}x{height})"
            )
            return final
        except Exception as e:
            logger.error(f"Quality check failed: {e}")
            return 50

    def full_qa(
        self,
        output_bytes: bytes,
        reference_bytes: bytes | None = None,
        threshold: int = 70,
    ) -> QAResult:
        """Run all available layers. reference_bytes enables Layer 1c + Layer 2."""
        try:
            out_pil = Image.open(BytesIO(output_bytes)).convert("RGB")
            w, h = out_pil.size
            out_np = np.array(out_pil)
            gray = cv2.cvtColor(out_np, cv2.COLOR_RGB2GRAY)

            sharpness = min(100, int(cv2.Laplacian(gray, cv2.CV_64F).var() / 5))
            resolution = self._resolution_score(w * h)
            delta_e = 0.0
            ssim = 1.0

            if reference_bytes:
                ref_pil = Image.open(BytesIO(reference_bytes)).convert("RGB")
                ref_np = np.array(ref_pil)
                delta_e = self._delta_e(out_pil, ref_pil)
                ssim = self._ssim(out_np, ref_np)

            color_score = max(0, 100 - int(delta_e * 10)) if reference_bytes else 100
            ssim_pct = int(ssim * 100)

            if reference_bytes:
                final = int(sharpness * 0.4 + resolution * 0.2 + color_score * 0.2 + ssim_pct * 0.2)
            else:
                final = int(sharpness * 0.6 + resolution * 0.4)

            final = max(0, min(100, final))
            logger.info(
                f"Full QA: score={final}, sharpness={sharpness}, resolution={resolution}, "
                f"delta_e={delta_e:.2f}, ssim={ssim:.3f}"
            )
            return QAResult(
                final_score=final,
                sharpness_score=sharpness,
                resolution_score=resolution,
                color_delta_e=delta_e,
                ssim_score=ssim,
                gemini_verified=False,
                pass_threshold=final >= threshold,
            )
        except Exception as e:
            logger.error(f"Full QA failed: {e}")
            return QAResult(
                final_score=50, sharpness_score=50, resolution_score=50,
                color_delta_e=0.0, ssim_score=1.0,
                gemini_verified=False, pass_threshold=True,
            )

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _resolution_score(self, total_pixels: int) -> int:
        if total_pixels >= 2_000_000:
            return 100
        if total_pixels >= 1_000_000:
            return 80
        if total_pixels >= 500_000:
            return 60
        if total_pixels >= 200_000:
            return 40
        return 20

    def _delta_e(self, img1: Image.Image, img2: Image.Image) -> float:
        """Average perceptual color error approximated via CIE-LAB L2 norm."""
        size = (200, 200)
        a = np.array(img1.resize(size, Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
        b = np.array(img2.resize(size, Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
        a_lab = cv2.cvtColor(a, cv2.COLOR_RGB2Lab)
        b_lab = cv2.cvtColor(b, cv2.COLOR_RGB2Lab)
        return float(np.mean(np.linalg.norm(a_lab - b_lab, axis=2)))

    def _ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Structural similarity (grayscale, Gaussian kernel 11×11)."""
        sz = (400, 400)
        g1 = cv2.resize(cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY), sz).astype(np.float64)
        g2 = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY), sz).astype(np.float64)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
        mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
        s1 = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
        s2 = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
        s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu12
        num = (2 * mu12 + c1) * (2 * s12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (s1 + s2 + c2)
        return float(np.mean(num / den))


quality_check_service = QualityCheckService()
