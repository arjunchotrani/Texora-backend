"""Image refinery service — Basic (Pillow), Pro (Real-ESRGAN), Editorial (SiliconFlow)."""

import os
import httpx
from io import BytesIO
from PIL import Image
from services.poster import poster_service
from utils.logger import logger


class RefineryService:
    """Handles image upscaling and enhancement at three quality tiers."""

    def basic_refinery(self, image_bytes: bytes, logo_bytes: bytes | None = None) -> bytes:
        """Basic refinery: Pillow sharpening + logo swap.

        Args:
            image_bytes: Input image bytes.
            logo_bytes: Optional seller logo bytes.

        Returns:
            Refined JPEG bytes.
        """
        try:
            from PIL import ImageFilter, ImageEnhance
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            img = img.filter(ImageFilter.SHARPEN)
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.1)
            out = BytesIO()
            img.save(out, format="JPEG", quality=92)
            refined_bytes = out.getvalue()
            result = poster_service.apply_branding(
                refined_bytes,
                logo_bytes=logo_bytes,
                use_texora_watermark=(logo_bytes is None),
            )
            logger.info("Basic refinery complete")
            return result
        except Exception as e:
            logger.error(f"Basic refinery failed: {e}")
            raise

    def pro_refinery(self, image_bytes: bytes, logo_bytes: bytes | None = None) -> bytes:
        """Pro refinery: Real-ESRGAN upscale (falls back to Pillow) + logo.

        Args:
            image_bytes: Input image bytes.
            logo_bytes: Optional seller logo bytes.

        Returns:
            Refined JPEG bytes.
        """
        try:
            upscaled = self._realesrgan_upscale(image_bytes)
            result = poster_service.apply_branding(
                upscaled,
                logo_bytes=logo_bytes,
                use_texora_watermark=(logo_bytes is None),
            )
            logger.info("Pro refinery complete")
            return result
        except Exception as e:
            logger.error(f"Pro refinery failed: {e}")
            raise

    def _realesrgan_upscale(self, image_bytes: bytes) -> bytes:
        """Attempt Real-ESRGAN upscale, fall back to Pillow 2x."""
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            import numpy as np, cv2
            img_np = np.frombuffer(image_bytes, np.uint8)
            img_bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            model_path = os.getenv("ML_MODELS_PATH", "/app/ml_models") + "/RealESRGAN_x4plus.pth"
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            upsampler = RealESRGANer(scale=4, model_path=model_path, model=model, half=False)
            output, _ = upsampler.enhance(img_bgr, outscale=2)
            _, buf = cv2.imencode(".jpg", output, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            logger.info("Real-ESRGAN upscale successful")
            return buf.tobytes()
        except Exception as e:
            logger.warning(f"Real-ESRGAN not available, falling back to Pillow: {e}")
            return self._pillow_upscale(image_bytes)

    def _pillow_upscale(self, image_bytes: bytes) -> bytes:
        """Pillow 2x Lanczos upscale fallback."""
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        new_size = (img.width * 2, img.height * 2)
        img = img.resize(new_size, Image.LANCZOS)
        out = BytesIO()
        img.save(out, format="JPEG", quality=93)
        return out.getvalue()

    async def editorial_refinery(self, image_bytes: bytes, logo_bytes: bytes | None = None) -> bytes:
        """Editorial refinery: SiliconFlow FLUX enhancement + logo.

        Args:
            image_bytes: Input image bytes.
            logo_bytes: Optional seller logo bytes.

        Returns:
            Refined JPEG bytes.
        """
        try:
            api_key = os.getenv("SILICON_FLOW_API_KEY", "")
            import base64
            b64_image = base64.b64encode(image_bytes).decode()
            payload = {
                "model": "black-forest-labs/FLUX.1-dev",
                "image": f"data:image/jpeg;base64,{b64_image}",
                "prompt": "ultra high quality fashion photography, 8k, sharp details, photorealistic, luxury editorial",
                "strength": 0.35,
            }
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    "https://api.siliconflow.cn/v1/image/generations",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                url = data["images"][0]["url"]
                img_response = await client.get(url)
                enhanced_bytes = img_response.content

            result = poster_service.apply_branding(
                enhanced_bytes,
                logo_bytes=logo_bytes,
                use_texora_watermark=(logo_bytes is None),
            )
            logger.info("Editorial refinery complete")
            return result
        except Exception as e:
            logger.error(f"Editorial refinery failed: {e}")
            raise


refinery_service = RefineryService()
