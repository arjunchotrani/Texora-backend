"""Upscaling service using Real-ESRGAN with Pillow fallback."""

from io import BytesIO
from PIL import Image
from utils.logger import logger


class UpscalingService:

    def upscale(self, image_bytes: bytes, scale: int = 2) -> bytes:
        """
        Image upscale karo.
        Real-ESRGAN try karo — Pillow fallback.

        scale: 2 = 2x, 4 = 4x
        """
        try:
            return self._realesrgan_upscale(image_bytes, scale)
        except Exception as e:
            logger.warning(f"Real-ESRGAN failed — Pillow fallback: {e}")
            return self._pillow_upscale(image_bytes, scale)

    def _realesrgan_upscale(self, image_bytes: bytes, scale: int) -> bytes:
        """Real-ESRGAN upscale."""
        import numpy as np
        import cv2
        import os
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        img_np = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        model_path = os.getenv(
            "ML_MODELS_PATH", "/app/ml_models"
        ) + "/RealESRGAN_x4plus.pth"

        model = RRDBNet(
            num_in_ch=3, num_out_ch=3,
            num_feat=64, num_block=23,
            num_grow_ch=32, scale=4
        )
        upsampler = RealESRGANer(
            scale=4, model_path=model_path,
            model=model, half=False
        )
        output, _ = upsampler.enhance(img_bgr, outscale=scale)
        _, buf = cv2.imencode(
            ".jpg", output,
            [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        )
        logger.info(f"Real-ESRGAN {scale}x upscale complete")
        return buf.tobytes()

    def _pillow_upscale(self, image_bytes: bytes, scale: int) -> bytes:
        """Pillow Lanczos upscale fallback. Preserves alpha if present."""
        img = Image.open(BytesIO(image_bytes))
        mode = img.mode  # preserve original mode (RGBA or RGB)
        new_size = (img.width * scale, img.height * scale)
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        out = BytesIO()
        # Use PNG to preserve alpha channel; JPEG if RGB-only
        fmt = "PNG" if mode == "RGBA" else "JPEG"
        save_kwargs = {} if fmt == "PNG" else {"quality": 95}
        img.save(out, format=fmt, **save_kwargs)
        logger.info(f"Pillow {scale}x upscale complete ({fmt})")
        return out.getvalue()


upscaling_service = UpscalingService()
