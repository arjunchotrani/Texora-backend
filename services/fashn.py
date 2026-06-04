"""FASHN AI virtual try-on service."""

import os
import asyncio
import httpx
from utils.logger import logger


class GenerationFailed(Exception):
    """Raised when FASHN AI returns a failure status."""


class GenerationTimeout(Exception):
    """Raised when FASHN AI polling exceeds the maximum attempts."""


_FASHN_BASE = "https://api.fashn.ai/v1"
_POLL_INTERVAL = 3
_MAX_ATTEMPTS = 60


class TryOnService:
    """Abstraction layer for FASHN AI virtual try-on API."""

    def __init__(self) -> None:
        """Initialise with API key from environment."""
        self._api_key = os.getenv("FASHN_API_KEY", "")
        self._headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def generate(
        self,
        garment_url: str,
        model_url: str,
        category: str,
        garment_photo_type: str = "on-model",
        restore_clothes: bool = True,
        quality: str = "quality",
        model_version: str = "v1.6",
        seed: int | None = None,
    ) -> bytes:
        """Run virtual try-on and return generated image bytes.

        Args:
            garment_url: Publicly accessible URL of the garment image.
            model_url: Publicly accessible URL of the model image.
            category: Garment category string.
            garment_photo_type: "on-model" or "flat-lay".
            restore_clothes: Preserve garment details.
            quality: "quality" or "balanced".
            model_version: FASHN model version string.

        Returns:
            Raw bytes of the generated image.

        Raises:
            GenerationFailed: If FASHN AI reports a failure.
            GenerationTimeout: If polling exceeds max attempts.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            run_id = await self._submit_job(
                client, garment_url, model_url, category,
                garment_photo_type, restore_clothes, quality, model_version, seed
            )
            image_url = await self._poll_result(client, run_id)
            return await self._download_result(client, image_url)

    async def _submit_job(
        self,
        client: httpx.AsyncClient,
        garment_url: str,
        model_url: str,
        category: str,
        garment_photo_type: str = "on-model",
        restore_clothes: bool = True,
        quality: str = "quality",
        model_version: str = "v1.6",
        seed: int | None = None,
    ) -> str:
        """Submit generation job and return run ID."""
        payload = {
            "model_image": model_url,
            "garment_image": garment_url,
            "category": category,
            "garment_photo_type": garment_photo_type,
            "restore_clothes": restore_clothes,
            "quality": quality,
            "model_version": model_version,
            "num_samples": 1,
        }
        if seed is not None:
            payload["seed"] = seed
        logger.info(f"Submitting FASHN job for category={category}")
        response = await client.post(
            f"{_FASHN_BASE}/run",
            headers=self._headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        run_id = data.get("id")
        if not run_id:
            raise GenerationFailed(f"No run ID in FASHN response: {data}")
        logger.info(f"FASHN job submitted: {run_id}")
        return run_id

    async def _poll_result(self, client: httpx.AsyncClient, run_id: str) -> str:
        """Poll FASHN status endpoint until completion. Returns output image URL."""
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            await asyncio.sleep(_POLL_INTERVAL)
            logger.debug(f"Polling FASHN status for {run_id} (attempt {attempt})")
            response = await client.get(
                f"{_FASHN_BASE}/status/{run_id}",
                headers=self._headers,
            )
            response.raise_for_status()
            data = response.json()
            status = data.get("status")

            if status == "completed":
                output = data.get("output") or []
                if not output:
                    raise GenerationFailed(f"FASHN completed but no output: {data}")
                image_url = output[0] if isinstance(output, list) else output
                logger.info(f"FASHN job {run_id} completed")
                return image_url

            if status == "failed":
                error = data.get("error", "Unknown error")
                logger.error(f"FASHN job {run_id} failed: {error}")
                raise GenerationFailed(f"FASHN generation failed: {error}")

            logger.debug(f"FASHN status for {run_id}: {status}")

        raise GenerationTimeout(f"FASHN job {run_id} did not complete within {_MAX_ATTEMPTS} attempts")

    async def _download_result(self, client: httpx.AsyncClient, image_url: str) -> bytes:
        """Download the generated image and return bytes."""
        logger.info(f"Downloading FASHN result from {image_url}")
        response = await client.get(image_url, timeout=60)
        response.raise_for_status()
        return response.content


tryon_service = TryOnService()
