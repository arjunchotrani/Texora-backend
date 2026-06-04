"""Cloudflare R2 storage service via boto3."""

import os
import uuid
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from utils.logger import logger


class StorageService:
    """Handles image upload, signed URL generation, and deletion on Cloudflare R2."""

    def __init__(self) -> None:
        """Initialise storage service (client built lazily on first use)."""
        self._client = None

    def _get_client(self):
        """Return existing client or build one lazily."""
        if self._client is not None:
            return self._client
        endpoint = os.getenv("CLOUDFLARE_R2_ENDPOINT", "")
        access_key = os.getenv("CLOUDFLARE_R2_ACCESS_KEY", "")
        secret_key = os.getenv("CLOUDFLARE_R2_SECRET_KEY", "")
        if not endpoint:
            raise RuntimeError("CLOUDFLARE_R2_ENDPOINT is not set. Add it to your .env file.")
        try:
            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                config=Config(signature_version="s3v4"),
                region_name="auto",
            )
            logger.info("R2 storage client initialised")
            return self._client
        except Exception as e:
            logger.error(f"Failed to initialise R2 client: {e}")
            raise

    @property
    def _bucket(self) -> str:
        return os.getenv("CLOUDFLARE_R2_BUCKET", "texora")

    def upload_image(self, image_bytes: bytes, folder: str = "generated") -> str:
        """Upload image bytes to R2 and return the object key.

        Args:
            image_bytes: Raw image bytes.
            folder: Destination folder prefix inside the bucket.

        Returns:
            Object key string.
        """
        try:
            key = f"{folder}/{uuid.uuid4().hex}.jpg"
            self._get_client().put_object(
                Bucket=self._bucket,
                Key=key,
                Body=image_bytes,
                ContentType="image/jpeg",
            )
            logger.info(f"Uploaded image to R2: {key}")
            return key
        except (BotoCoreError, ClientError) as e:
            logger.error(f"R2 upload failed: {e}")
            raise

    def get_signed_url(self, key: str, expires: int = 3600) -> str:
        """Generate a pre-signed URL for an R2 object.

        Args:
            key: Object key in the bucket.
            expires: URL expiry in seconds (default 1 hour).

        Returns:
            Pre-signed URL string.
        """
        try:
            url = self._get_client().generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": key},
                ExpiresIn=expires,
            )
            logger.info(f"Generated signed URL for {key}")
            return url
        except (BotoCoreError, ClientError) as e:
            logger.error(f"Signed URL generation failed: {e}")
            raise

    def delete_image(self, key: str) -> bool:
        """Delete an object from R2.

        Args:
            key: Object key to delete.

        Returns:
            True on success, False on failure.
        """
        try:
            self._get_client().delete_object(Bucket=self._bucket, Key=key)
            logger.info(f"Deleted R2 object: {key}")
            return True
        except (BotoCoreError, ClientError) as e:
            logger.error(f"R2 delete failed for {key}: {e}")
            return False


storage_service = StorageService()
