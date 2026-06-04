"""Generation request and response models."""

from typing import Optional
from pydantic import BaseModel, Field
from models.garment import GarmentCategory, FabricType, GenerationTier


class GenerationRequest(BaseModel):
    """Full generation request from seller."""
    category: GarmentCategory
    fabric: FabricType
    tier: GenerationTier
    model_id: str = Field(..., description="Model image identifier")
    pose: str = Field(..., description="Pose key e.g. standing_front")
    background: str = Field(..., description="Background key e.g. studio_white")
    shot_style: str = Field(default="full_body", description="Shot style e.g. full_body, half_body")
    collection_name: Optional[str] = Field(default="", description="Collection label for branding")
    user_id: str = Field(..., description="Seller user ID")
    logo_key: Optional[str] = Field(default=None, description="R2 key for seller logo")
    is_trial: bool = Field(default=False, description="Free trial — adds Texora watermark")


class GenerationResponse(BaseModel):
    """Response returned after generation pipeline."""
    output_url: str
    quality_score: int
    input_quality: int
    needs_refinery: bool
    storage_key: str
