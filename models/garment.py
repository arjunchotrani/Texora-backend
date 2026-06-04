"""Garment-related enums and base types."""

from enum import Enum


class GarmentCategory(str, Enum):
    """Supported garment categories."""
    saree = "saree"
    anarkali = "anarkali"
    kurti = "kurti"
    lehenga = "lehenga"
    salwar = "salwar"
    bridal = "bridal"
    sherwani = "sherwani"
    kurta_pajama = "kurta_pajama"
    pathani = "pathani"


class FabricType(str, Enum):
    """Supported fabric types."""
    silk = "silk"
    cotton = "cotton"
    chiffon = "chiffon"
    georgette = "georgette"
    velvet = "velvet"
    polyester = "polyester"


class GenerationTier(str, Enum):
    """Pricing tiers for generation."""
    commerce = "commerce"
    professional = "professional"
    editorial = "editorial"
