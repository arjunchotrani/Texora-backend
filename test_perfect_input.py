"""
Texora Perfect Input Pipeline Test
Tests all preprocessing stages visually.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv()

from services.background_removal import background_removal_service
from PIL import Image
import io


def test_perfect_input(
    image_path: str,
    input_type: str = "mannequin",
    tier: str = "professional",
    fabric: str = "cotton",
):
    print(f"\n{'='*60}")
    print(f"Texora — Perfect Input Pipeline Test")
    print(f"{'='*60}")
    print(f"Image:  {image_path}")
    print(f"Type:   {input_type} | Tier: {tier} | Fabric: {fabric}")
    print(f"{'='*60}")

    if not os.path.exists(image_path):
        print(f"ERROR: {image_path} not found")
        return

    with open(image_path, "rb") as f:
        original_bytes = f.read()

    original_img = Image.open(io.BytesIO(original_bytes))
    print(f"\nOriginal: {original_img.size[0]}x{original_img.size[1]} px — {len(original_bytes)/1024:.1f} KB")

    print(f"\nRunning 4-step pipeline...")
    print(f"  Step 1:  Resolution gate — 2x upscale only if < 600x800")
    print(f"  Step 2:  ISNet segmentation — RGBA transparent PNG")
    print(f"  Step 3:  Mask cleanup — neck, stand, holes, components, morph")
    print(f"  Step 4:  Center + export — white bg, 2000px min, PNG")
    print()

    result = background_removal_service.create_perfect_input_for_fashn(
        image_bytes=original_bytes,
        input_type=input_type,
        tier=tier,
        fabric=fabric,
    )

    output_path = f"perfect_input_{input_type}_{tier}_{fabric}.png"
    with open(output_path, "wb") as f:
        f.write(result)

    result_img = Image.open(io.BytesIO(result))

    print(f"\n{'='*60}")
    print(f"SUCCESS!")
    print(f"Input:  {original_img.size[0]}x{original_img.size[1]} px - {len(original_bytes)/1024:.1f} KB")
    print(f"Output: {result_img.size[0]}x{result_img.size[1]} px - {len(result)/1024:.1f} KB")
    print(f"File:   {output_path}")
    print(f"\nOpen '{output_path}' - yeh FASHN AI ko jaayegi")
    print(f"Embroidery clarity check karo original se compare karke")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpeg"
    input_type = sys.argv[2] if len(sys.argv) > 2 else "mannequin"
    tier       = sys.argv[3] if len(sys.argv) > 3 else "professional"
    fabric     = sys.argv[4] if len(sys.argv) > 4 else "cotton"
    test_perfect_input(image_path, input_type, tier, fabric)
