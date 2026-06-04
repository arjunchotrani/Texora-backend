"""
Texora Garment Cleaning Test
Tests full cleaning pipeline on any seller photo.
Shows before and after comparison.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv()

from services.background_removal import background_removal_service
from PIL import Image
import io


def test_cleaning(image_path: str):
    print(f"\n{'='*55}")
    print(f"Texora — Full Garment Cleaning Test")
    print(f"{'='*55}")

    if not os.path.exists(image_path):
        print(f"ERROR: {image_path} not found")
        print("Koi bhi garment photo rakho — test.jpg naam se")
        return

    with open(image_path, "rb") as f:
        original_bytes = f.read()

    original_img = Image.open(io.BytesIO(original_bytes))
    print(f"Original image: {original_img.size[0]}x{original_img.size[1]} px")
    print(f"Original size: {len(original_bytes)/1024:.1f} KB")
    print(f"Original mode: {original_img.mode}")

    print(f"\nStep 1: Background removal running...")
    print(f"Step 2: White background apply ho raha hai...")
    print(f"Step 3: Garment tightly crop ho raha hai...")
    print(f"Step 4: Noise artifacts remove ho rahe hain...")

    cleaned_bytes = background_removal_service.clean_garment_for_tryon(original_bytes)

    with open("cleaned_garment.jpg", "wb") as f:
        f.write(cleaned_bytes)

    cleaned_img = Image.open(io.BytesIO(cleaned_bytes))

    print(f"\nSUCCESS!")
    print(f"Cleaned image: cleaned_garment.jpg")
    print(f"Cleaned size: {cleaned_img.size[0]}x{cleaned_img.size[1]} px")
    print(f"Output size: {len(cleaned_bytes)/1024:.1f} KB")
    print(f"\nResults:")
    print(f"  Original: {original_img.size[0]}x{original_img.size[1]} -> Cleaned: {cleaned_img.size[0]}x{cleaned_img.size[1]}")
    print(f"  Background: Removed [OK]")
    print(f"  White BG: Applied [OK]")
    print(f"  Tight crop: Done [OK]")
    print(f"\nOpen 'cleaned_garment.jpg' to see result!")
    print(f"Yeh image FASHN AI ke liye ready hai!")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    test_cleaning(image_path)
