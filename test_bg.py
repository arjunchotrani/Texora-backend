"""
Texora Background Removal Test Script
Run this to visually test if rembg is working correctly.
"""
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load .env file
from dotenv import load_dotenv
load_dotenv()

from services.background_removal import background_removal_service
from PIL import Image
import io

def test_background_removal(image_path: str):
    print(f"\n{'='*50}")
    print(f"Texora — Background Removal Test")
    print(f"{'='*50}")

    # Check if file exists
    if not os.path.exists(image_path):
        print(f"ERROR: File not found — {image_path}")
        print(f"Please put a garment image in this folder named 'test.jpg'")
        return

    # Read image
    print(f"Input image: {image_path}")
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    print(f"Input size: {len(image_bytes) / 1024:.1f} KB")

    # Check input image dimensions
    input_img = Image.open(io.BytesIO(image_bytes))
    print(f"Input dimensions: {input_img.size[0]}x{input_img.size[1]} px")
    print(f"Input mode: {input_img.mode}")

    # Run background removal
    print(f"\nRunning background removal...")
    print(f"This may take 10-30 seconds on first run (model loading)...")

    result_bytes = background_removal_service.remove_background(image_bytes)

    # Save result
    output_path = "result_no_bg.png"
    with open(output_path, "wb") as f:
        f.write(result_bytes)

    # Check output
    output_img = Image.open(io.BytesIO(result_bytes))
    print(f"\nSUCCESS!")
    print(f"Output image: {output_path}")
    print(f"Output size: {len(result_bytes) / 1024:.1f} KB")
    print(f"Output dimensions: {output_img.size[0]}x{output_img.size[1]} px")
    print(f"Output mode: {output_img.mode} (RGBA = transparent background)")
    print(f"\nOpen 'result_no_bg.png' to see the result!")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    # Default image path
    image_path = "test.jpg"

    # Allow custom path via command line
    if len(sys.argv) > 1:
        image_path = sys.argv[1]

    test_background_removal(image_path)
