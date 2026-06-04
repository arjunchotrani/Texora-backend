import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove
import io

def test_visual_debug():
    session = new_session("isnet-general-use")
    name = "test.jpeg"
    print(f"Reading {name}...")
    with open(name, "rb") as f:
        img_bytes = f.read()
        
    # 1. Raw Segmentation
    res_bytes = remove(img_bytes, session=session)
    img_seg = Image.open(io.BytesIO(res_bytes)).convert("RGBA")
    img_np = np.array(img_seg)
    rgb = img_np[:, :, :3]
    alpha = img_np[:, :, 3].copy()
    h, w = alpha.shape
    
    cv2.imwrite("debug_0_raw_alpha.png", alpha)
    print("Saved debug_0_raw_alpha.png")
    
    # 2. Neck Mannequin Removal (with background barrier)
    opaque_y, opaque_x = np.where(alpha > 10)
    if len(opaque_y) > 0:
        y0 = int(opaque_y.min())
        top_row_x = opaque_x[opaque_y == y0]
        x_start = int(np.mean(top_row_x))
        y_start = y0
        
        # Canny edges
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 80)
        
        # Barrier mask (h+2, w+2)
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        # Background barrier
        ff_mask[1:h+1, 1:w+1] = (alpha <= 10).astype(np.uint8)
        # Canny edge barrier
        ff_mask[1:h+1, 1:w+1] |= (edges > 0).astype(np.uint8)
        
        # Clear neighborhood around starting point
        ny0 = max(0, y_start - 7)
        ny1 = min(h, y_start + 8)
        nx0 = max(0, x_start - 7)
        nx1 = min(w, x_start + 8)
        ff_mask[ny0+1:ny1+1, nx0+1:nx1+1] = 0
        
        # Flood fill
        cv2.floodFill(
            rgb.copy(),
            ff_mask,
            (x_start, y_start),
            (255, 255, 255),
            loDiff=(12, 12, 12),
            upDiff=(12, 12, 12),
            flags=4 | cv2.FLOODFILL_MASK_ONLY
        )
        
        filled_neck = ff_mask[1:h+1, 1:w+1] == 1
        gh = opaque_y.max() - y0 + 1
        limit_y = y0 + int(gh * 0.22)
        filled_neck[limit_y:, :] = False
        
        alpha[filled_neck] = 0
        print(f"Removed mannequin neck: {np.sum(filled_neck)} pixels")
        
    cv2.imwrite("debug_1_neck_removed.png", alpha)
    print("Saved debug_1_neck_removed.png")
    
    # 3. Stand Disconnection (Full horizontal cut for 100% reliability)
    y_start_cut = int(h * 0.75)
    y_end_cut = int(h * 0.80)
    
    _, binary_temp = cv2.threshold(alpha, 5, 255, cv2.THRESH_BINARY)
    cut_y = y_start_cut
    
    # We scan center 16% width as reference to find where the stand column is
    cx = w // 2
    cut_w = int(w * 0.08)
    x_left = cx - cut_w
    x_right = cx + cut_w
    
    for y in range(y_start_cut, y_end_cut):
        row = binary_temp[y, x_left:x_right]
        opaque_w = np.sum(row > 0)
        if 5 < opaque_w < int(w * 0.12):
            cut_y = y
            break
            
    # Apply full horizontal cut at row cut_y (making it 100% disconnected!)
    alpha[cut_y:cut_y + 15, :] = 0
    print(f"Applied full horizontal stand column cut at row {cut_y}")
    
    cv2.imwrite("debug_2_stand_cut.png", alpha)
    print("Saved debug_2_stand_cut.png")
    
    # 4. Connected Components Filter
    _, binary = cv2.threshold(alpha, 5, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    
    # Create CC visualization color image
    cc_viz = np.zeros((h, w, 3), dtype=np.uint8)
    for lbl in range(1, num_labels):
        color = np.random.randint(50, 255, size=3).tolist()
        cc_viz[labels == lbl] = color
    cv2.imwrite("debug_cc_labels.png", cc_viz)
    print("Saved debug_cc_labels.png")
    
    if num_labels > 2:
        components = []
        for lbl in range(1, num_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            components.append((area, lbl))
        components.sort(reverse=True, key=lambda x: x[0])
        
        kept_mask = np.zeros_like(binary)
        for idx, (area, lbl) in enumerate(components):
            if idx == 0 or (idx == 1 and area >= 5000):
                kept_mask[labels == lbl] = 255
        binary = kept_mask
        
    cv2.imwrite("debug_3_components_filtered.png", binary)
    print("Saved debug_3_components_filtered.png")
    
    # 5. Morphology & Final
    kernel_close = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    kernel_open = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)
    
    cv2.imwrite("debug_4_final_mask.png", binary)
    print("Saved debug_4_final_mask.png")

if __name__ == "__main__":
    test_visual_debug()
