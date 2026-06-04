import cv2
import numpy as np

# Load the saved raw alpha and neck removed mask
alpha = cv2.imread("debug_1_neck_removed.png", cv2.IMREAD_GRAYSCALE)
h, w = alpha.shape
print(f"Mask size: {w}x{h}")

def _get_row_segments(alpha_row, thresh=10):
    active = (alpha_row > thresh).astype(np.uint8)
    diff = np.diff(np.insert(np.append(active, 0), 0, 0))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts, ends))

opaque_y, _ = np.where(alpha > 0)
if len(opaque_y) > 0:
    y_bottom = int(opaque_y.max())
    y_limit = int(h * 0.4)
    print(f"y_bottom: {y_bottom}, y_limit: {y_limit}")
    
    # Let's print row segments for some rows to see what they look like
    for y in range(y_bottom, y_limit, -10):
        segs = _get_row_segments(alpha[y], thresh=10)
        # Find closest to center
        best_seg = None
        min_dist = w
        for seg in segs:
            seg_w = seg[1] - seg[0] + 1
            seg_c = (seg[0] + seg[1]) // 2
            dist = abs(seg_c - w // 2)
            if dist < min_dist:
                min_dist = dist
                best_seg = seg
        if best_seg is not None:
            seg_w = best_seg[1] - best_seg[0] + 1
            seg_c = (best_seg[0] + best_seg[1]) // 2
            print(f"Row {y:4d}: best_seg={best_seg}, width={seg_w:3d}, center={seg_c:4d}, dist_from_center={min_dist:3d}")
else:
    print("No opaque pixels found")
