"""Garment preprocessing pipeline — FASHN AI input generation.

Philosophy: Preserve everything. Remove only distractions.

The processed image must look as close as possible to the original seller
image. The only differences allowed are:
  - background removed (transparent → composited on white)
  - stand / wheels removed
  - mannequin body removed

NOTHING ELSE IS CHANGED.

No sharpening. No color changes. No saturation. No morphological shape changes.
No alpha feathering. No enhancement of any kind.

Pipeline (minimal):
  1. Resolution gate      -- upscale only if < 600x800
  2. ISNet segmentation   -- RGBA transparent PNG
  3. Mask cleanup         -- hole fill + noise removal (alpha only, no RGB touch)
  4. Stand removal        -- transparent-pixel aware, very conservative
  5. Center + export      -- bounding box, white bg, 2000px, PNG
"""

from __future__ import annotations

import os
import cv2
import numpy as np
from dataclasses import dataclass, field
from io import BytesIO
from typing import cast

from PIL import Image
from rembg import new_session, remove
from utils.logger import logger

_DEBUG_MASKS = os.getenv("DEBUG_MASKS", "false").lower() == "true"


# -- ISNet session -- lazy singleton ------------------------------------------

_isnet_session = None


def _get_isnet_session():
    global _isnet_session
    if _isnet_session is None:
        logger.info("Loading ISNet-general-use ...")
        _isnet_session = new_session("isnet-general-use")
        logger.info("ISNet-general-use loaded")
    return _isnet_session


# -- Validation report --------------------------------------------------------

@dataclass
class ValidationReport:
    width: int
    height: int
    blur_score: float
    mean_luminance: float
    exposure_ok: bool
    resolution_ok: bool
    warnings: list[str] = field(default_factory=list)


def _get_row_segments(alpha_row: np.ndarray, thresh: int = 10) -> list[tuple[int, int]]:
    """Find start and end x-coordinates for active segments in a row."""
    active = (alpha_row > thresh).astype(np.uint8)
    # Find transitions
    diff = np.diff(np.insert(np.append(active, 0), 0, 0))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts, ends))


def _check_connectivity(binary_mask: np.ndarray, y_top: int, y_bottom: int, center_x: int) -> bool:
    """Verify if the garment remains one continuous component from top to bottom."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return False
        
    h_garment = y_bottom - y_top
    if h_garment <= 0:
        return True

    probes = []
    # Place probe points along the vertical center axis of the garment
    for frac in [0.15, 0.3, 0.45, 0.6, 0.7]:
        py = int(y_top + h_garment * frac)
        if 0 <= py < binary_mask.shape[0]:
            row = binary_mask[py, :]
            active_indices = np.where(row > 0)[0]
            if len(active_indices) > 0:
                px = active_indices[np.argmin(np.abs(active_indices - center_x))]
                probes.append((px, py))
            
    if len(probes) < 2:
        return True
        
    first_label = labels[probes[0][1], probes[0][0]]
    for px, py in probes[1:]:
        lbl = labels[py, px]
        if lbl != first_label:
            logger.warning(f"Connectivity safeguard: probe at (x={px}, y={py}) has label {lbl}, expected {first_label}")
            return False
            
    return True


# -- Service ------------------------------------------------------------------

class BackgroundRemovalService:
    """Garment preprocessing for FASHN AI -- preservation only, zero enhancement."""

    # -- Step 0: Validate -----------------------------------------------------

    def validate_image(self, image_bytes: bytes) -> ValidationReport:
        """Warn on blur / exposure / resolution. Never raises, never blocks."""
        try:
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            w, h = img.size
            gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            lum = float(gray.mean())
            warns: list[str] = []
            if blur < 50:
                warns.append(f"Possibly blurry (Laplacian={blur:.1f})")
            if not (40 < lum < 220):
                warns.append(f"Exposure issue (luminance={lum:.1f})")
            if w < 600 or h < 800:
                warns.append(f"Low resolution ({w}x{h})")
            for m in warns:
                logger.warning(f"Validation: {m}")
            return ValidationReport(
                width=w, height=h, blur_score=blur, mean_luminance=lum,
                exposure_ok=(40 < lum < 220), resolution_ok=(w >= 600 and h >= 800),
                warnings=warns,
            )
        except Exception as e:
            logger.warning(f"Validation error: {e}")
            return ValidationReport(0, 0, 0.0, 128.0, True, True, [str(e)])

    # -- Step 1: Resolution gate ----------------------------------------------

    def check_and_enforce_resolution(self, image_bytes: bytes) -> bytes:
        """2x upscale ONLY if image is very small (< 600x800). No other changes."""
        try:
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            w, h = img.size
            if w < 600 or h < 800:
                img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
                logger.info(f"Resolution enforced: {w}x{h} -> {w*2}x{h*2}")
            else:
                logger.info(f"Resolution OK: {w}x{h}")
            buf = BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            logger.warning(f"Resolution check failed: {e}")
            return image_bytes

    # -- Step 2: Segmentation -------------------------------------------------

    def segment_garment(self, image_bytes: bytes) -> bytes:
        """Remove background with ISNet-general-use -> RGBA transparent PNG.

        Output: RGBA PNG. White background is added ONLY in the export step.
        Ghost mannequin effect is natural: neckline hole (transparent) composites
        to white on the white background. No extra ghost mannequin code needed.
        """
        try:
            session = _get_isnet_session()
            result = cast(bytes, remove(image_bytes, session=session))
            img = Image.open(BytesIO(result))
            if img.mode != "RGBA":
                img = img.convert("RGBA")
            buf = BytesIO()
            img.save(buf, format="PNG")
            logger.info("Segmentation: ISNet-general-use complete")
            return buf.getvalue()
        except Exception as e:
            logger.warning(f"ISNet failed -- u2net fallback: {e}")
            return self._segment_u2net(image_bytes)

    def _segment_u2net(self, image_bytes: bytes) -> bytes:
        """u2net fallback."""
        result = cast(bytes, remove(image_bytes))
        img = Image.open(BytesIO(result))
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        buf = BytesIO()
        img.save(buf, format="PNG")
        logger.info("Segmentation: u2net fallback complete")
        return buf.getvalue()

    # -- Step 3: Mask cleanup -------------------------------------------------

    def cleanup_mask(self, rgba_bytes: bytes) -> bytes:
        """Production-safe, color-agnostic mask cleanup.
        
        Performs:
          1. Neck mannequin removal via Edge-Guided Color Homogeneity Flood Fill (confined to foreground, guided by Canny).
          2. Stand disconnection via Spatial Full-Horizontal Cutting.
          3. Hole Filling (alpha channel only).
          4. Connected Components Filtering keeping top 2 largest components.
          5. Morphological Closing (5x5) and Opening (3x3).
          
        Saves visual-debug masks of each stage to the local workspace directory.
        """
        try:
            img = Image.open(BytesIO(rgba_bytes)).convert("RGBA")
            img_np = np.array(img)
            rgb = img_np[:, :, :3]
            alpha = img_np[:, :, 3].copy()
            h, w = alpha.shape

            if _DEBUG_MASKS:
                cv2.imwrite("debug_0_raw_alpha.png", alpha)
                logger.info("Saved visual debug stage 0: debug_0_raw_alpha.png")

            # -- 1. Neck Mannequin Removal --
            opaque_y, opaque_x = np.where(alpha > 10)
            if len(opaque_y) > 0:
                y0 = int(opaque_y.min())
                top_row_x = opaque_x[opaque_y == y0]
                x_start = int(np.mean(top_row_x))
                y_start = y0

                # Generate Canny edge map
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                edges = cv2.Canny(blurred, 30, 80)

                # Construct edge-barrier mask (h+2, w+2)
                ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
                # Background barrier (prevent flood fill from escaping into transparent areas)
                ff_mask[1:h+1, 1:w+1] = (alpha <= 10).astype(np.uint8)
                # Canny edge barriers
                ff_mask[1:h+1, 1:w+1] |= (edges > 0).astype(np.uint8)

                # Clear barrier in a 15x15 neighborhood around the start point
                ny0 = max(0, y_start - 7)
                ny1 = min(h, y_start + 8)
                nx0 = max(0, x_start - 7)
                nx1 = min(w, x_start + 8)
                ff_mask[ny0+1:ny1+1, nx0+1:nx1+1] = 0

                # Color flood fill
                cv2.floodFill(
                    rgb.copy(),
                    ff_mask,
                    (x_start, y_start),
                    (255, 255, 255),
                    loDiff=(12, 12, 12),
                    upDiff=(12, 12, 12),
                    flags=4 | cv2.FLOODFILL_MASK_ONLY
                )

                # Apply neck mask limited to top 22% of garment height
                filled_neck = ff_mask[1:h+1, 1:w+1] == 1
                gh = opaque_y.max() - y0 + 1
                limit_y = y0 + int(gh * 0.22)
                filled_neck[limit_y:, :] = False
                alpha[filled_neck] = 0
                logger.info(f"Mask: removed mannequin neck ({np.sum(filled_neck)} pixels)")

            if _DEBUG_MASKS:
                cv2.imwrite("debug_1_neck_removed.png", alpha)
                logger.info("Saved visual debug stage 1: debug_1_neck_removed.png")

            # -- 2. Stand Disconnection via Bottom-Up Tracing & Safeguard --
            # Initialize stand removal mask (visualize separately)
            stand_removal_mask = np.zeros_like(alpha)

            # Find the bottom-most active row of the mask after neck removal
            _, binary_neck = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
            opaque_y, _ = np.where(binary_neck > 0)
            
            if len(opaque_y) > 0:
                y_bottom = int(opaque_y.max())
                y_limit = int(h * 0.4)  # do not trace stand into upper 40% of image

                # Scan from bottom upwards to find the narrow centered stand column
                y_stand_start = None
                start_seg = None

                for y in range(y_bottom, y_limit, -1):
                    row_segs = _get_row_segments(binary_neck[y], thresh=10)
                    best_seg = None
                    min_dist = w
                    for seg in row_segs:
                        seg_w = seg[1] - seg[0] + 1
                        seg_c = (seg[0] + seg[1]) // 2
                        dist = abs(seg_c - w // 2)
                        if dist < min_dist:
                            min_dist = dist
                            best_seg = seg
                    
                    if best_seg is not None:
                        seg_w = best_seg[1] - best_seg[0] + 1
                        seg_c = (best_seg[0] + best_seg[1]) // 2
                        # Stand column is typically narrow (4px to 12% width) and centered within 15% range
                        if 4 <= seg_w <= int(w * 0.12) and abs(seg_c - w // 2) < int(w * 0.15):
                            y_stand_start = y
                            start_seg = best_seg
                            break

                if y_stand_start is not None and start_seg is not None:
                    logger.info(f"Stand column detected starting at row {y_stand_start} with segment {start_seg}")
                    
                    # 1. Trace upwards from y_stand_start to y_limit
                    curr_seg = start_seg
                    curr_xc = (start_seg[0] + start_seg[1]) // 2
                    stand_removal_mask[y_stand_start, start_seg[0]:start_seg[1]+1] = 255
                    
                    for y in range(y_stand_start - 1, y_limit, -1):
                        row_segs = _get_row_segments(binary_neck[y], thresh=10)
                        best_seg = None
                        min_dist = w
                        for seg in row_segs:
                            seg_c = (seg[0] + seg[1]) // 2
                            overlap = max(0, min(curr_seg[1], seg[1]) - max(curr_seg[0], seg[0]) + 1)
                            dist = abs(seg_c - curr_xc)
                            
                            # Connects if overlaps or is within 5% width distance
                            if overlap > 0 or dist < int(w * 0.05):
                                if dist < min_dist:
                                    min_dist = dist
                                    best_seg = seg
                        
                        if best_seg is None:
                            break
                            
                        seg_w = best_seg[1] - best_seg[0] + 1
                        start_w = start_seg[1] - start_seg[0] + 1
                        
                        # Stop tracing if width exceeds 15% of image width OR jumps suddenly (garment hemline)
                        if seg_w > int(w * 0.15) or seg_w > start_w * 2.5:
                            logger.info(f"Stand tracing stopped: garment hemline detected at row {y} (width={seg_w})")
                            break
                            
                        stand_removal_mask[y, best_seg[0]:best_seg[1]+1] = 255
                        curr_seg = best_seg
                        curr_xc = (best_seg[0] + best_seg[1]) // 2

                    # 2. Trace downwards from y_stand_start + 1 to y_bottom to capture wheels/base
                    curr_seg = start_seg
                    curr_xc = (start_seg[0] + start_seg[1]) // 2
                    for y in range(y_stand_start + 1, y_bottom + 1):
                        row_segs = _get_row_segments(binary_neck[y], thresh=10)
                        best_seg = None
                        min_dist = w
                        for seg in row_segs:
                            seg_c = (seg[0] + seg[1]) // 2
                            overlap = max(0, min(curr_seg[1], seg[1]) - max(curr_seg[0], seg[0]) + 1)
                            dist = abs(seg_c - curr_xc)
                            if overlap > 0 or dist < int(w * 0.08):
                                if dist < min_dist:
                                    min_dist = dist
                                    best_seg = seg
                        if best_seg is None:
                            break
                        stand_removal_mask[y, best_seg[0]:best_seg[1]+1] = 255
                        curr_seg = best_seg
                        curr_xc = (best_seg[0] + best_seg[1]) // 2

                    # Apply safeguard: verify that the garment remains connected
                    candidate_alpha = alpha.copy()
                    candidate_alpha[stand_removal_mask > 0] = 0
                    
                    _, candidate_binary = cv2.threshold(candidate_alpha, 10, 255, cv2.THRESH_BINARY)
                    opaque_y_before, _ = np.where(binary_neck > 0)
                    y_top = int(opaque_y_before.min())
                    
                    if _check_connectivity(candidate_binary, y_top, y_stand_start, w // 2):
                        logger.info("Connectivity safeguard passed. Applying stand removal.")
                        alpha = candidate_alpha
                    else:
                        logger.warning("Connectivity safeguard FAILED! Aborting stand removal to prevent split.")
                else:
                    logger.info("No centered narrow stand column detected to remove.")

            if _DEBUG_MASKS:
                cv2.imwrite("debug_2_stand_removal_mask.png", stand_removal_mask)
                logger.info("Saved visual debug stage 2 (stand-removal mask): debug_2_stand_removal_mask.png")
                cv2.imwrite("debug_3_post_stand_removal.png", alpha)
                logger.info("Saved visual debug stage 3 (post-stand-removal mask): debug_3_post_stand_removal.png")

            # -- 3. Hole Filling --
            _, binary = cv2.threshold(alpha, 5, 255, cv2.THRESH_BINARY)
            flood = binary.copy()
            flood_scratch = np.zeros((h + 2, w + 2), dtype=np.uint8)
            for cx_pt, cy_pt in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
                if flood[cy_pt, cx_pt] == 0:
                    cv2.floodFill(flood, flood_scratch, (cx_pt, cy_pt), 128)
            binary[flood == 0] = 255

            # -- 4. Connected Components Filtering --
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            
            if _DEBUG_MASKS:
                cc_viz = np.zeros((h, w, 3), dtype=np.uint8)
                for lbl in range(1, num_labels):
                    color = np.random.randint(60, 255, size=3).tolist()
                    cc_viz[labels == lbl] = color
                cv2.imwrite("debug_cc_labels.png", cc_viz)
                logger.info("Saved visual debug CC labels: debug_cc_labels.png")

            if num_labels > 2:
                components = []
                for lbl in range(1, num_labels):
                    area = stats[lbl, cv2.CC_STAT_AREA]
                    components.append((area, lbl))
                components.sort(reverse=True, key=lambda x: x[0])

                # Keep top 2 largest components (garment + dupatta) if >= 5000px
                kept_mask = np.zeros_like(binary)
                for idx, (area, lbl) in enumerate(components):
                    if idx == 0 or (idx == 1 and area >= 5000):
                        kept_mask[labels == lbl] = 255
                binary = kept_mask
                logger.info(f"Mask: kept top components, discarded detached stand/wheels/clutter")

            if _DEBUG_MASKS:
                cv2.imwrite("debug_4_components_filtered.png", binary)
                logger.info("Saved visual debug stage 4: debug_4_components_filtered.png")

            # -- 5. Morphological Refinement --
            kernel_close = np.ones((5, 5), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)
            kernel_open = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

            if _DEBUG_MASKS:
                cv2.imwrite("debug_5_final_mask.png", binary)
                logger.info("Saved visual debug stage 5: debug_5_final_mask.png")

            # Apply final mask (RGB untouched)
            img_np[:, :, 3] = binary
            out = Image.fromarray(img_np, "RGBA")
            buf = BytesIO()
            out.save(buf, format="PNG")
            logger.info("Mask cleanup complete")
            return buf.getvalue()

        except Exception as e:
            logger.warning(f"Mask cleanup failed -- using original: {e}")
            return rgba_bytes

    # -- Step 4: Stand removal ------------------------------------------------

    def remove_stand(self, rgba_bytes: bytes) -> bytes:
        """Mannequin stand removal.
        
        Note: Fully handled via center-column cutting and component filtering in cleanup_mask.
        Kept as a simple pass-through no-op for backward compatibility.
        """
        return rgba_bytes

    # -- Step 5: Center + Export ----------------------------------------------

    def center_and_export(
        self,
        rgba_bytes: bytes,
        min_long_side: int = 2000,
        padding_fraction: float = 0.05,
    ) -> bytes:
        """Bounding box -> center -> white bg composite -> PNG export.

        No sharpening. No color changes. No enhancement.
        """
        try:
            img = Image.open(BytesIO(rgba_bytes)).convert("RGBA")
            img_np = np.array(img)
            alpha = img_np[:, :, 3]

            rows = np.any(alpha > 10, axis=1)
            cols = np.any(alpha > 10, axis=0)

            if not np.any(rows) or not np.any(cols):
                logger.warning("Center: no content -- exporting as-is")
                return self._white_export(img, min_long_side)

            r0, r1 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
            c0, c1 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
            ch, cw = r1 - r0 + 1, c1 - c0 + 1

            pv = max(20, int(ch * padding_fraction))
            ph = max(20, int(cw * padding_fraction))

            canvas = np.zeros((ch + pv * 2, cw + ph * 2, 4), dtype=np.uint8)
            canvas[pv:pv + ch, ph:ph + cw, :] = img_np[r0:r1 + 1, c0:c1 + 1, :]

            logger.info(
                f"Center: crop={cw}x{ch}, "
                f"canvas={cw + ph*2}x{ch + pv*2}, "
                f"padding={ph}x{pv}"
            )
            return self._white_export(Image.fromarray(canvas, "RGBA"), min_long_side)

        except Exception as e:
            logger.warning(f"Center failed -- exporting as-is: {e}")
            return self._white_export(
                Image.open(BytesIO(rgba_bytes)).convert("RGBA"), min_long_side
            )

    def _white_export(self, rgba_img: Image.Image, min_long_side: int) -> bytes:
        """Composite RGBA on white, upscale if needed, save PNG."""
        w, h = rgba_img.size
        bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        bg.paste(rgba_img, mask=rgba_img.split()[3])
        rgb = bg.convert("RGB")

        long_side = max(rgb.width, rgb.height)
        if long_side < min_long_side:
            scale = min_long_side / long_side
            nw, nh = int(rgb.width * scale), int(rgb.height * scale)
            rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            logger.info(f"Export: upscaled {w}x{h} -> {nw}x{nh}")
        else:
            logger.info(f"Export: {rgb.width}x{rgb.height} (no upscale needed)")

        buf = BytesIO()
        rgb.save(buf, format="PNG")
        logger.info("Export: PNG complete -- white background")
        return buf.getvalue()

    # -- Main pipeline --------------------------------------------------------

    def create_perfect_input_for_fashn(
        self,
        image_bytes: bytes,
        input_type: str = "mannequin",
        tier: str = "commerce",
        fabric: str = "cotton",
    ) -> bytes:
        """Full pipeline: seller image -> FASHN AI ready PNG.

        input_type / tier / fabric accepted for API compatibility.
        Not used for enhancement -- all inputs get identical preservation-only
        processing.
        """
        logger.info(f"Pipeline: type={input_type} tier={tier} fabric={fabric}")

        try:
            report = self.validate_image(image_bytes)
            if report.warnings:
                logger.warning(f"Input warnings: {report.warnings}")

            current = self.check_and_enforce_resolution(image_bytes)
            logger.info("Step 1/4: Resolution OK")

            current = self.segment_garment(current)
            logger.info("Step 2/4: Segmented (RGBA)")

            current = self.cleanup_mask(current)
            logger.info("Step 3/4: Mask cleaned")

            current = self.remove_stand(current)
            current = self.center_and_export(current, min_long_side=2000)
            logger.info("Step 4/4: Exported")

            return current

        except Exception as e:
            logger.error(f"Pipeline failed: {e} -- basic fallback")
            try:
                seg = self.segment_garment(image_bytes)
                return self.center_and_export(seg, min_long_side=2000)
            except Exception as e2:
                logger.error(f"Fallback failed: {e2}")
                raise

    # -- Compatibility aliases -------------------------------------------------

    def remove_background(self, image_bytes: bytes) -> bytes:
        """Alias -> segment_garment (RGBA transparent PNG)."""
        return self.segment_garment(image_bytes)

    def clean_garment_for_tryon(self, image_bytes: bytes) -> bytes:
        """Alias -> full pipeline (mannequin defaults)."""
        return self.create_perfect_input_for_fashn(image_bytes)


background_removal_service = BackgroundRemovalService()
