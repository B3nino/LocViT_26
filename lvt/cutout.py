"""Offline object cutout, freehand keep-draw, and background erasing utilities.

Works locally with Pillow + NumPy (no network calls or hidden model downloads)
and automatically leverages OpenCV GrabCut when cv2 is available.
"""
from __future__ import annotations
from collections import deque
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FILL_MODES = {
    "gray": ("Neutral gray (YOLO)", (114, 114, 114)),
    "white": ("White", (255, 255, 255)),
    "black": ("Black", (0, 0, 0)),
    "blur": ("Soft blur", None),
}


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Fast vectorized sRGB [0..255] to approximate CIE Lab."""
    arr = rgb.astype(np.float32) / 255.0
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = linear[..., 0] * 0.4124564 + linear[..., 1] * 0.3575761 + linear[..., 2] * 0.1804375
    y = linear[..., 0] * 0.2126729 + linear[..., 1] * 0.7151522 + linear[..., 2] * 0.0721750
    z = linear[..., 0] * 0.0193339 + linear[..., 1] * 0.1191920 + linear[..., 2] * 0.9503041
    x /= 0.95047
    z /= 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _sobel_edges(gray: np.ndarray) -> np.ndarray:
    """3x3 Sobel gradient magnitude normalized to [0..1]."""
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    peak = float(np.percentile(mag, 99)) if mag.size else 1.0
    return np.clip(mag / max(peak, 1e-5), 0.0, 1.0)


def _connected_from_seeds(candidate: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    """Return boolean mask of connected pixels in `candidate` reachable from `seeds`."""
    h, w = candidate.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        sx = max(0, min(w - 1, sx))
        sy = max(0, min(h - 1, sy))
        if not visited[sy, sx]:
            visited[sy, sx] = True
            queue.append((sx, sy))
    cand_list = candidate.tolist()
    vis_list = visited.tolist()
    while queue:
        x, y = queue.popleft()
        if x > 0 and cand_list[y][x - 1] and not vis_list[y][x - 1]:
            vis_list[y][x - 1] = True
            queue.append((x - 1, y))
        if x + 1 < w and cand_list[y][x + 1] and not vis_list[y][x + 1]:
            vis_list[y][x + 1] = True
            queue.append((x + 1, y))
        if y > 0 and cand_list[y - 1][x] and not vis_list[y - 1][x]:
            vis_list[y - 1][x] = True
            queue.append((x, y - 1))
        if y + 1 < h and cand_list[y + 1][x] and not vis_list[y + 1][x]:
            vis_list[y + 1][x] = True
            queue.append((x, y + 1))
    return np.asarray(vis_list, dtype=bool)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes inside a binary mask using border flood-fill."""
    h, w = mask.shape
    inv = ~mask
    border_seeds: list[tuple[int, int]] = []
    for x in range(w):
        if inv[0, x]:
            border_seeds.append((x, 0))
        if inv[h - 1, x]:
            border_seeds.append((x, h - 1))
    for y in range(1, h - 1):
        if inv[y, 0]:
            border_seeds.append((0, y))
        if inv[y, w - 1]:
            border_seeds.append((w - 1, y))
    if not border_seeds:
        return np.ones_like(mask, dtype=bool)
    outside = _connected_from_seeds(inv, border_seeds)
    return ~outside


def _rdp(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(points) < 3:
        return points
    x1, y1 = points[0]
    x2, y2 = points[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.hypot(dx, dy)
    best_dist = -1.0
    best_idx = 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        if denom < 1e-9:
            dist = math.hypot(px - x1, py - y1)
        else:
            dist = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom
        if dist > best_dist:
            best_dist = dist
            best_idx = i
    if best_dist > epsilon:
        left = _rdp(points[: best_idx + 1], epsilon)
        right = _rdp(points[best_idx:], epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def _trace_outer_contour(mask_arr: np.ndarray) -> list[tuple[int, int]]:
    """Trace outer boundary of the largest foreground region via Moore-neighbor tracing."""
    h, w = mask_arr.shape
    ys, xs = np.nonzero(mask_arr)
    if ys.size == 0:
        return []
    # Start at topmost-leftmost foreground pixel
    start_y = int(ys[0])
    start_x = int(xs[0])
    # 8-connected clockwise neighbors starting from West
    dirs = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]
    contour = [(start_x, start_y)]
    cx, cy = start_x, start_y
    backtrack_idx = 0  # came from West (outside)
    max_steps = min(h * w * 2, 16000)
    for _ in range(max_steps):
        found = False
        for step in range(8):
            idx = (backtrack_idx + step) % 8
            nx, ny = cx + dirs[idx][0], cy + dirs[idx][1]
            if 0 <= nx < w and 0 <= ny < h and mask_arr[ny, nx]:
                cx, cy = nx, ny
                # Next backtrack starts from the neighbor we came from, rotated +1
                backtrack_idx = (idx + 5) % 8
                found = True
                break
        if not found:
            break
        if (cx, cy) == (start_x, start_y) and len(contour) > 2:
            break
        contour.append((cx, cy))
    return contour


def mask_to_bbox_and_polygon(mask: Image.Image, max_points: int = 80) -> tuple[list[float] | None, list[list[float]]]:
    """Extract normalized tight bounding box [x1, y1, x2, y2] and simplified normalized polygon."""
    w, h = mask.size
    binary = mask.convert("L").point(lambda v: 255 if v >= 128 else 0)
    bbox = binary.getbbox()
    if bbox is None:
        return None, []
    l, t, r, b = bbox
    xyxy = [
        max(0.0, min(1.0, l / w)),
        max(0.0, min(1.0, t / h)),
        max(0.0, min(1.0, r / w)),
        max(0.0, min(1.0, b / h)),
    ]
    if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
        return None, []
    # Trace contour on a compact working copy for speed
    scale = min(1.0, 256.0 / max(w, h))
    sw, sh = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
    small = binary.resize((sw, sh), Image.Resampling.NEAREST)
    arr = np.asarray(small) >= 128
    contour_px = _trace_outer_contour(arr)
    if len(contour_px) < 3:
        polygon = [[xyxy[0], xyxy[1]], [xyxy[2], xyxy[1]], [xyxy[2], xyxy[3]], [xyxy[0], xyxy[3]]]
        return xyxy, polygon
    norm_pts = [(x / sw, y / sh) for x, y in contour_px]
    eps = 0.004
    simplified = _rdp(norm_pts, eps)
    while len(simplified) > max_points and eps < 0.05:
        eps *= 1.4
        simplified = _rdp(norm_pts, eps)
    if len(simplified) < 3:
        simplified = [(xyxy[0], xyxy[1]), (xyxy[2], xyxy[1]), (xyxy[2], xyxy[3]), (xyxy[0], xyxy[3])]
    polygon = [[round(max(0.0, min(1.0, x)), 5), round(max(0.0, min(1.0, y)), 5)] for x, y in simplified]
    return xyxy, polygon


def auto_pick_mask(
    image: Image.Image,
    seed_xy: tuple[float, float],
    tolerance: float = 0.28,
    fg_strokes: list[tuple[float, float]] | None = None,
    bg_strokes: list[tuple[float, float]] | None = None,
    use_grabcut: bool = True,
) -> tuple[Image.Image, list[list[float]], list[float] | None]:
    """Automatically extract an object's shape from a clicked seed point (normalized 0..1).

    Uses edge-aware CIE Lab color region growing + hole filling, with optional
    OpenCV GrabCut refinement when cv2 is installed in the current environment.
    """
    orig_w, orig_h = image.size
    max_side = 360
    scale = min(1.0, max_side / max(orig_w, orig_h))
    sw, sh = max(16, int(round(orig_w * scale))), max(16, int(round(orig_h * scale)))
    small = image.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.uint8)
    lab = _rgb_to_lab(rgb)
    edges = _sobel_edges(lab[..., 0])

    sx = max(0, min(sw - 1, int(round(seed_xy[0] * (sw - 1)))))
    sy = max(0, min(sh - 1, int(round(seed_xy[1] * (sh - 1)))))

    # Sample local patch around seed and any positive refinement points
    seed_coords = [(sx, sy)]
    if fg_strokes:
        for px, py in fg_strokes:
            seed_coords.append((max(0, min(sw - 1, int(round(px * (sw - 1))))),
                                max(0, min(sh - 1, int(round(py * (sh - 1)))))))

    samples = []
    for x, y in seed_coords:
        patch = lab[max(0, y - 3) : min(sh, y + 4), max(0, x - 3) : min(sw, x + 4)]
        samples.append(patch.reshape(-1, 3))
    fg_samples = np.concatenate(samples, axis=0)
    fg_mean = fg_samples.mean(axis=0)
    fg_std = np.maximum(fg_samples.std(axis=0), 4.0)

    # Perceptual Lab distance weighted slightly by local variance
    diff = lab - fg_mean
    lab_dist = np.sqrt(
        (diff[..., 0] / max(1.0, fg_std[0] * 0.35 + 1.0)) ** 2 * 0.65
        + diff[..., 1] ** 2
        + diff[..., 2] ** 2
    )
    # Map tolerance [0.05..0.85] -> Lab distance threshold [8..85]
    tol = max(0.05, min(0.85, float(tolerance)))
    thresh = 6.0 + tol * 95.0
    edge_cost = edges * (22.0 * (1.0 - tol * 0.5))
    candidate = (lab_dist + edge_cost) <= thresh

    # Apply explicit foreground/background refinement strokes
    bg_mask = np.zeros((sh, sw), dtype=bool)
    if bg_strokes:
        bg_img = Image.new("L", (sw, sh), 0)
        draw = ImageDraw.Draw(bg_img)
        r = max(2, int(round(min(sw, sh) * 0.015)))
        for px, py in bg_strokes:
            bx = max(0, min(sw - 1, int(round(px * (sw - 1)))))
            by = max(0, min(sh - 1, int(round(py * (sh - 1)))))
            draw.ellipse((bx - r, by - r, bx + r, by + r), fill=255)
        bg_mask = np.asarray(bg_img) >= 128
        candidate &= ~bg_mask

    for x, y in seed_coords:
        candidate[max(0, y - 2) : min(sh, y + 3), max(0, x - 2) : min(sw, x + 3)] = True

    region = _connected_from_seeds(candidate, seed_coords)
    region = _fill_holes(region)
    if bg_mask.any():
        region &= ~bg_mask

    # Optional OpenCV GrabCut refinement when cv2 is present and region isn't trivial
    if use_grabcut and region.any() and not region.all():
        try:
            import cv2  # type: ignore

            gc_mask = np.where(region, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
            for x, y in seed_coords:
                gc_mask[max(0, y - 2) : min(sh, y + 3), max(0, x - 2) : min(sw, x + 3)] = cv2.GC_FGD
            if bg_mask.any():
                gc_mask[bg_mask] = cv2.GC_BGD
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(rgb, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
            refined = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
            if refined.any():
                region = _fill_holes(_connected_from_seeds(refined, seed_coords))
        except Exception:
            pass

    # Smooth edges slightly and upscale back to full image resolution
    mask_small = Image.fromarray((region.astype(np.uint8) * 255), mode="L")
    mask_small = mask_small.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    mask_full = mask_small.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    mask_full = mask_full.point(lambda v: 255 if v >= 128 else 0)
    xyxy, polygon = mask_to_bbox_and_polygon(mask_full)
    return mask_full, polygon, xyxy


def freehand_mask(
    image_size: tuple[int, int], points_norm: list[tuple[float, float]]
) -> tuple[Image.Image, list[list[float]], list[float] | None]:
    """Create a filled object mask from a user-drawn freehand contour (normalized 0..1)."""
    w, h = image_size
    mask = Image.new("L", (w, h), 0)
    if len(points_norm) < 3:
        return mask, [], None
    pts_px = [(max(0.0, min(1.0, x)) * (w - 1), max(0.0, min(1.0, y)) * (h - 1)) for x, y in points_norm]
    ImageDraw.Draw(mask).polygon(pts_px, fill=255)
    xyxy, polygon = mask_to_bbox_and_polygon(mask)
    return mask, polygon, xyxy


def paint_mask(
    mask: Image.Image, points_norm: list[tuple[float, float]], radius_px: int = 16, keep: bool = True
) -> tuple[Image.Image, list[list[float]], list[float] | None]:
    """Refine an existing mask by painting keep (255) or erase (0) brush strokes."""
    updated = mask.convert("L").copy()
    w, h = updated.size
    draw = ImageDraw.Draw(updated)
    fill = 255 if keep else 0
    r = max(2, int(radius_px))
    pts = [(max(0.0, min(1.0, x)) * (w - 1), max(0.0, min(1.0, y)) * (h - 1)) for x, y in points_norm]
    for i, (x, y) in enumerate(pts):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)
        if i > 0:
            draw.line([pts[i - 1], (x, y)], fill=fill, width=r * 2)
    xyxy, polygon = mask_to_bbox_and_polygon(updated)
    return updated, polygon, xyxy


def combine_masks(masks: list[Image.Image], size: tuple[int, int]) -> Image.Image:
    """Compute the pixelwise union (maximum) of multiple L-mode masks."""
    if not masks:
        return Image.new("L", size, 0)
    acc = np.zeros((size[1], size[0]), dtype=np.uint8)
    for m in masks:
        resized = m.convert("L").resize(size, Image.Resampling.NEAREST) if m.size != size else m.convert("L")
        acc = np.maximum(acc, np.asarray(resized, dtype=np.uint8))
    return Image.fromarray(acc, mode="L")


def apply_background_erase(
    original_rgb: Image.Image,
    union_mask: Image.Image,
    fill_mode: str = "gray",
    feather_px: int = 1,
) -> Image.Image:
    """Composite kept object(s) onto a clean background fill while leaving original untouched."""
    base = original_rgb.convert("RGB")
    mask = union_mask.convert("L")
    if mask.size != base.size:
        mask = mask.resize(base.size, Image.Resampling.BILINEAR)
    if feather_px > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px))
    mode = fill_mode if fill_mode in FILL_MODES else "gray"
    color = FILL_MODES[mode][1]
    if color is None:
        bg = base.filter(ImageFilter.GaussianBlur(radius=18))
    else:
        bg = Image.new("RGB", base.size, color)
    return Image.composite(base, bg, mask)
