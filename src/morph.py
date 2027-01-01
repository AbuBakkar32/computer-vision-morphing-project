"""
Author: Abu Bakkar Siddikk
Date: 2027-01-01

Description: Landmark based face morphing with Delaunay warp and alpha blending.

Simple idea: move both faces to a shared face shape (the weighted average
of the two landmark sets), then blend the two warped images.
alpha = 0 gives person A, alpha = 1 gives person B, alpha = 0.5 is half
and half. The landmark sets normally come from MediaPipe Face Mesh with
468 points, so the triangle net follows the eyes, nose, mouth and jaw.
"""

#import packages and file
import cv2
import numpy as np
from scipy.spatial import Delaunay

# Image Border methods
def _with_corners(pts, w, h):
    """Add image border points so the triangles cover the whole image."""
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1],
                        [w // 2, 0], [w // 2, h - 1], [0, h // 2], [w - 1, h // 2]],
                       dtype=np.float64)
    return np.vstack([pts, corners])

# Warping methods
def _warp_triangle(img, dst, src_tri, dst_tri):
    """Warp one triangle of img into dst with an affine transform."""
    r1 = cv2.boundingRect(np.float32([src_tri]))
    r2 = cv2.boundingRect(np.float32([dst_tri]))
    if r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0:
        return
    # Clip the destination rectangle to the image to stay in bounds.
    x0, y0 = max(r2[0], 0), max(r2[1], 0)
    x1 = min(r2[0] + r2[2], dst.shape[1])
    y1 = min(r2[1] + r2[3], dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    src_crop = img[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
    if src_crop.size == 0:
        return
    src_pts = np.float32([[p[0] - r1[0], p[1] - r1[1]] for p in src_tri])
    dst_pts = np.float32([[p[0] - r2[0], p[1] - r2[1]] for p in dst_tri])
    mat = cv2.getAffineTransform(src_pts, dst_pts)
    warped = cv2.warpAffine(src_crop, mat, (r2[2], r2[3]), None,
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(dst_pts), (1.0, 1.0, 1.0), cv2.LINE_AA)
    sub_warped = warped[y0 - r2[1]:y1 - r2[1], x0 - r2[0]:x1 - r2[0]]
    sub_mask = mask[y0 - r2[1]:y1 - r2[1], x0 - r2[0]:x1 - r2[0]]
    roi = dst[y0:y1, x0:x1]
    dst[y0:y1, x0:x1] = roi * (1 - sub_mask) + sub_warped * sub_mask

# warps a whole face image
def warp_to_shape(img, src_pts, dst_pts):
    """Warp a whole face image from src_pts shape to dst_pts shape."""
    h, w = img.shape[:2]
    src_all = _with_corners(np.asarray(src_pts, dtype=np.float64), w, h)
    dst_all = _with_corners(np.asarray(dst_pts, dtype=np.float64), w, h)
    tri = Delaunay(dst_all)
    out = np.zeros_like(img, dtype=np.float32)
    src_f = img.astype(np.float32)
    for simplex in tri.simplices:
        _warp_triangle(src_f, out, src_all[simplex], dst_all[simplex])
    return out

# alpha based morphing with 2 images
def morph_faces(img_a, pts_a, img_b, pts_b, alpha=0.5):
    """Return (morph image uint8, morph landmarks). alpha weights person B."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    pts_a = np.asarray(pts_a, dtype=np.float64)
    pts_b = np.asarray(pts_b, dtype=np.float64)
    if pts_a.shape != pts_b.shape:
        raise ValueError("Both landmark sets must have the same shape")
    pts_m = (1 - alpha) * pts_a + alpha * pts_b
    warped_a = warp_to_shape(img_a, pts_a, pts_m)
    warped_b = warp_to_shape(img_b, pts_b, pts_m)
    morph = (1 - alpha) * warped_a + alpha * warped_b
    return np.clip(morph, 0, 255).astype(np.uint8), pts_m

# JPEG methods and save file
def jpeg_roundtrip(img, quality=90):
    """Save and reload as JPEG in memory, to mimic a document photo."""
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)
