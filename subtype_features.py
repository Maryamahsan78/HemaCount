"""
Scale-aware features for WBC sub-typing (Neutrophil / Lymphocyte / Monocyte / Eosinophil).

Works on an image that contains one main white blood cell. Every feature is a
ratio or fraction (not a raw pixel size) so it does not depend on the zoom of
the picture.

Used by:
  - subtype_eval.py   (measure + calibrate the rules on a labelled dataset)
  - hemacount.py      (classify the WBCs found in a full smear)
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max, graycomatrix, graycoprops
from skimage.measure import regionprops

FEATURE_NAMES = [
    "nuc_area_frac", "solidity", "solidity_filled", "eccentricity",
    "fragments", "lobes_dt", "hole_frac",
    "nuc_sat", "nuc_val", "nuc_val_std", "glcm_contrast", "glcm_homog",
    "cyto_frac", "cyto_sat", "cyto_hue", "cyto_rb", "cyto_gstd", "granule_frac",
    "hue_140_150", "hue_150_160", "hue_160_168",
]


def purple_nucleus(img_bgr, sat_min=60, hue=(105, 155)):
    """Binary mask of the purple-stained nucleus pixels."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m = ((h >= hue[0]) & (h <= hue[1]) & (s > sat_min) & (v > 40)).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    return m


def main_nucleus(mask, merge=7):
    """Join the lobes of one nucleus, keep the blob with the most nucleus pixels."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge, merge))
    n, lab = cv2.connectedComponents(cv2.dilate(mask, k))
    if n <= 1:
        return None
    best, best_area = None, 0
    for i in range(1, n):
        a = int(((lab == i) & (mask > 0)).sum())
        if a > best_area:
            best, best_area = i, a
    if best is None or best_area < 60:
        return None
    return ((lab == best) & (mask > 0)).astype(np.uint8)


def count_lobes_dt(mask, rel_thresh=0.35):
    """Distance-transform peaks, with thresholds relative to the nucleus size."""
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    mx = dt.max()
    if mx < 2:
        return 1
    dt = cv2.GaussianBlur(dt, (0, 0), max(mx * 0.12, 1.0))
    peaks = peak_local_max(dt, min_distance=max(int(mx * 0.7), 2),
                           threshold_abs=rel_thresh * dt.max(), labels=mask)
    return max(len(peaks), 1)


def wbc_features(img_bgr, frame_area=None):
    """
    Return a dict of features for the main WBC in the image, or None.

    frame_area: number of pixels of the full picture the cell came from. Leave it
    as None when img_bgr is the whole picture. When img_bgr is only a crop around
    one cell, pass the area of the full (same-scale) picture so that
    nuc_area_frac stays comparable.
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    valid = V > 30                                   # ignore black rotation borders
    n_valid = max(int(valid.sum()), 1) if frame_area is None else int(frame_area)

    nuc = main_nucleus(purple_nucleus(img_bgr))
    if nuc is None:
        return None

    filled = ndi.binary_fill_holes(nuc).astype(np.uint8)
    area = int(nuc.sum())
    props = regionprops(nuc)[0]
    props_f = regionprops(filled)[0]
    radius = max(np.sqrt(filled.sum() / np.pi), 3.0)

    # fragments: separate purple pieces inside the nucleus
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(nuc)
    fragments = sum(stats[i, cv2.CC_STAT_AREA] >= 0.03 * area for i in range(1, n_cc))

    green = img_bgr[:, :, 1]
    vals_v = V[nuc > 0].astype(float)
    ys, xs = np.where(filled > 0)
    crop = green[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if crop.shape[0] >= 4 and crop.shape[1] >= 4:
        g = graycomatrix((crop // 8).astype(np.uint8), [1], [0, np.pi / 2],
                         levels=32, symmetric=True, normed=True)
        contrast = float(graycoprops(g, "contrast").mean())
        homog = float(graycoprops(g, "homogeneity").mean())
    else:
        contrast, homog = 0.0, 1.0

    # cytoplasm ring around the nucleus (colour + granularity)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    r_out = int(max(radius * 0.7, 3))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1,) * 2)
    ring = (cv2.dilate(filled, k_out) > 0) & (cv2.dilate(filled, k_in) == 0) & valid
    ring_px = hsv[ring]
    if len(ring_px) > 20:
        cell_like = ring_px[:, 1] >= 35              # not pale background
        cyto_frac = float(cell_like.mean())
        cp = ring_px[cell_like] if cell_like.any() else ring_px
        hue = cp[:, 0].astype(float)
        hue = np.where(hue > 90, hue - 180, hue)      # make red wrap-around continuous
        cyto_hue, cyto_sat = float(hue.mean()), float(cp[:, 1].mean())
        bgr = img_bgr[ring][cell_like] if cell_like.any() else img_bgr[ring]
        cyto_rb = float(np.mean((bgr[:, 2].astype(float) + 1) / (bgr[:, 0].astype(float) + 1)))
        cyto_gstd = float(bgr[:, 1].astype(float).std())
        raw = ring_px
        red = ((raw[:, 0] <= 14) | (raw[:, 0] >= 165)) & (raw[:, 1] >= 70)
        granule_frac = float(red.mean())
    else:
        cyto_frac = cyto_sat = cyto_hue = cyto_rb = cyto_gstd = granule_frac = 0.0

    # hue profile of the whole cell body (nucleus grown by 1.2 radius).
    # Granulocytes (neutrophil, eosinophil) have more pink-violet pixels (hue 140-168)
    # than lymphocytes/monocytes, and eosinophil granules push hue 150-160 up.
    k_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * 1.2 * radius) | 1,) * 2)
    body = (cv2.dilate(filled, k_body) > 0) & valid & (S >= 30)
    bh = hsv[:, :, 0][body]
    nb = max(len(bh), 1)
    hue_140_150 = float(((bh >= 140) & (bh < 150)).sum() / nb)
    hue_150_160 = float(((bh >= 150) & (bh < 160)).sum() / nb)
    hue_160_168 = float(((bh >= 160) & (bh < 168)).sum() / nb)

    return dict(
        hue_140_150=hue_140_150, hue_150_160=hue_150_160, hue_160_168=hue_160_168,
        nuc_area_frac=area / n_valid,
        solidity=float(props.solidity),
        solidity_filled=float(props_f.solidity),
        eccentricity=float(props.eccentricity),
        fragments=int(fragments),
        lobes_dt=int(count_lobes_dt(filled)),
        hole_frac=float((filled.sum() - area) / max(filled.sum(), 1)),
        nuc_sat=float(S[nuc > 0].mean()),
        nuc_val=float(vals_v.mean()),
        nuc_val_std=float(vals_v.std()),
        glcm_contrast=contrast, glcm_homog=homog,
        cyto_frac=cyto_frac, cyto_sat=cyto_sat, cyto_hue=cyto_hue,
        cyto_rb=cyto_rb, cyto_gstd=cyto_gstd, granule_frac=granule_frac,
    )
