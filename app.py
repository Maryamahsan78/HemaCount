"""
HemaCount demo app.

Run:   streamlit run app.py
Then upload a blood-smear image (or pick one of the samples) and see the result.
"""
import glob
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import hemacount as hc

st.set_page_config(page_title="HemaCount", page_icon="🩸", layout="wide")

st.title("HemaCount")
st.caption("Health detection based on microscopic blood sample images, using digital image processing")
st.info(
    "Screening aid for a course project. It counts cells and flags an unusual WBC share. "
    "It does **not** diagnose any disease."
)

# ---- input ---------------------------------------------------------------
here = os.path.dirname(os.path.abspath(__file__))
samples = sorted(glob.glob(os.path.join(here, "samples", "*.jpg")))

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Blood smear image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    sample = st.selectbox("...or use a sample", ["(none)"] + [os.path.basename(s) for s in samples])
    st.caption("**Automatic resizing:** the settings are calibrated for 640x480 pictures. Smaller pictures are resized "
               "to 640x480 (the shape may change if the picture is not 4:3). Pictures 1000 px wide or more are "
               "treated as large microscope pictures and shrunk to 1800 px wide. Pictures with a very different "
               "cell size or stain may still give unreliable counts.")
    st.header("Options")
    size_mode = st.radio("Image size", ["Automatic", "Custom width"],
                         help="Automatic picks a size from the picture's width. With a custom width you choose it yourself, "
                              "for example to make the cells about 70 px wide, as in the BCCD pictures.")
    custom_w = st.slider("Width in pixels", 300, 3000, 640, 50) if size_mode == "Custom width" else None
    use_clahe = st.toggle("Apply CLAHE contrast enhancement", value=True)
    show_steps = st.toggle("Show pipeline steps", value=True)
    st.caption("Tip: switch CLAHE off to see how it changes the red-cell result.")

img = None
if up is not None:
    data = np.frombuffer(up.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    name = up.name
elif sample != "(none)":
    img = cv2.imread(os.path.join(here, "samples", sample))
    name = sample

if img is None:
    st.write("Upload an image or choose a sample in the sidebar to begin.")
    st.stop()

# The settings are in pixels and calibrated for 640x480 (BCCD) pictures.
# Big microscope pictures (e.g. ALL-IDB, about 2600x1900) are shrunk to 1800 px wide instead,
# which brings their red cells to roughly the BCCD size (at 640 px they come out as 0 cells).
h0, w0 = img.shape[:2]
if custom_w is not None:
    # the user chose the width; the height follows so the shape is kept
    interp = cv2.INTER_AREA if custom_w < w0 else cv2.INTER_CUBIC
    img = cv2.resize(img, (custom_w, max(int(round(h0 * custom_w / w0)), 1)), interpolation=interp)
    large = custom_w != 640          # the BCCD typical-range flag only applies to BCCD-sized pictures
    st.info(f"The image ({w0}x{h0}) was resized to {custom_w} px wide, as chosen in the sidebar. "
            "The settings were tuned on BCCD pictures where a red cell is about 70 px wide, so choose a width that "
            "brings the red cells in your picture to about that size.")
else:
    large = w0 >= 1000
    if large:
        if w0 > 1800:
            s = 1800 / w0
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        st.warning(f"The image is {w0}x{h0}, so it is treated as a large microscope picture and shrunk to 1800 px wide. "
                   "The settings were tuned on 640x480 BCCD pictures, so counts on other images are less reliable "
                   "(red cells are usually undercounted).")
    elif (w0, h0) != (640, 480):
        st.warning(f"The image is {w0}x{h0}. It was resized to 640x480 because the settings are calibrated for that size.")
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)

params = dict(hc.PARAMS, use_clahe=use_clahe)
result = hc.analyze(img, params)
c = result["counts"]

# ---- result --------------------------------------------------------------
left, right = st.columns(2)
left.subheader("Original")
left.image(img[:, :, ::-1], use_container_width=True)
right.subheader("Detected cells")
right.image(hc.annotate(img, result)[:, :, ::-1], use_container_width=True)
right.caption("green = red blood cell, red = white blood cell, blue = platelet")

if c["RBC"] < 5:
    st.error("Very few cells were found. This picture probably has a different magnification, cell size or stain "
             "than the BCCD pictures the settings were tuned on (cells about 70 px wide, pink-red cells and purple "
             "white-cell nuclei), so the numbers below are not reliable. Try a closer view of a thinner area of the smear.")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Red blood cells", c["RBC"])
m2.metric("White blood cells", c["WBC"])
m3.metric("Platelets", c["Platelet"])
m4.metric("WBC : RBC ratio", f"{result['ratio']:.3f}")
area_share = float((result["nuc_mask"] > 0).sum()) / max(float((result["fg"] > 0).sum()), 1.0)
m5.metric("Nucleus-area share", f"{area_share:.3f}",
          help="Purple nucleus area divided by the area of all cells. It does not depend on separating touching cells.")

st.caption("**Nucleus-area share** = purple nucleus area divided by the area of all cells. A high value means white-cell "
           "nuclei fill a large part of the cell area: many or large white cells in the picture. Healthy smears have few "
           "white cells, so the share is small (about 0.01 in the ALL-IDB1 healthy images). Leukaemia smears are crowded "
           "with large immature white cells, so it is much higher (about 0.12). It measures how much white-cell material "
           "there is. It does not say what kind of cells they are, or whether the person is ill.")

lo, hi = params["ratio_range"]
if large:
    st.info(f"The typical-range flag is only for BCCD-style pictures (640x480), so it is not shown here.\n\n"
            f"**This image: nucleus-area share {area_share:.3f}.** For comparison, on the labelled ALL-IDB1 set the "
            "median was 0.006 for healthy images and 0.124 for images labelled as containing leukaemia cells. "
            "A value near the first suggests few white cells in the picture; a value near the second suggests many. "
            "This only measures how much white-cell material is in the picture. It is not a diagnosis, and "
            "pictures from other microscopes or stains can give different values.")
else:
    if lo <= result["ratio"] <= hi:
        st.success(result["status"])
    else:
        st.warning(result["status"])
    st.caption(f"Typical range for this dataset: {lo:.3f} to {hi:.3f} (5th-95th percentile of the training images).")

wbcs = [x for x in result["cells"] if x["type"] == "WBC"]
if wbcs:
    st.subheader("White blood cell type")
    rows = []
    for i, w in enumerate(wbcs, 1):
        f = w["features"] or {}
        rows.append({"WBC": i, "Type": w["subtype"], "Nucleus lobes": w["lobes"],
                     "Nucleus shape (solidity)": round(f.get("solidity", float("nan")), 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if large:
        st.caption("These types come from rules learned on four normal white-cell types. They are not meaningful for "
                   "leukaemia blast cells, so ignore them on pictures like these.")
    st.caption("The type is an estimate: about 82% of cells were typed correctly on a labelled test set "
               "(4 types), and that test set shares source pictures with the training set, so real "
               "accuracy is probably lower.")

# ---- pipeline steps ------------------------------------------------------
if show_steps:
    st.subheader("Pipeline steps")

    def labels_to_color(lab):
        rng = np.random.RandomState(3)
        col = rng.randint(60, 255, (lab.max() + 1, 3))
        col[0] = 0
        return col[lab].astype(np.uint8)

    dist = result["dist"]
    dist = (255 * dist / max(dist.max(), 1)).astype(np.uint8)
    steps = [
        ("1. Green channel + CLAHE" if use_clahe else "1. Green channel", result["enhanced"]),
        ("2. Otsu threshold, fill, open", (result["fg"] * 255).astype(np.uint8)),
        ("3. Purple stain (WBC nucleus)", (result["nuc_mask"] * 255).astype(np.uint8)),
        ("4. Distance transform", cv2.applyColorMap(dist, cv2.COLORMAP_MAGMA)[:, :, ::-1]),
        ("5. Watershed (red cells)", labels_to_color(result["rbc_labels"])),
    ]
    cols = st.columns(len(steps))
    for col, (title, im) in zip(cols, steps):
        col.image(im, caption=title, use_container_width=True, clamp=True)
