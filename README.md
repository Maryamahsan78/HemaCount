# HemaCount

Health detection based on microscopic blood sample images, using classical digital image processing (no neural network).

Counts red cells, white cells and platelets in a blood smear photo, names the white-cell type, and shows the WBC:RBC ratio and the nucleus-area share.

**Screening aid for a course project. It does not diagnose any disease.**

Run locally: `pip install -r requirements.txt` then `python -m streamlit run app.py`.

The settings are tuned on 640x480 BCCD images. Larger pictures are shrunk to 1800 px wide and are less reliable.
Sample images in `samples/` are from the BCCD dataset; check its licence before reuse.

Sample images are from the BCCD dataset (github.com/Shenggan/BCCD_Dataset), MIT licence.
