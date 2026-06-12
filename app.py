import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import io
import zipfile
from deepface import DeepFace

# ─────────────────────────────────────────────
# PRELOAD MODEL
# ─────────────────────────────────────────────
DeepFace.build_model("Facenet")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PhotoRank AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# LOAD ML MODEL
# ─────────────────────────────────────────────
model = tf.keras.models.load_model(
    "image_quality_model_final.h5",
    compile=False,
    safe_mode=False
)

# ─────────────────────────────────────────────
# GLOBAL CSS — Warm Parchment & Brown Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=Jost:wght@300;400;500;600&display=swap');

:root {
    --cream:       #F5EFE4;
    --parchment:   #EDE3D0;
    --sand:        #D9C8A9;
    --warm-mid:    #C4A882;
    --brown-light: #A0825A;
    --brown:       #7A5C38;
    --brown-deep:  #573D20;
    --espresso:    #3B2610;
    --white-warm:  #FBF7F1;
    --text-dark:   #2C1A0A;
    --text-mid:    #6B4C2A;
    --text-light:  #9C7A54;
    --accent:      #C4853A;
    --accent-glow: rgba(196,133,58,0.18);
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: var(--cream) !important;
    font-family: 'Jost', sans-serif;
    color: var(--text-dark);
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(ellipse 100% 55% at 0% 0%, rgba(196,168,130,0.28) 0%, transparent 65%),
        radial-gradient(ellipse 70% 50% at 100% 100%, rgba(90,58,30,0.12) 0%, transparent 65%);
    pointer-events: none;
    z-index: 0;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: var(--espresso) !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
    box-shadow: 6px 0 32px rgba(59,38,16,0.22);
}

[data-testid="stSidebar"] * {
    color: var(--parchment) !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div > div {
    background: var(--accent) !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1.5px dashed rgba(196,168,130,0.35) !important;
    border-radius: 14px !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: rgba(196,133,58,0.2) !important;
    color: var(--sand) !important;
    border: 1px solid rgba(196,133,58,0.4) !important;
    border-radius: 8px !important;
}

/* ── MAIN AREA ── */
section.main > div {
    padding: 2.5rem 3rem 4rem 3rem !important;
}

/* ── HERO BAND ── */
.hero-band {
    background: linear-gradient(135deg, var(--espresso) 0%, var(--brown-deep) 50%, var(--brown) 100%);
    border-radius: 22px;
    padding: 3rem 3.5rem;
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 48px rgba(59,38,16,0.22);
}

.hero-band::before {
    content: '◈';
    position: absolute;
    right: 3rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 9rem;
    color: rgba(255,255,255,0.04);
    line-height: 1;
    pointer-events: none;
}

.hero-eyebrow {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.hero-eyebrow::before {
    content: '';
    display: inline-block;
    width: 20px;
    height: 2px;
    background: var(--accent);
    border-radius: 1px;
}

.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 3.4rem;
    font-weight: 700;
    color: var(--white-warm);
    line-height: 1.05;
    letter-spacing: -0.01em;
    margin-bottom: 0.75rem;
}

.hero-title em {
    font-style: italic;
    color: var(--warm-mid);
}

.hero-desc {
    font-size: 0.95rem;
    color: rgba(237,227,208,0.7);
    font-weight: 300;
    max-width: 520px;
    line-height: 1.65;
}

.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 1.8rem;
}

.hero-chip {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    color: var(--sand);
    border-radius: 100px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.03em;
}

/* ── SECTION LABELS ── */
.sect-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--brown-light);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.sect-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--sand), transparent);
}

/* ── INFO PANEL ── */
.info-panel {
    background: var(--white-warm);
    border-radius: 18px;
    padding: 1.6rem 1.5rem;
    border: 1px solid var(--parchment);
    box-shadow: 0 4px 18px rgba(160,130,90,0.08);
}

.info-panel-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-dark);
    margin-bottom: 1.1rem;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid var(--parchment);
}

.weight-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(213,200,169,0.4);
}

.weight-row:last-child { border-bottom: none; }

.weight-label {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.83rem;
    color: var(--text-mid);
    font-weight: 500;
}

.weight-dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}

.weight-pct {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--brown);
    background: var(--parchment);
    border-radius: 6px;
    padding: 0.15rem 0.5rem;
}

/* ── PROCESS BUTTON ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--espresso) 0%, var(--brown-deep) 60%, var(--brown) 100%) !important;
    color: var(--white-warm) !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.9rem 2rem !important;
    font-family: 'Jost', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    width: 100% !important;
    box-shadow: 0 6px 24px rgba(59,38,16,0.28) !important;
    transition: all 0.2s !important;
}

div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 32px rgba(59,38,16,0.36) !important;
}

/* ── DOWNLOAD BUTTON ── */
div[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    color: var(--brown) !important;
    border: 1.5px solid var(--brown-light) !important;
    border-radius: 10px !important;
    font-family: 'Jost', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    padding: 0.45rem 0.75rem !important;
    letter-spacing: 0.04em !important;
    transition: all 0.18s !important;
}

div[data-testid="stDownloadButton"] > button:hover {
    background: var(--espresso) !important;
    color: var(--parchment) !important;
    border-color: var(--espresso) !important;
}

/* ── PROGRESS BAR ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--brown-deep), var(--accent)) !important;
    border-radius: 100px !important;
}

/* ── ALERTS ── */
div[data-testid="stAlert"] {
    border-radius: 12px !important;
    font-family: 'Jost', sans-serif !important;
    border: none !important;
}

/* ── METRICS ── */
[data-testid="stMetric"] {
    background: var(--white-warm);
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    border: 1px solid var(--parchment);
    box-shadow: 0 3px 14px rgba(160,130,90,0.08);
}

[data-testid="stMetricValue"] {
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: var(--espresso) !important;
}

[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--text-light) !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}

/* ── RESULT META ── */
.res-meta {
    padding: 0.9rem 1rem 0.4rem 1rem;
    background: var(--white-warm);
    border-top: 1px solid var(--parchment);
    border-radius: 0 0 14px 14px;
}

.res-score {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: linear-gradient(135deg, var(--espresso), var(--brown));
    color: var(--parchment);
    border-radius: 100px;
    padding: 0.28rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    margin-bottom: 0.65rem;
}

.res-fname {
    font-size: 0.73rem;
    color: var(--text-light);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-bottom: 0.65rem;
}

.mini-bar-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.72rem;
    color: var(--text-light);
    margin: 0.22rem 0;
}

.mini-bar-label {
    width: 58px;
    flex-shrink: 0;
    font-weight: 500;
}

.mini-bar-track {
    flex: 1;
    height: 5px;
    background: var(--parchment);
    border-radius: 100px;
    overflow: hidden;
}

.mini-bar-fill {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, var(--brown-deep), var(--accent));
}

.mini-bar-val {
    width: 28px;
    text-align: right;
    font-weight: 600;
    color: var(--brown);
}

/* ── RESULTS HEADER ── */
.results-hd {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 2.5rem 0 1.5rem 0;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--sand);
}

.results-hd-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-dark);
}

.results-hd-badge {
    background: var(--espresso);
    color: var(--parchment);
    border-radius: 100px;
    padding: 0.35rem 1.1rem;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

.rank-lbl {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.2rem;
}

/* ── ZIP BANNER ── */
.zip-wrap {
    background: linear-gradient(135deg, var(--espresso), var(--brown-deep));
    border-radius: 18px;
    padding: 2rem 2.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 2.5rem;
    box-shadow: 0 8px 32px rgba(59,38,16,0.22);
}

.zip-text-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.4rem;
    font-weight: 600;
    color: var(--white-warm);
    margin-bottom: 0.25rem;
}

.zip-text-sub {
    font-size: 0.8rem;
    color: rgba(237,227,208,0.6);
}

/* ── SIDEBAR ELEMENTS ── */
.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding-bottom: 1.5rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}

.sb-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, var(--accent), var(--brown-light));
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    box-shadow: 0 4px 12px rgba(196,133,58,0.35);
}

.sb-brand-name {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--parchment);
    letter-spacing: 0.01em;
}

.sb-brand-ver {
    font-size: 0.65rem;
    color: rgba(196,168,130,0.55);
    letter-spacing: 0.1em;
    font-weight: 500;
}

.sb-sect-title {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--warm-mid) !important;
    margin: 1.6rem 0 0.8rem 0;
}

.sb-hint {
    background: rgba(255,255,255,0.05);
    border-left: 2.5px solid var(--accent);
    border-radius: 0 10px 10px 0;
    padding: 0.65rem 0.85rem;
    font-size: 0.78rem;
    color: rgba(213,200,169,0.75) !important;
    line-height: 1.5;
    margin-top: 0.6rem;
}

.sb-step {
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    margin-bottom: 0.7rem;
}

.sb-step-num {
    width: 22px; height: 22px;
    background: rgba(196,133,58,0.25);
    border: 1px solid rgba(196,133,58,0.4);
    border-radius: 7px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--accent) !important;
    flex-shrink: 0;
    margin-top: 1px;
}

.sb-step-text {
    font-size: 0.8rem;
    color: rgba(213,200,169,0.7) !important;
    line-height: 1.5;
}

/* ── HIDE STREAMLIT CHROME ── */
#MainMenu, footer, header { visibility: hidden; }

hr {
    border: none;
    border-top: 1px solid var(--sand);
    margin: 2rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
        <div class="sb-icon">◈</div>
        <div>
            <div class="sb-brand-name">PhotoRank</div>
            <div class="sb-brand-ver">AI · v2.0</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-sect-title">Top Results</div>', unsafe_allow_html=True)
    top_n = st.slider("", 1, 20, 5, label_visibility="collapsed")

    st.markdown('<div class="sb-sect-title">Reference Person</div>', unsafe_allow_html=True)
    reference_file = st.file_uploader(
        "Upload a clear face photo",
        type=["jpg", "png"],
        label_visibility="collapsed"
    )

    if reference_file:
        st.image(reference_file, use_container_width=True)
        st.markdown('<div class="sb-hint">✓ Reference loaded — only photos of this person will be ranked.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sb-hint">Upload a reference photo to filter by a specific person. Leave empty to rank all photos by quality.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-sect-title" style="margin-top:2rem;">How It Works</div>', unsafe_allow_html=True)
    for num, txt in [
        ("1", "Upload your batch of photos"),
        ("2", "Optionally set a reference face"),
        ("3", "AI scores sharpness, brightness, expression & face match"),
        ("4", "Download your best shots"),
    ]:
        st.markdown(f"""
        <div class="sb-step">
            <div class="sb-step-num">{num}</div>
            <div class="sb-step-text">{txt}</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN — HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-band">
    <div class="hero-eyebrow">AI-Powered Photo Selection</div>
    <div class="hero-title">Find Your <em>Best</em> Shots,<br>Automatically.</div>
    <div class="hero-desc">Upload a batch of photos and let our deep learning pipeline rank them by sharpness, brightness, expression, and face similarity — so you never dig through hundreds of images again.</div>
    <div class="hero-chips">
        <span class="hero-chip">◎ Face Recognition</span>
        <span class="hero-chip">◎ Sharpness Analysis</span>
        <span class="hero-chip">◎ Expression Detection</span>
        <span class="hero-chip">◎ ML Quality Scoring</span>
        <span class="hero-chip">◎ Batch Processing</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN — UPLOAD + SCORING INFO (side by side)
# ─────────────────────────────────────────────
col_up, col_info = st.columns([3, 2], gap="large")

with col_up:
    st.markdown('<div class="sect-label">Upload Photos</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop your images here",
        accept_multiple_files=True,
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_files:
        n = len(uploaded_files)
        st.markdown(f"""
        <div style="margin-top:0.75rem;display:flex;gap:0.6rem;flex-wrap:wrap;">
            <div style="background:var(--white-warm);border:1px solid var(--sand);border-radius:100px;padding:0.3rem 0.9rem;font-size:0.8rem;font-weight:500;color:var(--brown);box-shadow:0 2px 8px rgba(160,130,90,0.08);">
                📂 {n} image{"s" if n != 1 else ""} selected
            </div>
            {"<div style='background:var(--white-warm);border:1px solid var(--sand);border-radius:100px;padding:0.3rem 0.9rem;font-size:0.8rem;font-weight:500;color:var(--brown);box-shadow:0 2px 8px rgba(160,130,90,0.08);'>👤 Reference ready</div>" if reference_file else ""}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    process = st.button("◈  Analyze & Rank Photos")

with col_info:
    st.markdown('<div class="sect-label">Scoring Weights</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-panel">
        <div class="info-panel-title">How Images Are Scored</div>
        <div class="weight-row">
            <div class="weight-label"><div class="weight-dot" style="background:#3B2610;"></div>ML Quality Model</div>
            <div class="weight-pct">30%</div>
        </div>
        <div class="weight-row">
            <div class="weight-label"><div class="weight-dot" style="background:#7A5C38;"></div>Sharpness / Focus</div>
            <div class="weight-pct">20%</div>
        </div>
        <div class="weight-row">
            <div class="weight-label"><div class="weight-dot" style="background:#A0825A;"></div>Brightness / Exposure</div>
            <div class="weight-pct">20%</div>
        </div>
        <div class="weight-row">
            <div class="weight-label"><div class="weight-dot" style="background:#C4853A;"></div>Face Similarity</div>
            <div class="weight-pct">20%</div>
        </div>
        <div class="weight-row">
            <div class="weight-label"><div class="weight-dot" style="background:#D9C8A9;"></div>Smile / Expression</div>
            <div class="weight-pct">10%</div>
        </div>
        <div style="margin-top:1rem;font-size:0.75rem;color:var(--text-light);line-height:1.55;padding-top:0.8rem;border-top:1px solid var(--parchment);">
            Scores combine into a weighted final value from 0–1. Higher is better.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PROCESSING LOGIC
# ─────────────────────────────────────────────
if process:
    if not uploaded_files:
        st.warning("⚠️ Please upload at least one image to continue.")
    else:
        results = []
        images_to_download = []

        ref_img = None
        if reference_file:
            file_bytes = np.asarray(bytearray(reference_file.read()), dtype=np.uint8)
            ref_img = cv2.imdecode(file_bytes, 1)
            if ref_img is None:
                st.error("❌ Could not read the reference image. Please try another file.")

        st.markdown("---")
        st.markdown('<div class="sect-label">Processing</div>', unsafe_allow_html=True)
        prog_label = st.empty()
        progress = st.progress(0)
        matched_count = 0

        for idx, file in enumerate(uploaded_files):
            prog_label.markdown(
                f'<p style="font-size:0.83rem;color:var(--text-light);">Analyzing <strong style="color:var(--brown);">{file.name}</strong> &nbsp;·&nbsp; {idx+1} of {len(uploaded_files)}</p>',
                unsafe_allow_html=True
            )

            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            face_score = 0
            match_found = False

            if ref_img is not None:
                try:
                    result = DeepFace.verify(
                        img1_path=ref_img,
                        img2_path=img,
                        model_name="Facenet",
                        detector_backend="opencv",
                        enforce_detection=False
                    )
                    if result["verified"]:
                        match_found = True
                        face_score = 1 - result["distance"]
                except:
                    pass

                if not match_found:
                    progress.progress((idx + 1) / len(uploaded_files))
                    continue

                matched_count += 1

            img_resized = cv2.resize(img, (224, 224))
            img_array = np.expand_dims(img_resized, axis=0) / 255.0
            ml_score = model.predict(img_array, verbose=0)[0][0]

            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_norm = min(sharpness / 1000, 1)

            brightness = np.mean(gray)
            brightness_norm = brightness / 255

            smile_score = 0
            try:
                analysis = DeepFace.analyze(
                    img, actions=['emotion'],
                    enforce_detection=False,
                    detector_backend="opencv"
                )
                if analysis[0]['dominant_emotion'] == 'happy':
                    smile_score = 1
            except:
                pass

            final_score = (
                0.30 * ml_score +
                0.20 * sharpness_norm +
                0.20 * brightness_norm +
                0.10 * smile_score +
                0.20 * face_score
            )

            results.append({
                "img": img,
                "score": final_score,
                "ml": ml_score,
                "sharp": sharpness_norm,
                "bright": brightness_norm,
                "smile": smile_score,
                "face": face_score,
                "name": file.name
            })

            progress.progress((idx + 1) / len(uploaded_files))

        prog_label.empty()
        progress.empty()

        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:top_n]

        # ── Summary Metrics ──
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Uploaded", len(uploaded_files))
        with m2:
            st.metric("Processed", len(results))
        with m3:
            st.metric("Matched", matched_count if ref_img is not None else len(results))
        with m4:
            st.metric("Showing Top", len(top_results))

        # ── Results Grid ──
        medals = ["🥇", "🥈", "🥉"]

        st.markdown(f"""
        <div class="results-hd">
            <div class="results-hd-title">Ranked Results</div>
            <div class="results-hd-badge">Top {len(top_results)} of {len(results)}</div>
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(3)

        for i, r in enumerate(top_results):
            img_rgb = cv2.cvtColor(r["img"], cv2.COLOR_BGR2RGB)
            _, buf = cv2.imencode(".jpg", r["img"])
            img_bytes = buf.tobytes()
            rank_str = medals[i] if i < 3 else f"#{i+1}"

            with cols[i % 3]:
                st.image(img_rgb, use_container_width=True)
                st.markdown(f"""
                <div class="res-meta">
                    <div class="rank-lbl">
                        <div class="res-score">◈ {r['score']:.3f}</div>
                        <span style="font-size:1.1rem;">{rank_str}</span>
                    </div>
                    <div class="res-fname" title="{r['name']}">{r['name']}</div>
                    <div class="mini-bar-row">
                        <span class="mini-bar-label">Quality</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{r['ml']*100:.0f}%"></div></div>
                        <span class="mini-bar-val">{r['ml']:.2f}</span>
                    </div>
                    <div class="mini-bar-row">
                        <span class="mini-bar-label">Sharpness</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{r['sharp']*100:.0f}%"></div></div>
                        <span class="mini-bar-val">{r['sharp']:.2f}</span>
                    </div>
                    <div class="mini-bar-row">
                        <span class="mini-bar-label">Brightness</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{r['bright']*100:.0f}%"></div></div>
                        <span class="mini-bar-val">{r['bright']:.2f}</span>
                    </div>
                    <div class="mini-bar-row">
                        <span class="mini-bar-label">Expression</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{r['smile']*100:.0f}%"></div></div>
                        <span class="mini-bar-val">{r['smile']:.2f}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.download_button(
                    label="⬇ Download",
                    data=img_bytes,
                    file_name=f"ranked_{i+1}_{r['name']}",
                    mime="image/jpeg",
                    key=f"dl_{i}"
                )
                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

            images_to_download.append((f"ranked_{i+1}_{r['name']}", img_bytes))

        # ── ZIP Download Banner ──
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zf:
            for name, data in images_to_download:
                zf.writestr(name, data)

        st.markdown("""
        <div class="zip-wrap">
            <div>
                <div class="zip-text-title">Download All Results</div>
                <div class="zip-text-sub">Get all your top-ranked photos in a single ZIP archive</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        _, zip_col, _ = st.columns([1, 2, 1])
        with zip_col:
            st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label=f"📦  Download {len(top_results)} Photos as ZIP",
                data=zip_buffer.getvalue(),
                file_name="photorank_results.zip",
                mime="application/zip"
            )