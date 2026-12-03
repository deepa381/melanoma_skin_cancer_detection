"""
app.py – TriFuse-SV Melanoma Detection Dashboard
=================================================
Professional Streamlit web application for melanoma detection
using Deep Feature Fusion and Soft Voting Ensemble.
"""

import os
import sys
import time
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TriFuse-SV | Melanoma Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Navigation State Management (Pre-render sync)
# ---------------------------------------------------------------------------
PAGES = ["🏠 Home", "🔍 Detection", "📊 Results", "ℹ️ About Project", "📈 Performance"]

# Check for programmatic navigation request before the radio widget is instantiated
if "_target_page" in st.session_state and st.session_state["_target_page"]:
    st.session_state["nav_radio"] = st.session_state["_target_page"]
    del st.session_state["_target_page"]

if "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = PAGES[0]

def navigate_to(page_name: str):
    """Programmatically transition to any page and rerun cleanly."""
    st.session_state["_target_page"] = page_name
    st.rerun()


def clear_prediction_session():
    """Clear prior uploads and predictions, rotating the uploader widget key."""
    st.session_state["upload_widget_version"] = st.session_state.get("upload_widget_version", 0) + 1
    for key in [
        "batch_results",
        "batch_config",
        "last_result",
        "last_image",
        "last_config",
        "last_image_name",
        "active_image",
        "active_image_name",
    ]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Global CSS (Medical AI Theme: White, Light-Blue, Dark Navy)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Base Typography & Layout ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f2b46;
}

/* Background */
.stApp {
    background-color: #f8fafc;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091e3a 0%, #112d4e 100%) !important;
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown label,
section[data-testid="stSidebar"] span {
    color: #f1f5f9 !important;
}

/* Sidebar radio button styling */
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.05);
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 6px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    transition: all 0.2s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.12);
}

/* ---- Cards ---- */
.metric-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 22px 24px;
    box-shadow: 0 4px 14px rgba(15, 43, 70, 0.05);
    border: 1px solid #e2e8f0;
    text-align: center;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(15, 43, 70, 0.08);
}
.metric-card h3 {
    color: #64748b;
    margin: 0 0 8px 0;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}
.metric-card .value {
    color: #0284c7;
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1.2;
}
.metric-card .sub {
    color: #64748b;
    font-size: 0.84rem;
    margin-top: 6px;
}

/* ---- Hero Section ---- */
.hero-section {
    background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 60%, #e2e8f0 100%);
    border-radius: 16px;
    padding: 42px 40px;
    margin-bottom: 28px;
    border: 1px solid #bae6fd;
    box-shadow: 0 4px 18px rgba(2, 132, 199, 0.06);
}
.hero-section h1 {
    color: #0c4a6e;
    font-size: 2.3rem;
    font-weight: 800;
    margin-bottom: 12px;
    line-height: 1.25;
}
.hero-section p {
    color: #334155;
    font-size: 1.05rem;
    line-height: 1.65;
    max-width: 950px;
}

/* ---- Result Cards ---- */
.result-benign {
    background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
    border: 2px solid #10b981;
    border-radius: 14px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.12);
}
.result-benign h2 {
    color: #065f46;
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 8px;
}

.result-malignant {
    background: linear-gradient(135deg, #fef2f2 0%, #fff1f2 100%);
    border: 2px solid #ef4444;
    border-radius: 14px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 4px 16px rgba(239, 68, 68, 0.12);
}
.result-malignant h2 {
    color: #991b1b;
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 8px;
}

/* ---- Pills & Badges ---- */
.pill {
    display: inline-block;
    background: #e0f2fe;
    color: #0369a1;
    border-radius: 20px;
    padding: 5px 14px;
    margin: 3px;
    font-size: 0.83rem;
    font-weight: 600;
    border: 1px solid #bae6fd;
}

/* ---- Section Headers ---- */
.section-header {
    color: #0f2b46;
    font-size: 1.45rem;
    font-weight: 700;
    margin-top: 24px;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 3px solid #0284c7;
    display: inline-block;
}

/* ---- Info Box ---- */
.info-box {
    background: #f0f9ff;
    border-left: 4px solid #0284c7;
    border-radius: 0 10px 10px 0;
    padding: 16px 22px;
    margin: 12px 0 20px 0;
    color: #1e293b;
    font-size: 0.94rem;
    line-height: 1.6;
    border-top: 1px solid #e0f2fe;
    border-right: 1px solid #e0f2fe;
    border-bottom: 1px solid #e0f2fe;
}

/* ---- Primary Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, #0284c7, #0369a1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    font-size: 0.98rem !important;
    box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0369a1, #075985) !important;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.35) !important;
    transform: translateY(-1px) !important;
}

/* Hide default streamlit decorations */
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 TriFuse-SV")
    st.markdown("<p style='color:#94a3b8; font-size:0.85rem; margin-top:-10px;'>Melanoma Detection System</p>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation Menu",
        PAGES,
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<div style='background:rgba(255,255,255,0.06); padding:12px; border-radius:8px; border:1px solid rgba(255,255,255,0.08);'>"
        "<p style='color:#e2e8f0; font-size:0.8rem; font-weight:600; margin:0 0 4px 0;'>Research Project</p>"
        "<p style='color:#94a3b8; font-size:0.75rem; margin:0;'>Tri-backbone Feature Fusion with Soft Voting Ensemble</p>"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Model loading (Streamlit cache_resource)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_models():
    from model_utils import load_all_models
    return load_all_models("models")


# ============================= PAGE: HOME =================================
if page == "🏠 Home":
    st.markdown("""
    <div class="hero-section">
        <h1>🔬 Melanoma Detection Using Deep Feature Fusion &amp; Soft Voting Ensemble</h1>
        <p>
            An end-to-end medical AI diagnostic system implementing the <strong>TriFuse-SV</strong> research framework.
            By fusing complementary deep representations from three distinct convolutional neural network backbones
            (<em>EfficientNetB0</em>, <em>ResNet50</em>, and <em>VGG16</em>) and classifying through a calibrated
            <strong>Soft Voting Ensemble</strong> (Random Forest, XGBoost, and Logistic Regression),
            TriFuse-SV achieves robust and reliable detection of malignant melanoma from dermoscopic images.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Highlights Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""<div class="metric-card">
            <h3>CNN Backbones</h3>
            <div class="value">3</div>
            <div class="sub">EfficientNetB0 · ResNet50 · VGG16</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="metric-card">
            <h3>Soft Voting Classifiers</h3>
            <div class="value">3</div>
            <div class="sub">Random Forest · XGBoost · LogReg</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="metric-card">
            <h3>TriFuse-SV Accuracy</h3>
            <div class="value" style="color:#0284c7;">92.40%</div>
            <div class="sub">924 / 1,000 Correct (Test Set)</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("""<div class="metric-card">
            <h3>EfficientNetB0 + TTA</h3>
            <div class="value" style="color:#10b981;">93.00%</div>
            <div class="sub">930 / 1,000 Correct (Test Set)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Two configurations
    st.markdown('<div class="section-header">Supported Detection Configurations</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="metric-card" style="text-align:left; padding:28px;">
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:12px;">
                <span class="pill" style="background:#e0f2fe; color:#0369a1;">Configuration 1</span>
                <span style="font-weight:700; color:#0284c7; font-size:1.1rem;">92.40% Accuracy</span>
            </div>
            <h3 style="color:#0f2b46; font-size:1.25rem; font-weight:700; margin:0 0 10px 0; text-transform:none;">
                TriFuse-SV Feature Fusion Ensemble
            </h3>
            <p style="color:#475569; font-size:0.9rem; line-height:1.6; margin-bottom:14px;">
                The primary proposed architecture. Concatenates high-level feature representations from three frozen/fine-tuned CNN backbones, applies feature standardization and PCA dimensionality reduction, and yields equal-weight soft voting predictions.
            </p>
            <ul style="color:#334155; font-size:0.88rem; line-height:1.8; margin:0; padding-left:18px;">
                <li><strong>Tri-backbone Extraction:</strong> EfficientNetB0 (1280), ResNet50 (2048), VGG16 (25088)</li>
                <li><strong>Fusion & Reduction:</strong> Scaler normalization + PCA (256 components)</li>
                <li><strong>Soft Voting Classifiers:</strong> Random Forest + XGBoost + Logistic Regression</li>
                <li><strong>Decision Rule:</strong> Threshold &tau; = 0.50 on malignant probability</li>
            </ul>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown("""<div class="metric-card" style="text-align:left; padding:28px;">
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:12px;">
                <span class="pill" style="background:#dcfce7; color:#15803d;">Configuration 2</span>
                <span style="font-weight:700; color:#10b981; font-size:1.1rem;">93.00% Accuracy</span>
            </div>
            <h3 style="color:#0f2b46; font-size:1.25rem; font-weight:700; margin:0 0 10px 0; text-transform:none;">
                EfficientNetB0 with Test-Time Augmentation
            </h3>
            <p style="color:#475569; font-size:0.9rem; line-height:1.6; margin-bottom:14px;">
                The secondary evaluated benchmark. Uses the fine-tuned EfficientNetB0 classification model with 4 geometric test-time transformations to assess invariant decision boundaries and reduce prediction variance.
            </p>
            <ul style="color:#334155; font-size:0.88rem; line-height:1.8; margin:0; padding-left:18px;">
                <li><strong>Fine-tuned Backbone:</strong> EfficientNetB0 with customized 2-class head</li>
                <li><strong>TTA Transforms:</strong> Original, Horizontal Flip, Vertical Flip, 90&deg; Rotation</li>
                <li><strong>Inference Ensemble:</strong> Probability vector averaging: <em>P = &Sigma; P_i / 4</em></li>
                <li><strong>Decision Rule:</strong> Threshold &tau; = 0.50 on averaged probability</li>
            </ul>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    col_btn = st.columns([1, 1, 1])
    with col_btn[1]:
        if st.button("🚀  Proceed to Detection", use_container_width=True, key="home_proceed_btn"):
            navigate_to("🔍 Detection")


# ============================= PAGE: DETECTION ============================
elif page == "🔍 Detection":
    st.markdown('<div class="section-header">🔍 Dermoscopic Lesion Analysis</div>', unsafe_allow_html=True)
    st.markdown("""<div class="info-box">
        Upload one or more images (JPG, JPEG, or PNG) or choose a built-in preloaded sample.
        File checks verify readability and format but do not determine whether an image is dermoscopic.
        Select your inference architecture, then click <strong>Analyze Image(s)</strong> to execute prediction.
    </div>""", unsafe_allow_html=True)

    col_up, col_opt = st.columns([1.1, 0.9], gap="large")

    with col_up:
        st.markdown("#### 1. Input Dermoscopic Image")

        input_mode = st.radio(
            "Select input method:",
            ["Upload Your Own Image", "Select Preloaded Sample Case"],
            horizontal=True,
            key="input_mode_radio"
        )

        selected_image = None
        selected_image_name = None
        uploaded_files = []
        upload_previews = []

        if input_mode == "Upload Your Own Image":
            from image_validation import validate_image_bytes

            upload_key = f"multi_file_uploader_{st.session_state.get('upload_widget_version', 0)}"
            uploaded_files = st.file_uploader(
                "Upload skin lesion images (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=upload_key,
                help="Select one or more JPG, JPEG, or PNG image files."
            )

            if uploaded_files:
                st.markdown(f"**{len(uploaded_files)} image(s) selected**")
                preview_columns = st.columns(3)
                for index, uploaded_file in enumerate(uploaded_files):
                    image_bytes = uploaded_file.getvalue()
                    validation = validate_image_bytes(image_bytes, uploaded_file.name)
                    upload_previews.append((uploaded_file.name, image_bytes, validation))
                    with preview_columns[index % len(preview_columns)]:
                        st.markdown("**Image:**")
                        st.write(uploaded_file.name)
                        if validation.is_valid:
                            st.image(validation.image, use_container_width=True)
                            st.caption(
                                f"{validation.image.width} × {validation.image.height} px · "
                                "Readable; dermoscopic content not verified"
                            )
                        else:
                            st.error(f"Invalid file: {validation.error}")

            st.warning(
                "Image-content validation is not available: this project has no trained "
                "dermoscopic-image detector. File checks can confirm readability and format "
                "but cannot reliably distinguish lesions from unrelated images."
            )
            if st.button("🗑️  Clear Uploaded Images", key="clear_uploads_btn"):
                clear_prediction_session()
                st.rerun()

        else:
            # Preloaded sample images
            sample_dir = "sampleimages" if os.path.exists("sampleimages") else "sample_images"
            if os.path.exists(sample_dir):
                sample_files = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                sample_files.sort()
                sample_choice = st.selectbox(
                    "Choose sample dermoscopic case:",
                    sample_files,
                    key="sample_select_box",
                    format_func=lambda x: f"{x} ({'Benign sample' if 'benign' in x.lower() else 'Malignant sample'})"
                )
                if sample_choice:
                    sample_path = os.path.join(sample_dir, sample_choice)
                    try:
                        selected_image = Image.open(sample_path).convert("RGB")
                        selected_image_name = sample_choice
                        st.session_state["active_image"] = selected_image
                        st.session_state["active_image_name"] = selected_image_name
                        st.markdown(f"**Case:** `{sample_choice}` &bull; **Dimensions:** `{selected_image.size[0]} &times; {selected_image.size[1]} px`")
                        st.image(selected_image, caption=f"Sample: {sample_choice}", use_container_width=True)
                    except Exception as e:
                        st.error(f"Error loading sample image: {e}")
            else:
                st.warning("Sample images folder not found.")

    with col_opt:
        st.markdown("#### 2. Model Configuration")
        config_choice = st.radio(
            "Select inference architecture:",
            [
                "TriFuse-SV Feature Fusion Ensemble",
                "EfficientNetB0 with Test-Time Augmentation",
            ],
            key="config_radio_choice",
            help="Choose the model pipeline to evaluate the dermoscopic image."
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if config_choice == "TriFuse-SV Feature Fusion Ensemble":
            st.markdown("""<div style="background:#f1f5f9; padding:16px; border-radius:10px; font-size:0.86rem; color:#334155; line-height:1.7;">
                <strong>TriFuse-SV Architecture Specifications:</strong><br>
                &bull; <strong>Backbones:</strong> EfficientNetB0 (1,280-d) + ResNet50 (2,048-d) + VGG16 (25,088-d)<br>
                &bull; <strong>Feature Fusion:</strong> 28,416-d concatenated vector<br>
                &bull; <strong>Preprocessing & Reduction:</strong> StandardScaler &rarr; PCA (256 components)<br>
                &bull; <strong>Ensemble:</strong> Equal-weight soft voting (Random Forest + XGBoost + Logistic Regression)
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div style="background:#f1f5f9; padding:16px; border-radius:10px; font-size:0.86rem; color:#334155; line-height:1.7;">
                <strong>EfficientNetB0 + TTA Specifications:</strong><br>
                &bull; <strong>Model:</strong> Fine-tuned EfficientNetB0 with 2-class head<br>
                &bull; <strong>TTA Transformations:</strong> Original, Horizontal Flip, Vertical Flip, 90&deg; Rotation<br>
                &bull; <strong>Averaging:</strong> Softmax probability averaging across 4 views<br>
                &bull; <strong>Threshold:</strong> &tau; = 0.50 on malignant probability
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Analyze Image Action Button
        analyze_clicked = st.button("🔬  Analyze Image(s)", use_container_width=True, key="analyze_btn")

        if analyze_clicked:
            if input_mode == "Upload Your Own Image" and not uploaded_files:
                st.warning("⚠️ Please upload an image or select a sample case before clicking Analyze Image.")
            elif input_mode == "Select Preloaded Sample Case" and selected_image is None:
                st.warning("⚠️ Please upload an image or select a sample case before clicking Analyze Image.")
            elif input_mode == "Upload Your Own Image":
                from image_validation import validate_and_predict

                with st.spinner("Validating and processing uploaded images..."):
                    model_state = {}

                    def predict_uploaded_image(image):
                        if "model_error" in model_state:
                            raise model_state["model_error"]
                        if "models" not in model_state:
                            try:
                                model_state["models"] = get_models()
                            except Exception as err:
                                model_state["model_error"] = err
                                raise
                        if config_choice == "TriFuse-SV Feature Fusion Ensemble":
                            from model_utils import predict_trifuse
                            return predict_trifuse(image, model_state["models"])
                        from model_utils import predict_tta
                        return predict_tta(image, model_state["models"])

                    batch_results = []
                    for filename, image_bytes, preview_validation in upload_previews:
                        try:
                            validation, inference_result = validate_and_predict(
                                image_bytes, filename, predict_uploaded_image
                            )
                            batch_results.append({
                                "filename": filename,
                                "image": validation.image,
                                "valid": validation.is_valid,
                                "validation_status": (
                                    "Readable; dermoscopic content not verified"
                                    if validation.is_valid else "Rejected"
                                ),
                                "result": inference_result,
                                "error": validation.error,
                            })
                        except Exception as err:
                            batch_results.append({
                                "filename": filename,
                                "image": preview_validation.image,
                                "valid": preview_validation.is_valid,
                                "validation_status": (
                                    "Readable; dermoscopic content not verified"
                                    if preview_validation.is_valid else "Rejected"
                                ),
                                "result": None,
                                "error": f"Prediction failed: {err}",
                            })

                st.session_state["batch_results"] = batch_results
                st.session_state["batch_config"] = config_choice
                st.session_state.pop("last_result", None)
                navigate_to("📊 Results")
            else:
                with st.spinner("Executing deep learning inference pipeline..."):
                    try:
                        models_dict = get_models()

                        if config_choice == "TriFuse-SV Feature Fusion Ensemble":
                            from model_utils import predict_trifuse
                            inference_result = predict_trifuse(selected_image, models_dict)
                        else:
                            from model_utils import predict_tta
                            inference_result = predict_tta(selected_image, models_dict)

                        # Save results to session state
                        st.session_state["last_result"] = inference_result
                        st.session_state["last_image"] = selected_image
                        st.session_state["last_config"] = config_choice
                        st.session_state["last_image_name"] = selected_image_name if selected_image_name else "Analyzed Image"
                        st.session_state.pop("batch_results", None)

                        # Navigate directly to Results page
                        navigate_to("📊 Results")

                    except Exception as err:
                        st.error(f"❌ Inference failed with error: {err}")
                        import traceback
                        st.code(traceback.format_exc(), language="text")


# ============================= PAGE: RESULTS ==============================
elif page == "📊 Results":
    st.markdown('<div class="section-header">📊 Diagnostic Prediction Results</div>', unsafe_allow_html=True)

    if "batch_results" in st.session_state:
        batch_results = st.session_state["batch_results"]
        for item in batch_results:
            if not item["valid"]:
                st.error(
                    f"{item['filename']}: Invalid image! Please upload a valid dermoscopic "
                    f"skin lesion image for melanoma detection. {item['error']}"
                )
            elif item["result"] is None:
                st.error(f"{item['filename']}: {item['error'] or 'Prediction could not be completed.'}")

        successful_indices = [
            index for index, item in enumerate(batch_results)
            if item["valid"] and item["result"] is not None
        ]
        if successful_indices:
            selection_labels = []
            for index in successful_indices:
                filename = batch_results[index]["filename"]
                label = filename
                if label in selection_labels:
                    label = f"{filename} (upload {index + 1})"
                selection_labels.append(label)
            selected_label = st.selectbox(
                "Select an image to view its prediction:",
                selection_labels,
                key="batch_result_selector",
            )
            selected_index = successful_indices[selection_labels.index(selected_label)]
            selected_result = batch_results[selected_index]
            st.session_state["last_result"] = selected_result["result"]
            st.session_state["last_image"] = selected_result["image"]
            st.session_state["last_config"] = st.session_state.get(
                "batch_config", "Prediction configuration"
            )
            st.session_state["last_image_name"] = selected_result["filename"]
        else:
            if st.button("🗑️  Clear Uploaded Images and Start New Session", key="clear_batch_results_btn"):
                clear_prediction_session()
                navigate_to("🔍 Detection")
            st.stop()

    if "last_result" not in st.session_state or st.session_state["last_result"] is None:
        st.info("ℹ️ No prediction result is available yet. Please upload an image and run inference on the **🔍 Detection** page.")
        if st.button("👉  Go to Detection Page", key="goto_detect_empty"):
            navigate_to("🔍 Detection")
    else:
        result = st.session_state["last_result"]
        img = st.session_state["last_image"]
        config = st.session_state["last_config"]
        img_name = st.session_state.get("last_image_name", "Dermoscopic Image")

        pred = result["prediction"]
        mal_prob = result["malignant_prob"]
        ben_prob = result["benign_prob"]
        confidence = result["confidence"]
        proc_time = result["processing_time"]

        # --- Diagnostic Verdict Banner ---
        if pred == "BENIGN":
            st.markdown(f"""<div class="result-benign">
                <h2>✅ BENIGN LESION</h2>
                <p style="font-size:1.15rem; color:#065f46; margin:0;">
                    Classification: <strong>BENIGN</strong> &bull; Confidence: <strong>{confidence*100:.2f}%</strong>
                    &nbsp;|&nbsp;
                    Malignant Probability: <strong>{mal_prob*100:.2f}%</strong>
                </p>
                <p style="font-size:0.88rem; color:#047857; margin-top:6px;">
                    Features indicate low likelihood of malignancy based on {config}. Routine dermatological monitoring recommended.
                </p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="result-malignant">
                <h2>⚠️ MALIGNANT LESION DETECTED</h2>
                <p style="font-size:1.15rem; color:#991b1b; margin:0;">
                    Classification: <strong>MALIGNANT</strong> &bull; Confidence: <strong>{confidence*100:.2f}%</strong>
                    &nbsp;|&nbsp;
                    Malignant Probability: <strong>{mal_prob*100:.2f}%</strong>
                </p>
                <p style="font-size:0.88rem; color:#b91c1c; margin-top:6px;">
                    Dermoscopic features strongly indicate melanoma based on {config}. Immediate clinical evaluation strongly advised.
                </p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # --- High-level metrics row ---
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""<div class="metric-card">
                <h3>Selected Architecture</h3>
                <div class="value" style="font-size:1.0rem; color:#0f2b46;">{result['model_name']}</div>
                <div class="sub">Image: {img_name}</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="metric-card">
                <h3>Malignant Probability</h3>
                <div class="value" style="color:#ef4444;">{mal_prob*100:.2f}%</div>
                <div class="sub">Threshold &tau; = 50.00%</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""<div class="metric-card">
                <h3>Benign Probability</h3>
                <div class="value" style="color:#10b981;">{ben_prob*100:.2f}%</div>
                <div class="sub">Complementary probability</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""<div class="metric-card">
                <h3>Processing Time</h3>
                <div class="value" style="font-size:1.6rem; color:#0284c7;">{proc_time:.3f}s</div>
                <div class="sub">Inference execution time</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Visual display: Image + Probability Bar Chart ---
        col_img, col_chart = st.columns([1, 1], gap="large")
        with col_img:
            st.markdown("#### Input Lesion Image")
            st.image(img, caption=f"Analyzed Case: {img_name}", use_container_width=True)

        with col_chart:
            st.markdown("#### Prediction Probability Distribution")
            fig, ax = plt.subplots(figsize=(6, 3.5), facecolor="#ffffff")
            categories = ["Benign", "Malignant"]
            probabilities = [ben_prob * 100, mal_prob * 100]
            colors = ["#10b981", "#ef4444"]

            bars = ax.barh(categories, probabilities, color=colors, height=0.45, edgecolor="none")
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)", fontsize=10, fontweight="bold", color="#334155")
            ax.axvline(50, color="#94a3b8", linestyle="--", linewidth=1.2, label="Decision Threshold (50%)")

            for bar, val in zip(bars, probabilities):
                ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f}%", va="center", fontsize=11, fontweight="bold", color="#0f2b46")

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#cbd5e1")
            ax.spines["bottom"].set_color("#cbd5e1")
            ax.tick_params(colors="#475569", labelsize=10)
            ax.legend(loc="lower right", frameon=False, fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Architecture Details Section ---
        if config == "TriFuse-SV Feature Fusion Ensemble":
            st.markdown('<div class="section-header">TriFuse-SV Architecture Breakdown</div>', unsafe_allow_html=True)

            d1, d2, d3 = st.columns(3)
            with d1:
                st.markdown("""<div class="metric-card" style="text-align:left;">
                    <h3 style="text-align:center;">Deep Feature Extraction</h3>
                    <div style="font-size:0.88rem; line-height:1.9; color:#334155;">
                        &bull; <strong>EfficientNetB0:</strong> <span class="pill">1,280 dims</span><br>
                        &bull; <strong>ResNet50:</strong> <span class="pill">2,048 dims</span><br>
                        &bull; <strong>VGG16:</strong> <span class="pill">512 dims</span> <em>(paper)</em> / <span class="pill">25,088 dims</span> <em>(pooled map)</em><br>
                        &bull; <strong>Total Fused Feature Dimension:</strong> <strong>3,840</strong> <em>(paper)</em> / <strong>28,416</strong> <em>(full map)</em>
                    </div>
                </div>""", unsafe_allow_html=True)
            with d2:
                st.markdown(f"""<div class="metric-card" style="text-align:left;">
                    <h3 style="text-align:center;">Preprocessing & Reduction</h3>
                    <div style="font-size:0.88rem; line-height:1.9; color:#334155;">
                        &bull; <strong>StandardScaler:</strong> Zero-mean unit-variance normalization<br>
                        &bull; <strong>Dimensionality Reduction:</strong> Principal Component Analysis<br>
                        &bull; <strong>PCA Components:</strong> <span class="pill">{result.get('pca_dim', 256)} components</span><br>
                        &bull; Preserves maximum orthogonal variance across the combined feature space.
                    </div>
                </div>""", unsafe_allow_html=True)
            with d3:
                st.markdown("""<div class="metric-card" style="text-align:left;">
                    <h3 style="text-align:center;">Soft Voting Ensemble</h3>
                    <div style="font-size:0.88rem; line-height:1.9; color:#334155;">
                        &bull; <strong>Random Forest:</strong> 300 estimators, max depth 20<br>
                        &bull; <strong>XGBoost:</strong> 300 trees, max depth 6, lr 0.1<br>
                        &bull; <strong>Logistic Regression:</strong> C=1.0, max iter 1000<br>
                        &bull; <strong>Combination Rule:</strong> Equal-weight soft probability voting
                    </div>
                </div>""", unsafe_allow_html=True)

        else:
            st.markdown('<div class="section-header">EfficientNetB0 + Test-Time Augmentation Breakdown</div>', unsafe_allow_html=True)
            ind = result.get("individual_probs", {})
            if ind:
                st.markdown("##### Individual View Probabilities across 4 Transformations")
                cols = st.columns(4)

                raw_img = img.resize((224, 224))
                aug_imgs = {
                    "Original": raw_img,
                    "Horizontal Flip": raw_img.transpose(Image.FLIP_LEFT_RIGHT),
                    "Vertical Flip": raw_img.transpose(Image.FLIP_TOP_BOTTOM),
                    "90° Rotation": raw_img.transpose(Image.ROTATE_90),
                }

                for i, (aug_name, probs) in enumerate(ind.items()):
                    with cols[i]:
                        m_p = probs["malignant"] * 100
                        b_p = probs["benign"] * 100
                        st.image(aug_imgs[aug_name], caption=aug_name, use_container_width=True)
                        st.markdown(f"""<div class="metric-card" style="padding:14px; margin-top:6px;">
                            <h3 style="font-size:0.75rem;">{aug_name}</h3>
                            <div style="font-size:0.82rem; line-height:1.7;">
                                Malignant: <strong style="color:#ef4444;">{m_p:.2f}%</strong><br>
                                Benign: <strong style="color:#10b981;">{b_p:.2f}%</strong>
                            </div>
                        </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"""<div class="info-box">
                    <strong>TTA Averaging Formula:</strong> P(Malignant) = (P_orig + P_hflip + P_vflip + P_rot90) / 4 = <strong>{mal_prob*100:.2f}%</strong><br>
                    <strong>Decision Threshold:</strong> &tau; = 0.50 &rarr; <strong>Final Prediction: {pred}</strong>
                </div>""", unsafe_allow_html=True)

        # Action Buttons
        st.markdown("<br>", unsafe_allow_html=True)
        btn_c1, btn_c2 = st.columns([1, 1])
        with btn_c1:
            if st.button("🔄  Analyze Another Image", use_container_width=True, key="res_another_btn"):
                clear_prediction_session()
                navigate_to("🔍 Detection")
        with btn_c2:
            if st.button("📈  View Offline Performance Benchmarks", use_container_width=True, key="res_perf_btn"):
                navigate_to("📈 Performance")

        st.markdown("<br>", unsafe_allow_html=True)
        st.warning(
            "⚠️ **Disclaimer:** This application is an academic research prototype and is not intended to replace professional medical diagnosis. Always consult a qualified dermatologist for clinical evaluation."
        )


# ============================= PAGE: ABOUT ================================
elif page == "ℹ️ About Project":
    st.markdown('<div class="section-header">ℹ️ Project Architecture &amp; Methodology</div>', unsafe_allow_html=True)

    st.markdown("""<div class="info-box">
        <strong>Research Title:</strong> Melanoma Detection Using Deep Feature Fusion and Soft Voting Ensemble<br>
        <strong>Proposed Framework:</strong> TriFuse-SV (Tri-backbone Feature Fusion with Soft Voting)
    </div>""", unsafe_allow_html=True)

    st.markdown("### Abstract")
    st.markdown("""
    Melanoma is the most lethal variant of skin cancer, yet early diagnosis dramatically improves 5-year survival rates.
    This research develops **TriFuse-SV**, a deep learning framework designed to eliminate single-model bias by capturing
    heterogeneous visual characteristics from three distinct deep convolutional neural network architectures:
    **EfficientNetB0**, **ResNet50**, and **VGG16**.

    Extracted features are fused, normalized via `StandardScaler`, and projected into a compact 256-dimensional space
    using `Principal Component Analysis (PCA)`. Classification is performed by an equal-weight **Soft Voting Ensemble**
    integrating Random Forest, XGBoost, and Logistic Regression. In parallel, an alternative configuration utilizing
    **EfficientNetB0 with Test-Time Augmentation (TTA)** is evaluated to demonstrate the benefits of geometric invariance.
    """)

    st.markdown("### Motivation & Objectives")
    st.markdown("""
    - **Clinical Urgency:** Melanoma causes over 75% of skin cancer deaths despite representing a minority of skin malignancies.
    - **Inter-Observer Variability:** Dermoscopic visual inspection has subjective diagnostic variance among clinicians.
    - **Complementary Representations:** Individual CNN backbones capture different spatial and semantic hierarchies (EfficientNet optimizes compound scaling, ResNet captures residual mappings, VGG provides localized textural filters).
    - **Ensemble Robustness:** Soft voting over heterogeneous classifiers combines linear separation, tree-based bagging, and gradient boosting for balanced generalization.
    """)

    st.markdown("### Technical Methodology")
    m_col1, m_col2 = st.columns(2, gap="large")

    with m_col1:
        st.markdown("#### TriFuse-SV Pipeline")
        st.markdown("""
        1. **Image Preprocessing:**
           - Resized to **224 &times; 224** RGB pixels.
           - Normalized using ImageNet channel statistics:
             - Mean: `[0.485, 0.456, 0.406]`
             - Std: `[0.229, 0.224, 0.225]`
        2. **Backbone Feature Extraction:**
           - **EfficientNetB0:** Fine-tuned on melanoma dataset, classifier removed &rarr; **1,280** features.
           - **ResNet50:** Pretrained ImageNet weights, frozen, fc layer removed &rarr; **2,048** features.
           - **VGG16:** Pretrained ImageNet weights, frozen, final convolution/pooling block &rarr; **25,088** features (flattened pooled representation).
        3. **Standardization & Dimensionality Reduction:**
           - Fused concatenated feature vector standardized with `StandardScaler`.
           - `PCA` reduces dimension to **256** principal components preserving high variance.
        4. **Soft Voting Ensemble:**
           - Random Forest (300 estimators, max depth 20)
           - XGBoost (300 estimators, max depth 6, learning rate 0.1)
           - Logistic Regression (C=1.0, max iter 1000)
           - Averaged malignant probability thresholded at **&tau; = 0.50**.
        """)

    with m_col2:
        st.markdown("#### EfficientNetB0 + Test-Time Augmentation")
        st.markdown("""
        1. **Model Backbone:**
           - Fine-tuned EfficientNetB0 with custom 2-class classification head (`Dropout(0.4) + Linear(1280, 2)`).
        2. **Four-View Geometric Transformations:**
           - **View 1:** Original unaugmented image
           - **View 2:** Horizontal mirror flip
           - **View 3:** Vertical mirror flip
           - **View 4:** 90-degree clockwise rotation
        3. **Softmax Probability Averaging:**
           - Each augmented view is independently inferred through the model.
           - Softmax class vectors are computed and averaged:
             $$\\bar{P} = \\frac{1}{4} \\sum_{i=1}^4 P_i$$
        4. **Decision Boundary:**
           - Prediction = **MALIGNANT** if $\\bar{P}(\\text{malignant}) \\ge 0.50$, else **BENIGN**.
        """)

    st.markdown("### System Architecture Diagram")
    st.markdown("""
    ```
    ┌────────────────────────────────────────────────────────┐
    │              Input Dermoscopic Image (224x224)         │
    └───────────────────────────┬────────────────────────────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
  ┌───────────────┐      ┌──────────────┐      ┌──────────────┐
  │ EfficientNetB0│      │   ResNet50   │      │    VGG16     │
  │  (1,280 dims) │      │ (2,048 dims) │      │(25,088 dims) │
  └───────┬───────┘      └──────┬───────┘      └──────┬───────┘
          │                     │                     │
          └─────────────────────┼─────────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │ Feature Concatenation (28,416-d)│
               └────────────────┬────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │    StandardScaler Transform     │
               └────────────────┬────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │   PCA (256 Principal Comps)     │
               └────────────────┬────────────────┘
                                ▼
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
  ┌──────────────┐       ┌──────────────┐       ┌──────────────┐
  │Random Forest │       │   XGBoost    │       │Logistic Reg. │
  └───────┬──────┘       └──────┬───────┘       └──────┬───────┘
          │                     │                      │
          └─────────────────────┼──────────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │ Equal-Weight Soft Probability   │
               │   Voting Ensemble (P_avg)       │
               └────────────────┬────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │  Threshold Decision (tau = 0.5) │
               │     BENIGN vs. MALIGNANT        │
               └─────────────────────────────────┘
    ```
    """)

    st.markdown("### Limitations & Scope")
    st.markdown("""
    - **Dataset Scope:** Trained and benchmarked on dermoscopic lesion datasets; external validation across varied ethnicities, camera sensors, and clinical illumination conditions is recommended.
    - **Binary Classification:** Focuses strictly on distinguishing benign lesions from malignant melanoma; it does not sub-classify other dermatologic conditions (e.g., basal cell carcinoma, seborrheic keratosis).
    - **Regulatory Notice:** This application represents an academic research implementation and is not cleared as a medical device for standalone diagnostic decision-making.
    """)


# ============================= PAGE: PERFORMANCE ==========================
elif page == "📈 Performance":
    st.markdown('<div class="section-header">📈 Experimental Evaluation &amp; Benchmarks</div>', unsafe_allow_html=True)

    st.markdown("""<div class="info-box">
        <strong>Evaluation Note:</strong> The figures below are exact <strong>offline test-set results</strong>
        reported in the research paper evaluated on a held-out test cohort of <strong>1,000 dermoscopic images</strong>.
        They reflect offline experimental validation and not live runtime telemetry.
    </div>""", unsafe_allow_html=True)

    # Metric Cards
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("""<div class="metric-card" style="border-top:4px solid #0284c7;">
            <h3>TriFuse-SV Feature Fusion Ensemble</h3>
            <div class="value" style="color:#0284c7;">92.40%</div>
            <div class="sub"><strong>924</strong> Correct &bull; <strong>76</strong> Incorrect (out of 1,000 test cases)</div>
        </div>""", unsafe_allow_html=True)
    with p2:
        st.markdown("""<div class="metric-card" style="border-top:4px solid #10b981;">
            <h3>EfficientNetB0 + Test-Time Augmentation</h3>
            <div class="value" style="color:#10b981;">93.00%</div>
            <div class="sub"><strong>930</strong> Correct &bull; <strong>70</strong> Incorrect (out of 1,000 test cases)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns(2, gap="large")

    with ch1:
        st.markdown("#### Test-Set Accuracy Comparison")
        fig, ax = plt.subplots(figsize=(5, 3.5), facecolor="#ffffff")
        models_labels = ["TriFuse-SV\nEnsemble", "EfficientNetB0\n+ TTA"]
        acc_values = [92.40, 93.00]
        colors_bar = ["#0284c7", "#10b981"]

        bars = ax.bar(models_labels, acc_values, color=colors_bar, width=0.45, edgecolor="none")
        ax.set_ylim(85, 100)
        ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold", color="#334155")

        for bar, val in zip(bars, acc_values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.2f}%", ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color="#0f2b46")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(colors="#475569", labelsize=10)
        ax.yaxis.grid(True, linestyle=":", alpha=0.6, color="#cbd5e1")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch2:
        st.markdown("#### Prediction Correctness Breakdown (N=1,000)")
        fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6, 3.5), facecolor="#ffffff")

        # TriFuse
        ax_a.pie(
            [924, 76],
            labels=["Correct", "Error"],
            colors=["#0284c7", "#e2e8f0"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 9, "color": "#0f2b46", "fontweight": "500"},
            wedgeprops={"edgecolor": "#ffffff", "linewidth": 2},
        )
        ax_a.set_title("TriFuse-SV\n(924 / 76)", fontsize=10, fontweight="bold", color="#0f2b46")

        # EffNet+TTA
        ax_b.pie(
            [930, 70],
            labels=["Correct", "Error"],
            colors=["#10b981", "#e2e8f0"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 9, "color": "#0f2b46", "fontweight": "500"},
            wedgeprops={"edgecolor": "#ffffff", "linewidth": 2},
        )
        ax_b.set_title("EfficientNetB0+TTA\n(930 / 70)", fontsize=10, fontweight="bold", color="#0f2b46")

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("<br>", unsafe_allow_html=True)

    # Detailed Summary Table & Findings
    st.markdown("#### Performance Summary Table")
    st.markdown("""
    | Configuration | Backbone Architecture | Classifier / Inference Method | Correct Cases | Incorrect Cases | Test Accuracy |
    |---|---|---|---|---|---|
    | **TriFuse-SV** | EfficientNetB0 + ResNet50 + VGG16 | Soft Voting (RF + XGBoost + Logistic Regression) | 924 / 1,000 | 76 / 1,000 | **92.40%** |
    | **EfficientNetB0 + TTA** | EfficientNetB0 (fine-tuned) | 4-View Test-Time Augmentation Averaging | 930 / 1,000 | 70 / 1,000 | **93.00%** |
    """)

    st.markdown("#### Academic Interpretation")
    st.markdown("""
    - **Balanced Ensembling:** TriFuse-SV achieves **92.40%** accuracy by leveraging three heterogeneous CNN backbones. The multi-backbone fusion captures multi-scale textural, edge, and contextual cues that single models frequently overlook.
    - **Invariance via TTA:** EfficientNetB0 + TTA attains **93.00%** accuracy, demonstrating that test-time rotational and reflectional averaging effectively smooths boundary uncertainties and prevents orientation-sensitive misclassifications.
    - **Consistency Across Evaluations:** Both configurations exhibit high diagnostic fidelity (>92% test accuracy), providing clinician-assistive tools with complementary operational benefits: multi-feature explainability (TriFuse-SV) and rapid rotational robustness (EfficientNetB0 + TTA).
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    col_pbtn = st.columns([1, 1, 1])
    with col_pbtn[1]:
        if st.button("🚀  Go to Detection Page", use_container_width=True, key="perf_goto_detect"):
            navigate_to("🔍 Detection")
