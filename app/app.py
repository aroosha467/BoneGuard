from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image



# PROJECT PATHS


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATHS = {
    "CNN": MODEL_DIR / "best_cnn.keras",
    "VGG16": MODEL_DIR / "best_vgg16.keras",
    "ResNet50": MODEL_DIR / "best_resnet50.keras"
}


# PAGE CONFIGURATION


st.set_page_config(
    page_title="BoneGuard | AI Detection",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F1F6FA;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102B46;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main heading */
.brand-title {
    font-size: 43px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: 1px;
}

.brand-subtitle {
    color: #D0E5F2;
    font-size: 16px;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #102B46, #176477);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 30px;
    box-shadow: 0 6px 20px rgba(16, 43, 70, 0.12);
}

/* Section headings */
.section-title {
    color: #153B5A;
    font-size: 25px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* Cards */
.info-card {
    background: #FFFFFF;
    border: 1px solid #DCE8EF;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(20, 50, 75, 0.05);
}

/* Prediction */
.result-card {
    background: #FFFFFF;
    border-radius: 15px;
    padding: 24px;
    border: 1px solid #DCE8EF;
    margin-top: 15px;
}

.fracture-result {
    background: #FFF0F0;
    color: #B42332;
    padding: 15px;
    border-radius: 10px;
    font-size: 21px;
    font-weight: 750;
}

.normal-result {
    background: #E3F7EF;
    color: #087653;
    padding: 15px;
    border-radius: 10px;
    font-size: 21px;
    font-weight: 750;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #126B78, #159A91);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 20px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #10596B;
    color: white;
    border: none;
}

/* Selectbox */
.stSelectbox > div > div {
    border-radius: 9px;
}

/* Upload */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #80AAB8;
    border-radius: 12px;
    padding: 12px;
}

/* Captions */
.footer-text {
    color: #71869A;
    text-align: center;
    font-size: 13px;
    padding-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    if model_name == "CNN":

        image_array = image_array / 255.0

    elif model_name == "VGG16":

        image_array = tf.keras.applications.vgg16.preprocess_input(
            image_array
        )

    elif model_name == "ResNet50":

        image_array = tf.keras.applications.resnet50.preprocess_input(
            image_array
        )

    return image_array


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="brand-title">🦴 BoneGuard</div>
    <div class="brand-subtitle">
        AI-Powered Bone Fracture Detection System
    </div>
    <br>
    <div style="color:#FFFFFF; font-size:14px;">
        Intelligent X-ray image classification using Deep Learning
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🦴 BoneGuard")

    st.caption("AI FRACTURE DETECTION")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Home")
    st.markdown("🔬 Fracture Analysis")
    st.markdown("📊 Model Comparison")

    st.divider()

    st.markdown("### Available Models")
    st.markdown("• CNN")
    st.markdown("• VGG16")
    st.markdown("• ResNet50")

    st.divider()

    st.caption("BoneGuard AI Prototype")


# ==========================================
# MODEL SELECTION
# ==========================================

st.markdown(
    '<div class="section-title">01. Select Deep Learning Model</div>',
    unsafe_allow_html=True
)

model_col, description_col = st.columns([2, 1])

with model_col:

    selected_model = st.selectbox(
        "Choose your model",
        ["CNN", "VGG16", "ResNet50"]
    )

with description_col:

    st.markdown(
        f"""
        <div class="info-card">
            <div style="color:#71869A;font-size:13px;">
                SELECTED MODEL
            </div>
            <div style="color:#126B78;font-size:23px;font-weight:800;">
                {selected_model}
            </div>
            <div style="color:#71869A;font-size:12px;">
                Deep Learning Classifier
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.write("")


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">02. Upload X-ray Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload an X-ray image (JPG, JPEG or PNG)",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# IMAGE PREVIEW AND ANALYSIS
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_col, analysis_col = st.columns([1.2, 1])

    with image_col:

        st.markdown("### X-ray Preview")

        st.image(
            image,
            caption="Uploaded X-ray Image",
            use_container_width=True
        )

    with analysis_col:

        st.markdown("### Analysis Details")

        st.markdown(
            f"""
            <div class="info-card">
                <p style="color:#71869A;font-size:13px;">
                    SELECTED MODEL
                </p>
                <h2 style="color:#126B78;margin-top:-8px;">
                    {selected_model}
                </h2>
                <p style="color:#52677D;">
                    Image Size: 224 × 224
                </p>
                <p style="color:#52677D;">
                    Classification: Binary
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        analyze_button = st.button(
            "🔍 Analyze X-ray",
            type="primary"
        )

    # ======================================
    # PREDICTION
    # ======================================

    if analyze_button:

        model_path = MODEL_PATHS[selected_model]

        if not model_path.exists():

            st.error(
                f"Model file not found: {model_path}"
            )

        else:

            try:

                with st.spinner(
                    f"Loading {selected_model} and analyzing image..."
                ):

                    model = load_model(str(model_path))

                    processed_image = preprocess_image(
                        image,
                        selected_model
                    )

                    prediction = model.predict(
                        processed_image,
                        verbose=0
                    )

                    # Dataset class order:
                    # 0 = fractured
                    # 1 = not fractured
                    not_fractured_probability = float(
                        prediction[0][0]
                    )

                    fractured_probability = (
                        1.0 - not_fractured_probability
                    )

                # ==================================
                # RESULT DISPLAY
                # ==================================

                st.divider()

                st.markdown(
                    '<div class="section-title">03. Prediction Result</div>',
                    unsafe_allow_html=True
                )

                if fractured_probability >= 0.5:

                    st.markdown(
                        """
                        <div class="fracture-result">
                            ⚠️ Prediction: Fractured
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        """
                        <div class="normal-result">
                            ✓ Prediction: Not Fractured
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("")

                # Confidence columns
                confidence_col1, confidence_col2 = st.columns(2)

                with confidence_col1:

                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div style="color:#71869A;font-size:13px;">
                                FRACTURED
                            </div>
                            <h2 style="color:#B42332;">
                                {fractured_probability * 100:.2f}%
                            </h2>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with confidence_col2:

                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div style="color:#71869A;font-size:13px;">
                                NOT FRACTURED
                            </div>
                            <h2 style="color:#087653;">
                                {not_fractured_probability * 100:.2f}%
                            </h2>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("")

                st.markdown("### Confidence Distribution")

                st.progress(fractured_probability)

                st.caption(
                    "Fractured probability shown above."
                )

                st.info(
                    f"Prediction generated using {selected_model}."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        © 2026 BoneGuard | AI-Based Bone Fracture Detection<br>
        Educational prototype — not a substitute for professional medical diagnosis.
    </div>
    """,
    unsafe_allow_html=True
)
