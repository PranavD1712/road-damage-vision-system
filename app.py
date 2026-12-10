
import streamlit as st
import pandas as pd
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import io

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Road Damage Vision System",
    page_icon="🚧",
    layout="wide"
)

# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .sub-title {
        color: #9CA3AF;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.15);
    }

    .class-description {
        font-size: 14px;
        color: #9CA3AF;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">Road Damage Vision System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-powered road damage detection and localization '
    'using YOLO11n'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================================
# 4. MODEL LOADING
# ==================================================

MODEL_PATH = Path(__file__).parent / "models" / "best.pt"


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
    st.success("YOLO11n model loaded successfully.")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# 5. DAMAGE CLASS INFORMATION
# ==================================================

damage_descriptions = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole"
}

# ==================================================
# 6. SIDEBAR SETTINGS
# ==================================================

st.sidebar.title("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

image_size = st.sidebar.selectbox(
    "Image Size",
    options=[416, 512, 640],
    index=2
)

st.sidebar.divider()

st.sidebar.subheader("Damage Classes")

for class_id, description in damage_descriptions.items():

    st.sidebar.markdown(
        f"**{class_id}**"
        f"<br><span class='class-description'>"
        f"{description}</span>",
        unsafe_allow_html=True
    )

st.sidebar.divider()

st.sidebar.caption(
    "Model: YOLO11n | Inference: CPU"
)

# ==================================================
# 7. IMAGE UPLOAD
# ==================================================

st.markdown(
    '<div class="section-title">Upload Road Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a road image",
    type=["jpg", "jpeg", "png"]
)

# ==================================================
# 8. IMAGE PREDICTION
# ==================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    if st.button(
        "Detect Road Damage",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing road image..."):

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=image_size,
                device="cpu",
                verbose=False
            )

            result = results[0]

            # Convert BGR prediction image to RGB
            annotated_array = result.plot()[:, :, ::-1]

            annotated_image = Image.fromarray(
                annotated_array
            )

            # ==================================================
            # 9. EXTRACT DETECTIONS
            # ==================================================

            detection_data = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    class_name = model.names[class_id]

                    confidence_score = float(box.conf[0])

                    x1, y1, x2, y2 = (
                        box.xyxy[0].tolist()
                    )

                    detection_data.append({

                        "Damage Class": class_name,

                        "Damage Type": damage_descriptions.get(
                            class_name,
                            "Unknown"
                        ),

                        "Confidence": round(
                            confidence_score, 4
                        ),

                        "X1": round(x1, 2),
                        "Y1": round(y1, 2),
                        "X2": round(x2, 2),
                        "Y2": round(y2, 2)

                    })

            # ==================================================
            # 10. SAVE RESULTS IN SESSION STATE
            # ==================================================

            st.session_state["prediction"] = {
                "original": image.copy(),
                "annotated": annotated_image,
                "detections": detection_data,
                "filename": uploaded_file.name
            }


# ==================================================
# 11. DISPLAY PREDICTION RESULTS
# ==================================================

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]

    annotated_image = prediction["annotated"]

    detection_data = prediction["detections"]

    total_detections = len(detection_data)

    df = pd.DataFrame(detection_data)

    st.divider()

    st.markdown(
        '<div class="section-title">Detection Overview</div>',
        unsafe_allow_html=True
    )

    # ==================================================
    # 12. METRICS
    # ==================================================

    detected_classes = (
        df["Damage Class"].nunique()
        if total_detections > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Detections",
        total_detections
    )

    col2.metric(
        "Damage Classes Found",
        detected_classes
    )

    col3.metric(
        "Confidence Threshold",
        f"{confidence:.2f}"
    )

    # ==================================================
    # 13. IMAGE COMPARISON
    # ==================================================

    st.markdown(
        '<div class="section-title">Visual Detection Results</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            prediction["original"],
            caption="Original Road Image",
            use_container_width=True
        )

    with col2:

        st.image(
            annotated_image,
            caption="Detected Road Damage",
            use_container_width=True
        )

    # ==================================================
    # 14. DAMAGE CLASS SUMMARY
    # ==================================================

    st.markdown(
        '<div class="section-title">Damage Class Summary</div>',
        unsafe_allow_html=True
    )

    if total_detections > 0:

        class_summary = (
            df.groupby(
                ["Damage Class", "Damage Type"]
            )
            .size()
            .reset_index(name="Count")
        )

        st.dataframe(
            class_summary,
            use_container_width=True,
            hide_index=True
        )

        # ==================================================
        # 15. INDIVIDUAL DETECTIONS
        # ==================================================

        st.markdown(
            '<div class="section-title">Individual Detections</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # ==================================================
        # 16. DOWNLOAD RESULTS
        # ==================================================

        st.markdown(
            '<div class="section-title">Download Results</div>',
            unsafe_allow_html=True
        )

        image_buffer = io.BytesIO()

        annotated_image.save(
            image_buffer,
            format="PNG"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Annotated Image",
                data=image_buffer.getvalue(),
                file_name="road_damage_detection.png",
                mime="image/png",
                use_container_width=True
            )

        with col2:

            csv_data = df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Detection Report",
                data=csv_data,
                file_name="road_damage_report.csv",
                mime="text/csv",
                use_container_width=True
            )

    else:

        st.warning(
            "No road damage detected at the selected "
            "confidence threshold."
        )

else:

    st.info(
        "Upload a road image and click Detect Road Damage "
        "to view the prediction results."
    )
