
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import numpy as np
import io
import zipfile
import os

# -----------------------------------
# Page configuration
# -----------------------------------
st.set_page_config(
    page_title="Bee Detection",
    page_icon="🐝",
    layout="wide"
)

# -----------------------------------
# Custom styling
# -----------------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        color: #888888;
        font-size: 17px;
        margin-bottom: 25px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Load model
# -----------------------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# -----------------------------------
# Header
# -----------------------------------
st.markdown(
    '<p class="main-title">🐝 Bee Detection</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'An object detection application powered by your trained YOLO11 model.'
    '</p>',
    unsafe_allow_html=True
)

# -----------------------------------
# Sidebar settings
# -----------------------------------
with st.sidebar:
    st.header("Detection Settings")

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum confidence required to keep a detection."
    )

    image_size = st.select_slider(
        "Image size",
        options=[320, 480, 640, 800, 1024],
        value=640
    )

    iou_threshold = st.slider(
        "IoU threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.7,
        step=0.05,
        help="Controls non-maximum suppression."
    )

    st.divider()
    st.caption("Model: YOLO11s")
    st.caption("Weights: best.pt")

# -----------------------------------
# Sample image state
# -----------------------------------
if "use_sample" not in st.session_state:
    st.session_state.use_sample = False

sample_path = "sample_bees.jpg"

# -----------------------------------
# Upload images or use sample
# -----------------------------------
st.subheader("Try Bee Detection")

upload_col, sample_col = st.columns([2, 1])

with upload_col:
    uploaded_files = st.file_uploader(
        "Upload your own images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

with sample_col:
    st.write("**Try an example**")

    if st.button("Use Sample Image", use_container_width=True):
        if os.path.exists(sample_path):
            st.session_state.use_sample = True
        else:
            st.error(
                "Sample image not found. "
                "Place sample_bees.jpg next to app.py."
            )

    if st.session_state.use_sample:
        st.success("Sample image selected.")

        if st.button("Clear Sample", use_container_width=True):
            st.session_state.use_sample = False
            st.rerun()

# -----------------------------------
# Prepare images for detection
# -----------------------------------
images_to_process = []

# Add uploaded images
if uploaded_files:
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file).convert("RGB")

        images_to_process.append({
            "name": uploaded_file.name,
            "image": image
        })

# Add sample image if selected
if st.session_state.use_sample:
    if os.path.exists(sample_path):
        sample_image = Image.open(sample_path).convert("RGB")

        images_to_process.append({
            "name": "sample_bees.jpg",
            "image": sample_image
        })

# -----------------------------------
# Display selected images
# -----------------------------------
if images_to_process:

    st.info(
        f"{len(images_to_process)} image(s) ready for detection."
    )

    with st.expander("Preview selected images"):
        preview_columns = st.columns(
            min(len(images_to_process), 3)
        )

        for index, item in enumerate(images_to_process):
            with preview_columns[index % len(preview_columns)]:
                st.image(
                    item["image"],
                    caption=item["name"],
                    use_container_width=True
                )

    # -----------------------------------
    # Run detection
    # -----------------------------------
    if st.button("Run Bee Detection", type="primary"):

        all_detection_rows = []
        image_results = []
        total_bees = 0
        all_confidences = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        for index, item in enumerate(images_to_process):

            image_name = item["name"]
            image = item["image"]

            status_text.text(
                f"Processing {image_name}..."
            )

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=image_size,
                iou=iou_threshold,
                verbose=False
            )

            result = results[0]

            # Plot bounding boxes
            annotated_array = result.plot()

            # Convert BGR to RGB
            annotated_array = annotated_array[:, :, ::-1]

            annotated_image = Image.fromarray(
                annotated_array.astype(np.uint8)
            )

            boxes = result.boxes
            detection_count = len(boxes)

            total_bees += detection_count
            image_confidences = []

            # -----------------------------------
            # Extract detection details
            # -----------------------------------
            for box in boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                score = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                image_confidences.append(score)
                all_confidences.append(score)

                all_detection_rows.append({
                    "Image": image_name,
                    "Class": class_name,
                    "Confidence": round(score, 4),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2)
                })

            image_results.append({
                "name": image_name,
                "original": image,
                "annotated": annotated_image,
                "count": detection_count,
                "confidences": image_confidences
            })

            progress_bar.progress(
                (index + 1) / len(images_to_process)
            )

        # -----------------------------------
        # Clear sample after processing
        # -----------------------------------
        st.session_state.use_sample = False

        status_text.success("Detection completed!")

        # -----------------------------------
        # Overall statistics
        # -----------------------------------
        average_confidence = (
            np.mean(all_confidences)
            if all_confidences
            else 0
        )

        st.header("Detection Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Images Processed",
            len(images_to_process)
        )

        col2.metric(
            "Total Objects Detected",
            total_bees
        )

        col3.metric(
            "Average Confidence",
            f"{average_confidence:.1%}"
        )

        col4.metric(
            "Images with Detections",
            sum(
                item["count"] > 0
                for item in image_results
            )
        )

        # -----------------------------------
        # Display results
        # -----------------------------------
        st.header("Image Results")

        for item in image_results:

            with st.expander(
                f"{item['name']} — "
                f"{item['count']} detection(s)",
                expanded=True
            ):

                left, right = st.columns(2)

                with left:
                    st.image(
                        item["original"],
                        caption="Original Image",
                        use_container_width=True
                    )

                with right:
                    st.image(
                        item["annotated"],
                        caption="Detected Bees",
                        use_container_width=True
                    )

                if item["confidences"]:
                    st.write(
                        "Average confidence:",
                        f"{np.mean(item['confidences']):.2%}"
                    )
                else:
                    st.info("No objects detected in this image.")

        # -----------------------------------
        # Detection table
        # -----------------------------------
        st.header("Detection Details")

        detection_df = pd.DataFrame(
            all_detection_rows,
            columns=[
                "Image",
                "Class",
                "Confidence",
                "X1",
                "Y1",
                "X2",
                "Y2"
            ]
        )

        if not detection_df.empty:
            st.dataframe(
                detection_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("No detections were found.")

        # -----------------------------------
        # Download CSV report
        # -----------------------------------
        csv_data = detection_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Detection Report (CSV)",
            data=csv_data,
            file_name="bee_detection_report.csv",
            mime="text/csv"
        )

        # -----------------------------------
        # Download annotated images as ZIP
        # -----------------------------------
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(
            zip_buffer,
            "w",
            zipfile.ZIP_DEFLATED
        ) as zip_file:

            for index, item in enumerate(image_results):

                image_buffer = io.BytesIO()

                item["annotated"].save(
                    image_buffer,
                    format="PNG"
                )

                # Avoid duplicate filenames in the ZIP
                safe_name = os.path.splitext(
                    item["name"]
                )[0]

                zip_file.writestr(
                    f"{index + 1}_{safe_name}_detected.png",
                    image_buffer.getvalue()
                )

        st.download_button(
            label="Download Annotated Images (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="bee_detection_results.zip",
            mime="application/zip"
        )

else:
    st.info(
        "Upload one or more images, or select the sample image "
        "to start detecting bees."
    )
