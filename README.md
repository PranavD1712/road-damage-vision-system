# Road Damage Vision System

A Computer Vision and Deep Learning project focused on detecting and localizing road damage using **YOLO11n (You Only Look Once)**. The project implements an end-to-end object detection workflow, from dataset analysis and annotation preprocessing to model training, evaluation, and interactive application development using Streamlit.

The system detects four categories of road damage from images: longitudinal cracks, transverse cracks, alligator cracks, and potholes. It uses bounding-box predictions to identify the location and category of detected damage.

## 1. Project Overview

Road damage is a common problem that affects road quality, transportation safety, and vehicle maintenance. Manual road inspection can be time-consuming, making automated detection systems useful for identifying and locating damaged road surfaces.

This project explores an automated road damage detection approach using deep learning-based object detection.

The **RDD2022 (Road Damage Dataset 2022)** was used to develop the detection system. The original dataset contains road images with XML-based annotations collected from multiple countries.

The project follows a complete computer vision workflow:

- Dataset exploration and statistical analysis.
- XML annotation inspection and validation.
- Identification of empty and invalid annotations.
- Selection of relevant road damage categories.
- Conversion of Pascal VOC annotations into YOLO format.
- Dataset preparation and splitting.
- YOLO11n model training.
- Model evaluation and performance analysis.
- Development of an interactive Streamlit application.
- Local model inference and prediction visualization.

### Project Objectives

- Develop an object detection model for identifying road damage.
- Detect multiple damage categories within a single image.
- Localize detected damage using bounding boxes.
- Analyze model performance using standard object detection metrics.
- Build an interactive application for image-based predictions.

## 2. Supported Road Damage Categories

The project focuses on four damage categories from the RDD2022 dataset.

| Class ID | Damage Category | Description |
|---|---|---|
| D00 | Longitudinal Crack | Cracks running along the direction of the road. |
| D10 | Transverse Crack | Cracks running across the direction of the road. |
| D20 | Alligator Crack | Interconnected cracks forming a pattern resembling alligator skin. |
| D40 | Pothole | A cavity or hole in the road surface. |

Other annotation categories from the original dataset were excluded from this particular implementation.

## 3. Dataset

**Dataset:** RDD2022 (Road Damage Dataset 2022)

The original dataset contains road images and corresponding Pascal VOC XML annotations.

### Dataset Analysis and Preprocessing

Before training, the original dataset was inspected and analyzed to understand its annotation structure and identify potential data quality issues.

The following operations were performed:

**1. Annotation Inspection**
- Examined XML annotation files.
- Extracted image dimensions and object information.
- Analyzed the distribution of damage categories.
- Identified empty XML annotation files.

**2. Annotation Validation**
- Checked bounding-box coordinates.
- Identified invalid and out-of-image bounding boxes.
- Validated bounding-box dimensions.
- Examined image dimensions against XML annotations.

**3. Target Category Selection**

Selected four target categories:

- D00
- D10
- D20
- D40

**4. Annotation Conversion**

Converted Pascal VOC XML annotations into YOLO object detection format.

The conversion included:
- Mapping damage categories to class IDs.
- Converting bounding-box coordinates into normalized YOLO format.
- Validating normalized coordinates.

**5. Dataset Preparation**
- Generated a processed dataset manifest.
- Organized images and labels into YOLO directory structure.
- Created training, validation, and testing splits.
- Verified image-label correspondence.
- Checked the processed dataset for invalid labels and missing files.

### Processed Dataset Statistics

| Metric | Count |
|---|---:|
| Total images | 19,220 |
| Total bounding boxes | 45,589 |
| Training images | 13,454 |
| Validation images | 2,883 |
| Testing images | 2,883 |

The dataset was divided into three subsets for model development and evaluation.

## 4. Model Architecture

**Model:** YOLO11n (YOLO11 Nano)

YOLO11n was selected as the object detection architecture because it is a lightweight model designed for efficient inference.

The model performs object detection by predicting:
- Object locations using bounding boxes.
- Object categories.
- Confidence scores for individual detections.

The trained model supports the four selected road damage categories.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Image size | 640 × 640 |
| Batch size | 16 |
| Training epochs | 50 |
| Optimizer | MuSGD |
| Training platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Number of classes | 4 |

Training was performed using Google Colab GPU resources.

The final trained model checkpoint is saved as `models/best.pt`. The original pretrained YOLO11n weights are maintained separately.

## 5. Model Evaluation

The trained model was evaluated using object detection performance metrics.

### Overall Performance

| Metric | Result |
|---|---:|
| Precision | 61.00% |
| Recall | 51.15% |
| mAP@50 | 54.67% |
| mAP@50-95 | 27.83% |

### Class-wise AP@50

| Damage Category | AP@50 |
|---|---:|
| D00 - Longitudinal Crack | 57.2% |
| D10 - Transverse Crack | 54.9% |
| D20 - Alligator Crack | 66.5% |
| D40 - Pothole | 39.5% |

D20 achieved the highest AP@50 among the four categories, while D40 achieved the lowest.

These results indicate that the model can identify different road damage categories, although its detection performance still has room for improvement, particularly for potholes.

### Evaluation Visualizations

The following evaluation artifacts were generated to analyze model performance:

| Visualization | Purpose |
|---|---|
| Precision-Recall Curve | Examines the relationship between precision and recall. |
| F1-Confidence Curve | Shows F1-score variation across confidence thresholds. |
| Precision-Confidence Curve | Shows precision at different confidence thresholds. |
| Recall-Confidence Curve | Shows recall at different confidence thresholds. |
| Confusion Matrix | Examines classification outcomes and errors. |
| Normalized Confusion Matrix | Displays normalized class-wise outcomes. |
| Validation Predictions | Compares model predictions with ground-truth annotations. |

All evaluation artifacts are available in the `results/evaluation/` directory.

## 6. Streamlit Application

To make the trained model accessible through an interactive interface, a web application was developed using Streamlit.

The application allows users to upload road images and perform road damage detection using the trained YOLO11n model.

### Application Features

- Upload road images through the interface.
- Adjust the confidence threshold.
- Select image inference size.
- Detect multiple road damage categories.
- Display annotated prediction images.
- View total detected objects.
- View the number of detected damage categories.
- Display individual detection confidence scores.
- View bounding-box coordinates.
- Compare original and annotated images.
- Download annotated prediction images.
- Download detection reports in CSV format.

### Application Screenshots

**Dashboard**

![Streamlit Dashboard](assets/dashboard.png)

**Road Damage Detection Results**

![Road Damage Prediction](assets/prediction_result.png)

The screenshots will be stored in the `assets/` directory.

### Live Application

**Streamlit Application:** [Road Damage Vision System](https://road-damage-vision-system.streamlit.app/)

*The public application link will be added after deployment.*

## 7. Project Structure

```text
road-damage-vision-system/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── yolo11n.pt
│
├── models/
│   └── best.pt
│
├── reports/
│   ├── class_distribution.csv
│   ├── class_distribution.png
│   └── country_class_distribution.csv
│
├── results/
│   ├── args.yaml
│   ├── results.csv
│   │
│   └── evaluation/
│       ├── BoxF1_curve.png
│       ├── BoxPR_curve.png
│       ├── BoxP_curve.png
│       ├── BoxR_curve.png
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── val_batch0_labels.jpg
│       ├── val_batch0_pred.jpg
│       ├── val_batch1_labels.jpg
│       ├── val_batch1_pred.jpg
│       ├── val_batch2_labels.jpg
│       └── val_batch2_pred.jpg
│
├── src/
│   ├── preprocessing/
│   │   ├── audit_dataset.py
│   │   ├── build_manifest.py
│   │   ├── convert_voc_to_yolo.py
│   │   ├── prepare_yolo_dataset.py
│   │   └── split_dataset.py
│   │
│   ├── training/
│   │   └── train.py
│   │
│   ├── evaluation/
│   │   ├── verify_manifest.py
│   │   └── verify_yolo_dataset.py
│   │
│   └── visualization/
│       ├── visualize_annotations.py
│       └── visualize_yolo_labels.py
│
├── test_images/
│   └── sample road images
│
└── assets/
    ├── dashboard.png
    └── prediction_result.png
```

The original and processed datasets are excluded from the GitHub repository because of their large size. The preprocessing, training, evaluation, and visualization scripts are retained for reference and reproducibility.

## 8. Installation and Usage

### Prerequisites

- Python installed on your system.
- Git installed.
- Access to the project repository.

### Step 1: Clone the repository

```bash
git clone https://github.com/PranavD1712/road-damage-vision-systemc:\Users\PRANAV\Downloads\screencapture-localhost-8501-2026-12-09-10_29_33.png
```

### Step 2: Navigate to the project directory

```bash
cd road-damage-vision-system
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default browser.

**Note:** The trained model checkpoint must be available at `models/best.pt` for the application to perform predictions. The original RDD2022 dataset is not required for image inference.

## 9. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| YOLO11n | Object detection |
| PyTorch | Deep learning framework |
| Ultralytics | YOLO model training and inference |
| Pillow | Image processing |
| Pandas | Data analysis and detection reports |
| Streamlit | Interactive web application |
| Google Colab | GPU-based model training |
| Git | Version control |
| GitHub | Source code repository |

## 10. Limitations and Future Improvements

Although the project demonstrates an end-to-end road damage detection workflow, there are opportunities for further improvement.

- Improve detection performance, particularly for potholes (D40).
- Experiment with larger YOLO model variants.
- Improve detection of small and difficult-to-identify road damage.
- Explore additional data augmentation techniques.
- Evaluate performance across different lighting and road conditions.
- Improve inference efficiency and prediction accuracy.

## 11. Author

**Pranav Deshmukh**

Computer Vision | Machine Learning

[LinkedIn Profile](https://www.linkedin.com/in/pranav-deshmukh2004)

---

This project was developed as part of a practical exploration of Computer Vision, Deep Learning, and object detection.