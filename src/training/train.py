
from pathlib import Path
from ultralytics import YOLO


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rdd2022_yolo"
    / "data.yaml"
)

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"


# ==========================================
# 2. TRAINING CONFIGURATION
# ==========================================

MODEL_NAME = "yolo11n.pt"

EPOCHS = 1
IMAGE_SIZE = 416
BATCH_SIZE = 2
TRAIN_FRACTION = 0.05
WORKERS = 0

DEVICE = "cpu"


# ==========================================
# 3. CHECK DATASET
# ==========================================

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"Dataset configuration not found: {DATA_YAML}"
    )

print("Dataset configuration found.")
print(f"Dataset: {DATA_YAML}")


# ==========================================
# 4. LOAD PRETRAINED MODEL
# ==========================================

print("\nLoading pretrained YOLO11n model...")

model = YOLO(MODEL_NAME)

print("Model loaded successfully.")


# ==========================================
# 5. START TRAINING
# ==========================================

print("\nStarting YOLO11n pilot training...")

results = model.train(
    data=str(DATA_YAML),

    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    fraction=TRAIN_FRACTION,

    workers=WORKERS,
    device=DEVICE,

    cache=False,
    val=False,

    project=str(RUNS_DIR),
    name="yolo11n_cpu_pilot",

    exist_ok=False,
    plots=False
)


# ==========================================
# 6. TRAINING COMPLETED
# ==========================================

print("\nPilot training completed successfully!")

print(f"Training results saved in: {RUNS_DIR}")
