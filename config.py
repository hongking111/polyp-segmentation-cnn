from pathlib import Path


# ===== 数据路径 =====
SOURCE_DATA = Path(r"C:\Users\30236\Desktop\港城入学资料\6145\data")
PROJECT_ROOT = Path(__file__).resolve().parent


DATASET_612_ROOT = PROJECT_ROOT / "dataset_612"    # 全部数据：612 对

DATASET_ROOT = DATASET_612_ROOT

MODEL_PATH = PROJECT_ROOT / "best_cnn_unet.pt"

# ===== 数据整理参数 =====
RANDOM_SEED = 6145
DATA_FRACTION = 1 / 3
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# ===== 训练参数 =====
EPOCHS = 100
BATCH_SIZE = 8
IMAGE_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
THRESHOLD = 0.5
# Auxiliary UI reference levels only; not a clinical diagnostic standard.
AREA_GRADE_THRESHOLDS = ((0.05, "Level 1 - Low"), (0.20, "Level 2 - Moderate"), (1.0, "Level 3 - High"))

# None 表示自动选择：有 CUDA 用 CUDA，否则用 CPU。
DEVICE = None
