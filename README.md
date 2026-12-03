Polyp Image Segmentation Project
This project implements binary semantic segmentation of polyps using PyTorch. The model is a CNN-based U-Net architecture for pixel-wise polyp region prediction.

Dataset Source
This project uses the CVC-ClinicDB dataset on Kaggle:https://www.kaggle.com/datasets/balraj98/cvcclinicdb?resource=download
It organizes and uses 612 pairs of original images and their corresponding ground-truth masks from this dataset.

Class definitions:
0: Background
1: Polyp

Dataset Split
This project uses the full dataset of 612 pairs.
Total: 612 image-mask pairs
Training set: 492 pairs
Validation set: 63 pairs
Test set: 57 pairs

Organize the dataset directory as follows:
Plaintext
dataset_612/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
    
Model Overview
The current model is a CNN-based U-Net image segmentation network written in PyTorch that outputs binary polyp masks.
Default training settings:
EPOCHS = 100
BATCH_SIZE = 8
IMAGE_SIZE = 256
THRESHOLD = 0.5

All configurable parameters are located in config.py.

Training
With a Python 3.10 environment, run train_cnn.py directly.
If CUDA is available, the program automatically uses an NVIDIA GPU; otherwise, it falls back to CPU.
During training, whenever the validation Dice score improves, the best model weights are saved to best_cnn_unet.pt.

Running the UI
Using local best model weights, the UI supports:
Selecting a polyp image
Selecting other local PyTorch model weights
Automatically finding the matching ground-truth mask
Manually selecting a ground-truth mask
Displaying the original image, ground-truth mask, predicted mask, and prediction overlay
Automatically calculating the lesion area ratio
Outputting auxiliary reference grading prompts
Saving predicted masks and overlay results

Double-click 启动息肉分割UI.vbs to launch.
If you need to view error messages, double-click 启动息肉分割UI.bat.

Area-Ratio Auxiliary Grading
The UI computes the ratio of predicted lesion pixels to the whole image and provides a reference grade. The current thresholds are defined in config.py:

AREA_GRADE_THRESHOLDS = (
    (0.05, "Level 1 - Low"),
    (0.20, "Level 2 - Moderate"),
    (1.0, "Level 3 - High"),
)
