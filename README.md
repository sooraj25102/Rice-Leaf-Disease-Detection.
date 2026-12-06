# Rice Leaf Disease Detection Using Deep Learning

Automated classification of rice leaf images into three diseases using a baseline CNN, a CNN with data augmentation, and transfer learning with MobileNetV2. The project covers dataset profiling, image-quality checks, preprocessing, cross-validated model comparison, final evaluation, error analysis (Grad-CAM) and model export.

| Class | Label |
|---|---|
| Bacterial leaf blight | 0 |
| Brown spot | 1 |
| Leaf smut | 2 |

## Results (summary)

Models were compared with stratified 5-fold cross-validation on the 95 training images. The held-out test set (24 images) was used once, for the selected model only.

| Model | CV accuracy (mean ± std) | CV macro-F1 |
|---|---|---|
| Baseline CNN | 65.3% ± 8.0% | 0.653 |
| Augmented CNN | 69.5% ± 6.9% | 0.654 |
| **MobileNetV2 (frozen)** | **88.4% ± 5.8%** | **0.882** |
| MobileNetV2 (fine-tuned) | 86.3% ± 4.7% | 0.861 |

**Selected model: MobileNetV2 (frozen base + small classification head)**

- Test accuracy: **87.5% (21 of 24 images)**, 95% confidence interval 69.0% – 95.7%
- Macro-F1 on the test set: 0.87
- Model size: 9.7 MB, about 100 ms per image on a CPU laptop

The test set is very small (one image = 4.2 percentage points), so differences of a few points between models are within noise. See the limitations below.

## Dataset

- 119 JPG images: Bacterial leaf blight 40, Brown spot 40, Leaf smut 39 (the project brief expected 120).
- **Source:** provided by the internship organisation for this project; not redistributed here.
- The dataset is **not included in this repository**. Place it in `Dataset/Data/` so that the three class folders (or the three class `.zip` files) are inside it:

```
Dataset/
└── Data/
    ├── Bacterial leaf blight/
    ├── Brown spot/
    └── Leaf smut/
```

If the folders are missing but `.zip` files are present, the notebook extracts them automatically.

## Project structure

```
.
├── Rice_Leaf_Disease_Detection_Final.ipynb   # the full project (run this)
├── README.md
├── requirements.txt
├── .gitignore
├── Dataset/Data/                             # not included - add your own copy
├── best_rice_leaf_model.keras                # created by the notebook
└── class_names.json                          # created by the notebook
```

## Setup

Tested with Python 3.11, TensorFlow 2.21 and Keras 3.15 on Windows (CPU).

```bash
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 2. install the dependencies
pip install -r requirements.txt
```

Open the notebook in VS Code or Jupyter and select the `.venv` Python interpreter / kernel.

> **Windows note:** TensorFlow 2.11 and newer does not use the GPU on native Windows, so training runs on the CPU. That is sufficient for this small dataset.

## How to run

1. Check the dataset path in the configuration cell (Section 1.1): edit the `DATASET_DIR = Path(...)` line if your dataset is stored elsewhere. No environment variable is required.
2. Run all cells from top to bottom.
3. The cross-validation cell (Section 5.2) trains 4 models x 5 folds and takes **about 10 minutes on a CPU**. The rest of the notebook runs in seconds.
4. At the end the notebook saves `best_rice_leaf_model.keras` and `class_names.json` in the project folder.

All random seeds are fixed (`SEED = 42`), so re-running gives the same cross-validation and test results on the same machine and library versions.

## Method overview

1. **Dataset profiling** - format, size, colour mode, file size, brightness, sharpness, and duplicate checks for every image.
2. **Preprocessing** - images resized to 128 x 128 RGB; stratified 80/20 train/test split.
3. **Models** - baseline CNN, CNN with augmentation layers, MobileNetV2 with a frozen base, MobileNetV2 with the top layers fine-tuned. Each model is rebuilt from scratch for every run and contains its own input scaling.
4. **Model comparison** - 5-fold stratified cross-validation on the training set. The selection rule is defined in advance: highest mean accuracy; models within one standard deviation are treated as tied and the smaller one is preferred.
5. **Final evaluation** - the selected model is trained on the full training set and evaluated once on the untouched test set (confusion matrix, classification report, Wilson confidence interval).
6. **Error analysis** - misclassified images with Grad-CAM heat maps.
7. **Export** - model saved, reloaded and verified; helper function for predicting new images.

## Predicting a new image

The saved model contains its own preprocessing, so pass raw pixel values (0-255) resized to 128 x 128:

```python
import json
import numpy as np
from PIL import Image
import keras

model = keras.models.load_model("best_rice_leaf_model.keras")
class_names = json.load(open("class_names.json"))

img = Image.open("leaf.jpg").convert("RGB").resize((128, 128))
proba = model.predict(np.asarray(img, dtype="float32")[None])[0]
print(class_names[proba.argmax()], f"{proba.max():.1%}")
```

## Limitations

- **Very small dataset** (119 images) and a 24-image test set, so the test accuracy has a wide confidence interval.
- **Possible dataset shortcuts:** image properties differ between classes (for example all Bacterial leaf blight images are 3081 x 897 pixels, while the other classes vary). A classifier using only image metadata reached about 63% cross-validated accuracy (chance = 33%), so part of the performance may come from non-disease cues. The deep model's accuracy is clearly higher than this, but a larger and more uniformly collected dataset is needed to confirm it recognises disease symptoms.
- **Squashed aspect ratio:** the original images are very wide strips (median aspect ratio about 3.4:1) that are resized to squares.
- **Grad-CAM is coarse** (4 x 4 feature map), so it shows whether the model looks at the leaf or the background, but not lesion-level detail.
- **Near-duplicate detection is inconclusive** (the simple 8 x 8 hash cannot separate these images reliably).
- Only three diseases; there is no "healthy" or "unknown" class, so the model always predicts one of the three diseases.
- Intended as a decision-support prototype, not as an automatic diagnosis tool.

## Future work

- Collect more images from different farms, seasons and cameras, and add a healthy class.
- Handle the wide leaf strips without distortion (non-square input, padding or square tiles) and compare with cross-validation.
- Use a stronger duplicate / same-leaf check (image embeddings, file-sequence grouping) and group-aware cross-validation.
- Try other lightweight backbones (EfficientNet-B0, MobileNetV3) and repeated cross-validation with several seeds.
- Convert the model to TensorFlow Lite for on-device use.

## Author

Internship project by **Sooraj** - 5 December 2026
