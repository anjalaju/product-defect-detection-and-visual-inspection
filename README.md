# Product Defect Detection and Visual Inspection

This Streamlit application uses PatchCore to detect surface defects in tile images. Users can upload a PNG or JPG image to view the predicted label, anomaly score, validation threshold, and a heatmap highlighting suspicious regions.

The model achieved **95.7% accuracy** on the MVTec AD tile test set, detecting **79 of 84 defective tiles** while correctly classifying **all 33 defect-free tiles**.

## Key Features

- Unsupervised anomaly detection using PatchCore.
- Training using only defect-free tile images.
- Validation-based anomaly threshold calibration.
- Image-level defect classification.
- Anomaly heatmap visualization.
- Comparison with ground truth defect masks.
- Failure analysis of missed defects.
- Interactive image inspection using Streamlit.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Anomalib
- PatchCore
- Streamlit
- NumPy
- Pillow

## How It Works

PatchCore compares regions of an uploaded tile with patterns learned from defect-free training images.

The model generates an anomaly score and an anomaly map for each image. The overall anomaly score determines the predicted label.

The validation threshold was calculated using the highest anomaly score among 46 held-out defect-free validation images.

**Validation threshold: 11.973538**

| Anomaly Score | Prediction |
| --- | --- |
| Above 11.973538 | Defective (needs review) |
| At or below 11.973538 | Good |

Red areas on the heatmap indicate regions with high local anomaly scores relative to other regions of the same image. A tile can contain highlighted regions and still receive a Good prediction.

## Dataset

This project uses the tile category of the MVTec Anomaly Detection (MVTec AD) dataset.

The model was trained exclusively on defect-free tile images.

| Dataset Split | Number of Images |
| --- | ---: |
| Training | 184 |
| Validation | 46 |
| Testing | 117 |
| Total | 347 |

The test set contains 84 defective tiles and 33 defect-free tiles.

### Dataset Structure

```text
data/
└── tile/
    ├── train/
    │   └── good/
    ├── test/
    │   ├── good/
    │   ├── crack/
    │   ├── glue_strip/
    │   ├── gray_stroke/
    │   ├── oil/
    │   └── rough/
    └── ground_truth/
        ├── crack/
        ├── glue_strip/
        ├── gray_stroke/
        ├── oil/
        └── rough/
```

## Model Evaluation

The saved PatchCore model was evaluated on all 117 test images using the threshold calculated from the validation images.

### Confusion Matrix

| Actual Label | Predicted Defective | Predicted Good | Total |
| --- | ---: | ---: | ---: |
| Defective | 79 | 5 | 84 |
| Good | 0 | 33 | 33 |
| Total | 79 | 38 | 117 |

### Performance Metrics

The following metrics treat defective tiles as the positive class.

| Metric | Test Result |
| --- | ---: |
| Accuracy | 95.7% (112/117) |
| Precision | 100% (79/79) |
| Recall | 94.05% (79/84) |
| F1 Score | 96.93% |
| False Positive Rate | 0% (0/33) |
| False Negative Rate | 5.95% (5/84) |

The model detected 79 defective tiles and produced zero false positives on the test set.

[View Full Evaluation Results](evaluation_results.txt)

## Defect Visualization

Each visualization contains three panels.

- **Original Tile** — The input image.
- **Model Heatmap** — Regions with higher local anomaly scores highlighted in red.
- **Ground Truth** — The annotated defect region displayed in white.

## Successfully Detected Defect

### Crack Detection

![Crack detection heatmap](crack_005_heatmap.png)

| Parameter | Value |
| --- | --- |
| Test Image | crack/005.png |
| Anomaly Score | 19.483898 |
| Validation Threshold | 11.973538 |
| Actual Label | Defective |
| Predicted Label | Defective |
| Result | True Positive |

The model correctly identified the cracked tile as defective because its anomaly score exceeded the validation threshold.

The red region highlights part of the crack and visually overlaps with the annotated ground truth mask.

## Limitations and Missed Defects

The model missed five defective tiles during evaluation, including three gray-stroke defects and two rough-surface defects.

### Missed Defect Details

| Test Image | Anomaly Score | Prediction |
| --- | ---: | --- |
| gray_stroke/000.png | 11.561311 | Good |
| gray_stroke/003.png | 11.397826 | Good |
| gray_stroke/005.png | 11.892355 | Good |
| rough/000.png | 10.882544 | Good |
| rough/002.png | 11.562586 | Good |

All five images received anomaly scores below the validation threshold of 11.973538.

### Gray Stroke

![Gray stroke defect heatmap](gray_stroke_005_heatmap.png)

| Parameter | Value |
| --- | --- |
| Test Image | gray_stroke/005.png |
| Anomaly Score | 11.892355 |
| Validation Threshold | 11.973538 |
| Actual Label | Defective |
| Predicted Label | Good |
| Result | False Negative |

The red highlight follows much of the labeled stroke. However, the overall anomaly score fell just below the validation threshold, causing the model to classify the tile as good.

### Rough Surface

![Rough surface defect heatmap](rough_000_heatmap.png)

| Parameter | Value |
| --- | --- |
| Test Image | rough/000.png |
| Anomaly Score | 10.882544 |
| Validation Threshold | 11.973538 |
| Actual Label | Defective |
| Predicted Label | Good |
| Result | False Negative |

The main highlighted region overlaps part of the annotated defect. A smaller highlight near the lower-left corner falls outside the annotated region.

The overall anomaly score remained below the validation threshold, resulting in a missed defect.

### Failure Analysis

The evaluation revealed several limitations.

- Some gray-stroke and rough-surface defects received anomaly scores below the decision threshold.
- Localized anomaly highlights do not always result in a defective prediction.
- Heatmaps may highlight regions outside the annotated defect.
- A lower threshold could improve defect recall but may increase false positives.

The reported performance metrics measure image-level classification on the MVTec AD tile test set.

The heatmaps provide a qualitative comparison with annotated defect masks. Pixel-level localization accuracy was not measured in this evaluation.

## Project Files

| File | Description |
| --- | --- |
| `app.py` | Streamlit application for interactive tile inspection |
| `check_data.py` | Dataset verification and image inspection |
| `train_patchcore.py` | PatchCore model training |
| `inspect_tile.py` | Individual tile inspection and threshold calibration |
| `evaluate_tiles.py` | Full test dataset evaluation |
| `visualize_tile.py` | Anomaly heatmap generation and ground truth comparison |
| `train_files.txt` | Training image paths |
| `validation_files.txt` | Validation image paths |
| `evaluation_results.txt` | Saved evaluation output and missed defect scores |
| `crack_005_heatmap.png` | Correctly detected crack visualization |
| `gray_stroke_005_heatmap.png` | Missed gray-stroke visualization |
| `rough_000_heatmap.png` | Missed rough-surface visualization |
| `requirements.txt` | Project dependencies |

## Run Locally on Windows

### 1. Clone the Repository

```powershell
git clone https://github.com/anjalaju/product-defect-detection-and-visual-inspection.git
```

```powershell
cd product-defect-detection-and-visual-inspection
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download and extract the tile category of the MVTec AD dataset.

Place the dataset under `data/tile/` using the directory structure shown above.

Keep `train_files.txt` and `validation_files.txt` in the project root.

### 5. Verify the Dataset

```powershell
.\.venv\Scripts\python.exe check_data.py
```

### 6. Train the PatchCore Model

```powershell
.\.venv\Scripts\python.exe train_patchcore.py
```

The training script uses 184 defect-free tile images and saves the trained model as `tile_patchcore.pt`.

If a compatible trained model is already available, place it in the project root and skip this training step.

### 7. Inspect an Individual Tile

```powershell
.\.venv\Scripts\python.exe inspect_tile.py
```

The inspection script uses the validation images to establish the decision threshold and allows the user to select a tile image for inspection.

### 8. Launch the Streamlit Application

Ensure that `tile_patchcore.pt`, `validation_files.txt`, and the corresponding validation images are available.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in the terminal and upload a tile image.

The application displays the predicted label, anomaly score, validation threshold, and anomaly heatmap.

Keep the terminal open while using the application.

### 9. Evaluate the Saved Model

```powershell
.\.venv\Scripts\python.exe evaluate_tiles.py
```

To display the results in the terminal and save them to a text file, run the following command.

```powershell
.\.venv\Scripts\python.exe evaluate_tiles.py | Tee-Object -FilePath evaluation_results.txt
```

The evaluation script reports the following information.

- Validation threshold
- Total number of test images
- Correctly detected defective tiles
- Missed defective tiles
- Incorrectly flagged good tiles
- Correctly classified good tiles
- Overall classification accuracy
- Missed defect filenames and anomaly scores

### 10. Generate an Anomaly Heatmap

```powershell
.\.venv\Scripts\python.exe visualize_tile.py
```

The current visualization script generates the crack example using the following configuration.

```python
IMAGE_PATH = TILE / "test" / "crack" / "005.png"
MASK_PATH = TILE / "ground_truth" / "crack" / "005_mask.png"
OUTPUT_PATH = PROJECT / "crack_005_heatmap.png"
```

The generated image is saved as `crack_005_heatmap.png` in the project root.

To visualize another defective tile, update `IMAGE_PATH`, `MASK_PATH`, and `OUTPUT_PATH` in `visualize_tile.py` with the corresponding image, ground truth mask, and output filename.

The visualization heading automatically reflects the selected defect category and image filename.

## Future Improvements

- Investigate threshold calibration strategies to improve defect recall.
- Evaluate pixel-level anomaly localization performance.
- Extend the inspection system to additional MVTec AD product categories.
- Evaluate the model on real-world industrial inspection images.
- Investigate methods to reduce missed subtle surface defects.

## Conclusion

This project demonstrates an end-to-end visual inspection workflow using PatchCore, from training on defect-free images to threshold calibration, test evaluation, anomaly visualization, failure analysis, and interactive inspection through Streamlit.

The model achieved **95.7% accuracy**, detected **79 of 84 defective tiles**, and produced **zero false positives** on the MVTec AD tile test set.