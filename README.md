# Product Defect Detection and Visual Inspection

This Streamlit app uses PatchCore to inspect tile surfaces. Upload a PNG or JPG image to see the predicted label, anomaly score, validation threshold, and a heatmap of areas worth inspecting.

On the MVTec AD tile test set, the model detected **79 of 84 defective tiles** and correctly classified **all 33 good tiles**.

## How it works

PatchCore compares regions of an uploaded tile with patterns learned from defect-free training images. The app uses the overall anomaly score to classify the tile. Scores above the validation threshold of **11.973538** trigger a **Defective (needs review)** prediction.

Red areas on the heatmap show where local anomaly scores are high relative to other regions of the same tile. A tile can have a red highlight and still receive a **Good** prediction.

## Dataset and test results

The project uses the tile category of MVTec AD. Of the 230 defect-free images available for training, 184 were used to train PatchCore and 46 were held out to set the threshold. The separate test set contained 117 images.

| Actual label | Predicted defective | Predicted good | Total |
| --- | ---: | ---: | ---: |
| Defective | 79 | 5 | 84 |
| Good | 0 | 33 | 33 |

The metrics below treat defective tiles as the positive class.

| Metric | Test result |
| --- | ---: |
| Accuracy | 95.7% (112/117) |
| Precision | 100% (79/79) |
| Recall | 94.05% (79/84) |
| F1 score | 96.93% |

## Limitations and missed defects

The model missed three gray strokes and two rough surfaces. The examples below show the original tile on the left, the heatmap in the middle, and the annotated defect in white on the right.

### Gray stroke

![Gray stroke on tile 005 shown alongside the heatmap and annotated defect](gray_stroke_005_heatmap.png)

The red highlight follows much of the labeled stroke. The overall score of **11.892355** fell just below the threshold, so the model classified the tile as good.

### Rough surface

![Rough surface on tile 000 shown alongside the heatmap and annotated defect](rough_000_heatmap.png)

The main highlight overlaps part of the defect. A smaller highlight near the lower-left corner falls outside the annotated region. The overall score of **10.882544** also fell below the threshold.

These results measure image classification on the tile test set. The examples illustrate heatmap behavior. Pixel-level localization accuracy was not measured in this evaluation.

## Run locally on Windows

Open PowerShell in the project folder. These commands use the existing `.venv` directly. The environment needs the project dependencies, including PyTorch, torchvision, anomalib, Streamlit, NumPy, and Pillow.

### Prepare the model and threshold files

The app uses two files from the same training run. Place both in the project folder alongside `app.py`.

- `tile_patchcore.pt` contains the trained PatchCore model.
- `tile_threshold.json` contains the validation threshold used to classify each tile as good or defective.

If you already have both files, continue to **Launch the app**. To generate them on a fresh checkout, place the MVTec AD tile dataset under `data/tile/` and keep `train_files.txt` and `validation_files.txt` in the project folder. With the project dependencies installed, run these commands in order from that folder:

```powershell
.\.venv\Scripts\python.exe train_patchcore.py
.\.venv\Scripts\python.exe inspect_tile.py
```

The first command saves the model. The second uses the validation images to create the threshold file, then opens a file picker so you can inspect a tile.

### Launch the app

Place `tile_patchcore.pt` and `validation_files.txt` in the project folder alongside `app.py`. Keep the validation images at the paths listed in `validation_files.txt`.

From the project folder, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal and upload a tile image. On the first upload, the app scores the validation images and uses their highest anomaly score as the threshold. Keep the terminal open while using the app.

### Evaluate the saved model

Place the MVTec AD tile folders under `data/tile/` so that it contains `train/good/`, `test/`, and `ground_truth/`. Keep `validation_files.txt` in the project folder. Run the evaluation in a separate terminal if the app is running.

```powershell
.\.venv\Scripts\python.exe evaluate_tiles.py
```

The script reports the validation threshold, classification counts, accuracy, and filenames of missed defects.

### Inspect a heatmap

```powershell
.\.venv\Scripts\python.exe visualize_tile.py
```

Select a test image when prompted. For the gray stroke example, choose `data/tile/test/gray_stroke/005.png` and open `gray_stroke_005_heatmap.png` in the project folder.
