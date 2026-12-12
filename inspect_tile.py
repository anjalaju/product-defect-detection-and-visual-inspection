from pathlib import Path
from tkinter import Tk, filedialog

import torch
from anomalib.models import Patchcore
from PIL import Image
from torchvision import transforms


project_folder = Path(__file__).resolve().parent
model_path = project_folder / "tile_patchcore.pt"
validation_list = project_folder / "validation_files.txt"


def choose_image():
    window = Tk()
    window.withdraw()
    try:
        filename = filedialog.askopenfilename(
            parent=window,
            title="Choose a tile image to inspect",
            initialdir=project_folder / "data" / "tile" / "test",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
    finally:
        window.destroy()

    if not filename:
        raise SystemExit("No image selected.")
    return Path(filename)


@torch.inference_mode()
def predict(path, model, prepare_image):
    with Image.open(path) as image:
        tensor = prepare_image(image.convert("RGB")).unsqueeze(0)
    return model(tensor)


def main():
    if not model_path.is_file():
        raise SystemExit(f"Saved model not found: {model_path}")
    if not validation_list.is_file():
        raise SystemExit(f"Validation list not found: {validation_list}")

    validation_paths = [
        project_folder / line.strip()
        for line in validation_list.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not validation_paths:
        raise SystemExit("The validation list is empty.")
    for path in validation_paths:
        if not path.is_file():
            raise SystemExit(f"Validation image not found: {path}")

    selected_path = choose_image()
    print("Loading the saved PatchCore model...", flush=True)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = Patchcore(
        backbone=checkpoint["backbone"],
        layers=checkpoint["layers"],
        pre_trained=False,
    ).model
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    size = checkpoint["image_size"]
    prepare_image = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    print("Scoring known-good validation images...", flush=True)
    scores = []
    for index, path in enumerate(validation_paths, start=1):
        prediction = predict(path, model, prepare_image)
        scores.append(prediction.pred_score.item())
        if index % 10 == 0 or index == len(validation_paths):
            print(f"Checked {index}/{len(validation_paths)}", flush=True)

    threshold = max(scores)
    prediction = predict(selected_path, model, prepare_image)
    score = prediction.pred_score.item()
    result = "Needs review" if score > threshold else "Within validation range"

    print(f"\nImage: {selected_path.name}")
    print(f"Anomaly score: {score:.6f}")
    print(f"Highest known-good validation score: {threshold:.6f}")
    print(f"Result: {result}")


if __name__ == "__main__":
    main()