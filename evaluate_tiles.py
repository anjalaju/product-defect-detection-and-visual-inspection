from collections import Counter
from pathlib import Path

import torch
from anomalib.models import Patchcore
from torchvision import transforms

from inspect_tile import predict


PROJECT = Path(__file__).resolve().parent
TEST_FOLDER = PROJECT / "data" / "tile" / "test"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    test_images = sorted(
        path for path in TEST_FOLDER.glob("*/*")
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES
    )
    if not test_images:
        raise SystemExit(f"No test images found in {TEST_FOLDER}")

    checkpoint = torch.load(
        PROJECT / "tile_patchcore.pt", map_location="cpu", weights_only=True
    )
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

    validation_list = PROJECT / "validation_files.txt"
    validation_images = [
        PROJECT / line.strip()
        for line in validation_list.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not validation_images:
        raise SystemExit("The validation list is empty.")

    print(f"Checking {len(validation_images)} known-good images...", flush=True)
    threshold = max(
        predict(path, model, prepare_image).pred_score.item()
        for path in validation_images
    )
    print(f"Validation threshold: {threshold:.6f}", flush=True)

    counts = Counter()
    missed_images = []
    total = len(test_images)
    print(f"Testing {total} tile images...", flush=True)

    for index, path in enumerate(test_images, start=1):
        score = predict(path, model, prepare_image).pred_score.item()
        actual = "good" if path.parent.name == "good" else "defect"
        result = "review" if score > threshold else "within range"
        counts[actual, result] += 1

        if actual == "defect" and result == "within range":
            missed_images.append((path.relative_to(TEST_FOLDER), score))

        if index % 10 == 0 or index == total:
            print(f"Checked {index}/{total}", flush=True)

    detected = counts["defect", "review"]
    missed = counts["defect", "within range"]
    false_alarms = counts["good", "review"]
    passed = counts["good", "within range"]

    print("\nTest summary")
    print(f"Total images: {total}")
    print(f"Defective tiles detected: {detected}")
    print(f"Defective tiles missed: {missed}")
    print(f"Good tiles flagged by mistake: {false_alarms}")
    print(f"Good tiles within range: {passed}")
    print(f"Accuracy: {(detected + passed) / total:.1%}")

    for image_path, score in missed_images:
        print(f"Missed: {image_path.as_posix()} | Score: {score:.6f}")


if __name__ == "__main__":
    main()