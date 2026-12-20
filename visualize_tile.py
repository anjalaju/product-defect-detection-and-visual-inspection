from pathlib import Path

import torch
from anomalib.models import Patchcore
from PIL import Image, ImageDraw
from torchvision import transforms

from inspect_tile import predict


PROJECT = Path(__file__).resolve().parent
TILE = PROJECT / "data" / "tile"

IMAGE_PATH = TILE / "test" / "crack" / "005.png"
MASK_PATH = TILE / "ground_truth" / "crack" / "005_mask.png"
OUTPUT_PATH = PROJECT / "crack_005_heatmap.png"

# Use 0.90 for a broader highlight or 0.98 for a narrower one.
HIGHLIGHT_QUANTILE = 0.95


def make_overlay(original, scores):
    """Highlight the highest-scoring regions while preserving tile texture."""
    cutoff = torch.quantile(scores, HIGHLIGHT_QUANTILE)
    peak = scores.max()

    # A flat score map has no distinct hotspot.
    if peak <= cutoff:
        return original.copy()

    intensity = ((scores - cutoff) / (peak - cutoff)).clamp(0, 1)
    opacity = Image.fromarray((intensity * 220).round().byte().numpy())
    opacity = opacity.resize(original.size, Image.Resampling.BILINEAR)

    red = Image.new("RGB", original.size, "red")
    return Image.composite(red, original, opacity)


def main():
    checkpoint = torch.load(
        PROJECT / "tile_patchcore.pt",
        map_location="cpu",
        weights_only=True,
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

    with torch.inference_mode():
        prediction = predict(IMAGE_PATH, model, prepare_image)
        scores = prediction.anomaly_map.squeeze().float().cpu()
        image_score = prediction.pred_score.item()

    with Image.open(IMAGE_PATH) as image:
        original = image.convert("RGB")

    overlay = make_overlay(original, scores)

    with Image.open(MASK_PATH) as image:
        mask = image.convert("L").resize(
            original.size,
            Image.Resampling.NEAREST,
        )

    panels = [
        (f"Original tile | {IMAGE_PATH.parent.name}/{IMAGE_PATH.name}", original, Image.Resampling.BILINEAR),
        ("Model heatmap | red = higher local score", overlay, Image.Resampling.BILINEAR),
        ("Ground truth | white = labeled defect", mask, Image.Resampling.NEAREST),
    ]

    panel_width, panel_height = 400, 400
    header_height = 32
    canvas = Image.new(
        "RGB",
        (panel_width * len(panels), header_height + panel_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for index, (title, panel, resampling) in enumerate(panels):
        left = index * panel_width
        draw.text((left + 8, 8), title, fill="black")
        resized = panel.resize((panel_width, panel_height), resampling)
        canvas.paste(resized, (left, header_height))

    canvas.save(OUTPUT_PATH)
    print(f"Image anomaly score: {image_score:.6f}")
    print(f"Saved heatmap: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()