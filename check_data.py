from pathlib import Path

import torch
from anomalib.data import ImageBatch
from anomalib.models import Patchcore
from PIL import Image
from torchvision import transforms

project_folder = Path(__file__).resolve().parent
training_list = project_folder / "train_files.txt"

if not training_list.is_file():
    raise SystemExit(f"Training list not found: {training_list}")

image_paths = [
    project_folder / line.strip()
    for line in training_list.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

if not image_paths:
    raise SystemExit("The training list is empty.")

for image_path in image_paths:
    if not image_path.is_file():
        raise SystemExit(f"Training image not found: {image_path}")

torch.manual_seed(42)
image_size = 224
backbone = "resnet18"
layers = ["layer2", "layer3"]

prepare_image = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

print(f"Preparing PatchCore for {len(image_paths)} training images...", flush=True)

model = Patchcore(
    backbone=backbone,
    layers=layers,
    coreset_sampling_ratio=0.01,
)
model.train()
model.model.feature_extractor.eval()

with torch.no_grad():
    for index, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            image_tensor = prepare_image(image.convert("RGB")).unsqueeze(0)

        model.training_step(ImageBatch(image=image_tensor))

        if index % 20 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)} images", flush=True)

    print("Building the PatchCore memory bank...", flush=True)
    model.fit()

output_path = project_folder / "tile_patchcore.pt"
torch.save(
    {
        "backbone": backbone,
        "layers": layers,
        "image_size": image_size,
        "model_state": model.model.state_dict(),
    },
    output_path,
)

print(f"Saved model: {output_path}")