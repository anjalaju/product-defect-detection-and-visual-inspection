import streamlit as st
import torch
from anomalib.models import Patchcore
from PIL import Image
from torchvision import transforms

from inspect_tile import model_path, predict, project_folder, validation_list
from visualize_tile import make_overlay


@st.cache_resource(show_spinner="Loading PatchCore and checking validation tiles...")
def load_inspector():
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

    paths = [
        project_folder / line.strip()
        for line in validation_list.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not paths:
        raise ValueError("The validation list is empty.")

    with torch.inference_mode():
        threshold = max(
            predict(path, model, prepare_image).pred_score.item()
            for path in paths
        )

    return model, prepare_image, threshold


st.title("Tile Defect Inspection")
uploaded_tile = st.file_uploader(
    "Upload a tile image",
    type=["png", "jpg", "jpeg"],
)

if uploaded_tile is not None:
    try:
        with Image.open(uploaded_tile) as source:
            preview = source.convert("RGB")
    except (OSError, ValueError):
        st.error("Could not read this image. Please upload a valid PNG or JPEG.")
        st.stop()

    st.image(preview, caption=uploaded_tile.name)

    try:
        model, prepare_image, threshold = load_inspector()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        st.error(f"Could not prepare the inspector: {error}")
        st.stop()

    with st.spinner("Inspecting the tile..."), torch.inference_mode():
        uploaded_tile.seek(0)
        prediction = predict(uploaded_tile, model, prepare_image)
        score = prediction.pred_score.item()
        local_scores = prediction.anomaly_map.squeeze().float().cpu()
        overlay = make_overlay(preview, local_scores)

    if score > threshold:
        st.warning("Model prediction: Defective (needs review)")
    else:
        st.success("Model prediction: Good (within validation range)")

    st.metric("Anomaly score", f"{score:.6f}")
    st.metric("Validation threshold", f"{threshold:.6f}")

    st.subheader("Model heatmap")
    st.image(
        overlay,
        caption="Red highlights areas with higher anomaly scores within this tile.",
    )