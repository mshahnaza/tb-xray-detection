import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.gradcam import _image_tensor, _save_overlay
from src.model import build_model
from src.train import choose_device


CONFIG = load_config()
DEVICE = choose_device(CONFIG["training"]["device"])
SELECTION_PATH = Path(CONFIG["paths"]["outputs_dir"]) / "selected_model.json"
if not SELECTION_PATH.is_file():
    raise FileNotFoundError("Run notebooks 01 and 02 before starting the demo.")
import json

SELECTION = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
MODEL, TARGET_LAYER = build_model(SELECTION["model_name"], pretrained=False)
CHECKPOINT = torch.load(
    CONFIG["app"]["checkpoint_path"], map_location=DEVICE, weights_only=False
)
MODEL.load_state_dict(CHECKPOINT["model_state"])
MODEL.to(DEVICE)
MODEL.eval()
YOLO_PATH = Path(CONFIG["paths"]["yolo_best_model_path"])
YOLO_MODEL = None
if YOLO_PATH.is_file():
    from ultralytics import YOLO

    YOLO_MODEL = YOLO(str(YOLO_PATH))


def predict_xray(image_array: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    image = Image.fromarray(image_array.astype(np.uint8)).convert("RGB")
    tensor = _image_tensor(image, CONFIG).to(DEVICE)
    with torch.inference_mode():
        probability = float(MODEL(tensor).softmax(dim=1)[0, 1].item())
    with GradCAM(model=MODEL, target_layers=[TARGET_LAYER]) as cam:
        heatmap = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(1)],
        )[0]
    overlay_path = Path(CONFIG["paths"]["gradcam_dir"]) / "demo_overlay.png"
    _save_overlay(image, heatmap, overlay_path)
    overlay = np.asarray(Image.open(overlay_path).convert("RGB"))
    boxed = image.copy()
    details = (
        f"Estimated TB probability: {probability:.3f}. "
        "This is a research model output, not a diagnosis."
    )
    if YOLO_MODEL is not None:
        predictions = YOLO_MODEL.predict(
            source=np.asarray(image),
            imgsz=CONFIG["yolo"]["image_size"],
            conf=CONFIG["yolo"]["confidence_threshold"],
            verbose=False,
        )
        draw = ImageDraw.Draw(boxed)
        detected = 0
        for box in predictions[0].boxes.xyxy.cpu().tolist():
            draw.rectangle(box, outline="red", width=3)
            detected += 1
        details += f" YOLO lesion boxes: {detected}."
    else:
        details += " YOLO weights are unavailable; no lesion boxes are generated."
    return details, overlay, np.asarray(boxed)


demo = gr.Interface(
    fn=predict_xray,
    inputs=gr.Image(type="numpy", label="Chest X-ray"),
    outputs=[
        gr.Textbox(label="Educational output"),
        gr.Image(type="numpy", label="Grad-CAM heatmap"),
        gr.Image(type="numpy", label="YOLO lesion boxes"),
    ],
    title="TB chest X-ray research demo",
    description=(
        "Educational project only. This model is not a diagnosis or a substitute "
        "for clinical assessment. Confirmatory testing is required."
    ),
)


if __name__ == "__main__":
    demo.launch()
