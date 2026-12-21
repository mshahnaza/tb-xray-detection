import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
from pytorch_grad_cam import GradCAM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.evaluate import tuning_threshold
from src.gradcam import explain_image, image_transform, overlay_heatmap
from src.train import choose_device, load_selected_model

DISCLAIMER = (
    "Educational project, not a diagnosis. "
    "Any positive or suspicious result needs confirmatory TB testing by a doctor."
)

config = load_config()
device = choose_device()
model, target_layers = load_selected_model(config, device)
transform = image_transform(config)
threshold = tuning_threshold(config)

yolo_path = Path(config["paths"]["yolo_dir"]) / "tbx11k" / "weights" / "best.pt"
detector = None
if yolo_path.is_file():
    from ultralytics import YOLO

    detector = YOLO(str(yolo_path))


def analyze_xray(
    image: Image.Image | None,
) -> tuple[str, np.ndarray | None, Image.Image | None]:
    if image is None:
        return "Upload a chest X-ray first.", None, None
    with GradCAM(model=model, target_layers=target_layers) as cam:
        probability, heatmap = explain_image(cam, image, transform, device)
    side = "above" if probability >= threshold else "below"
    text = (
        f"Model score for TB: {probability:.3f}, "
        f"{side} the screening threshold of {threshold:.3f}.\n"
    )
    boxed = image.copy()
    if detector is None:
        text += "Lesion boxes are off: notebook 05 (YOLO) has not been run.\n"
    else:
        found = detector.predict(
            image,
            imgsz=config["yolo"]["image_size"],
            conf=config["yolo"]["confidence_threshold"],
            verbose=False,
        )[0].boxes
        draw = ImageDraw.Draw(boxed)
        for box in found.xyxy.tolist():
            draw.rectangle(box, outline="red", width=3)
        text += f"Lesion boxes found: {len(found)}.\n"
    return text + DISCLAIMER, overlay_heatmap(image, heatmap), boxed


def build_demo(examples: list[str] | None = None) -> gr.Interface:
    return gr.Interface(
        fn=analyze_xray,
        inputs=gr.Image(type="pil", image_mode="RGB", label="Chest X-ray"),
        outputs=[
            gr.Textbox(label="Result", lines=3),
            gr.Image(label="Grad-CAM heatmap"),
            gr.Image(label="Lesion boxes"),
        ],
        examples=[[path] for path in examples] if examples else None,
        title="TB triage on chest X-rays (student project)",
        description=DISCLAIMER,
    )


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
