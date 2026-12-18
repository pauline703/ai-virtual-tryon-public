"""Gradio interface for the virtual T-shirt try-on prototype."""

from pathlib import Path

import cv2
import gradio as gr

from tryon import virtual_tryon

BASE_DIR = Path(__file__).resolve().parent
SHIRT_PATH = BASE_DIR / "assets" / "shirt_red.png"
MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_lite.task"


def run_tryon(person_image):
    """Apply the example T-shirt to the uploaded person photograph."""
    if person_image is None:
        raise gr.Error("Please upload a person photo.")

    try:
        result = virtual_tryon(
            person_image,
            SHIRT_PATH,
            model_path=MODEL_PATH,
        )
    except (ValueError, FileNotFoundError) as error:
        raise gr.Error(str(error)) from error

    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def main():
    with gr.Blocks(title="AI Virtual Try-on") as demo:
        gr.Markdown("# AI Virtual Try-on")
        gr.Markdown(
            "Upload a person photo to try on a virtual T-shirt. "
            "MediaPipe detects shoulders and hips, while OpenCV scales "
            "and overlays the garment. This is a 2D prototype, not a "
            "photorealistic clothing simulation."
        )
        gr.Markdown("**Garment:** Red Palm T-shirt")

        with gr.Row():
            person_input = gr.Image(
                label="Person Photo",
                type="filepath",
                placeholder="Drop an image here or click to upload",
            )
            result_output = gr.Image(label="Try-on Result")

        with gr.Row():
            tryon_button = gr.Button("Try On", variant="primary")
            gr.ClearButton(
                components=[person_input, result_output],
                value="Reset",
            )

        tryon_button.click(
            fn=run_tryon,
            inputs=person_input,
            outputs=result_output,
        )

    demo.launch()


if __name__ == "__main__":
    main()
