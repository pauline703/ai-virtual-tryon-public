# AI Virtual Try-on

A small 2D virtual clothing try-on prototype built with **Python, MediaPipe, OpenCV, NumPy and Gradio**.

Upload a photograph of a person and the app overlays a real, photographed T-shirt while preserving the original garment's colors and print. The public demo includes **one example garment (Red Palm T-shirt)**.

> **Scope:** This is a learning/portfolio project, not a photorealistic virtual fitting or garment-size recommendation system.

## Features

- Estimate shoulder and hip landmark positions with a **pre-trained MediaPipe Pose Landmarker**.
- Estimate garment width from the alpha mask of a transparent shirt PNG.
- Rotate, scale and position the T-shirt using an approximate shoulder-based geometric transformation.
- Preserve the original garment texture, colors and print through alpha blending.
- Upload a photograph and inspect the result in a Gradio interface.
- Display a clear message when no person is detected.

## Preview

The following examples demonstrate the virtual try-on with the same garment in two different poses. Both results were generated using the same pose-estimation and garment-transformation pipeline. 

Example 1: Front-facing pose
![Front-facing virtual try-on](screenshots/tryon_front.png)

Example 2: Alternative pose
![Alternative pose virtual try-on](screenshots/tryon_pose.png)

The application automatically detects body landmarks and adjusts the garment's position, rotation and scale. The results are approximate 2D overlays rather than physically accurate clothing simulations.

## How it works

1. **Pose estimation:** MediaPipe provides left/right shoulder and hip landmark positions.
2. **Garment preparation:** OpenCV loads the transparent PNG and trims empty borders without recoloring it.
3. **Geometry:** The algorithm measures the garment's approximate torso width near the lower half of the image. Shoulder landmarks determine the target scale and orientation. The original garment appearance is mostly preserved, although a slight horizontal compression is applied.
4. **Image compositing:** An affine transform places the shirt over the person's photograph, using the PNG's alpha channel for blending.

The pose-estimation model was **pre-trained by MediaPipe**. This project integrates it with custom image processing; it does not train a new AI model.

## Project layout

```text
ai-virtual-tryon/
├── app.py                     # Gradio application
├── tryon.py                   # Pose detection, garment geometry and overlay
├── remove_background.py       # Optional HSV-based background removal
├── assets/
│   └── shirt_red.png          # Self-photographed garment, transparent PNG
├── models/
│   └── .gitkeep               # Place the downloaded model here
├── requirements.txt
└── README.md
```

Two face-free sample photographs are included for testing and demonstration, alongside before-and-after screenshots.

## Setup

Python **3.13** was used for development on Windows. The dependency versions in `requirements.txt` reflect that environment; compatibility with other Python versions or operating systems has not been independently verified.

1. Create a virtual environment
Open a terminal in the project directory and run:
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
2. Install dependencies
```
python -m pip install -r requirements.txt
```
3. Download the MediaPipe model

The application requires the pre-trained **MediaPipe Pose Landmarker Lite** model, which is not included in this repository.

Download the official model and save it as:
models/pose_landmarker_lite.task

Alternatively, download it directly using PowerShell:
```
New-Item -ItemType Directory -Force models

Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -OutFile "models\pose_landmarker_lite.task"
```

4. Run the application

```
python app.py
```

Open the local Gradio address printed in the terminal (typically `http://127.0.0.1:7860`). 

Upload a person photo, click **Try On** to generate the virtual clothing overlay, and use **Reset** to clear the inputs.  

**Privacy:** The application processes your uploaded photo for the overlay and displays both the original and the result. It does **not** automatically hide faces. Do not share screenshots containing identifiable people without their permission.

## Optional: Photograph and extract another garment

The included example garment was photographed on a turquoise background. The project includes a basic HSV segmentation script:

```powershell
python remove_background.py path/to/shirt_photo.jpeg path/to/shirt.png
```

It assumes a turquoise background and keeps the largest foreground contour. More complex colors, shadows and prints can require manual cleanup. To use a different shirt in the web demo, update `SHIRT_PATH` in `app.py`.

## Limitations

- A **2D overlay**, not garment draping, fabric simulation or virtual size fitting.
- Shoulder width in pixels does not determine the real-world size of a garment.
- The geometric alignment is approximate; results depend on pose and the shirt's photographic geometry.
- Collars and sleeves can look unnatural, particularly when the person wears a high-neck or long-sleeve top underneath.
- Arms are not correctly composited in front of the virtual garment.
- Pose detection may fail for cropped, obscured or unusual body positions.

## Potential next steps

Improve sleeve alignment and body-part occlusion, support a wider range of clothing, add automated tests and Docker/CI workflows, and optionally deploy the application online.

## Status

**Portfolio prototype (v1.0)** – designed to demonstrate image-processing and computer-vision integration. Further improvements are possible.
