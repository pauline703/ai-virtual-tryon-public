"""MediaPipe pose detection and 2D garment overlay using OpenCV."""

import cv2
import mediapipe as mp
import numpy as np


def virtual_tryon(image_path, shirt_path, model_path="models/pose_landmarker_lite.task"):
    """Return the person photograph with a transparent T-shirt overlaid (BGR)."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Could not load the person photo.")

    shirt = cv2.imread(str(shirt_path), cv2.IMREAD_UNCHANGED)
    if shirt is None:
        raise ValueError("Could not load the T-shirt image.")
    if shirt.ndim != 3 or shirt.shape[2] != 4:
        raise ValueError("The T-shirt image must be a PNG with an alpha channel.")

    shirt = prepare_shirt(shirt)
    points = detect_pose(image, str(model_path))
    transformed_shirt = transform_shirt(shirt, points, image.shape)

    alpha = transformed_shirt[:, :, 3:4].astype(np.float32) / 255.0
    return (
        transformed_shirt[:, :, :3].astype(np.float32) * alpha
        + image.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)


def detect_pose(image, model_path):
    """Extract shoulder and hip landmark coordinates in image pixels."""
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
    )

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        raise ValueError("No person detected. Try a clear, front-facing photo.")

    landmarks = result.pose_landmarks[0]
    height, width = image.shape[:2]
    indices = {
        "L Shoulder": 11,
        "R Shoulder": 12,
        "L Hip": 23,
        "R Hip": 24,
    }
    return {
        label: (int(landmarks[index].x * width),
                int(landmarks[index].y * height))
        for label, index in indices.items()
    }


def prepare_shirt(shirt):
    """Remove transparent margins without changing the original fabric colors."""
    alpha = shirt[:, :, 3]
    y, x = np.where(alpha > 0)
    if len(x) == 0:
        raise ValueError("The T-shirt image is completely transparent.")
    return shirt[y.min():y.max() + 1, x.min():x.max() + 1]


def measure_shirt(shirt):
    """Measure garment bounding box and torso width at 75% of its height."""
    alpha = shirt[:, :, 3]
    y, x = np.where(alpha > 0)
    if len(x) == 0:
        raise ValueError("The T-shirt image is completely transparent.")

    shirt_width = int(x.max() - x.min() + 1)
    shirt_height = int(y.max() - y.min() + 1)
    measurement_y = min(
        int(y.min() + shirt_height * 0.75), alpha.shape[0] - 1
    )
    visible_x = np.where(alpha[measurement_y] > 0)[0]
    if len(visible_x) == 0:
        raise ValueError("Could not measure garment torso width.")

    return {
        "width": shirt_width,
        "height": shirt_height,
        "aspect_ratio": shirt_width / shirt_height,
        "torso_width": int(visible_x.max() - visible_x.min() + 1),
    }


def transform_shirt(shirt, points, image_shape):
    """Position the garment with an approximate size, rotation and collar anchor."""
    height, width = image_shape[:2]
    shirt_height, shirt_width = shirt.shape[:2]

    left_shoulder = np.array(points["L Shoulder"], dtype=np.float32)
    right_shoulder = np.array(points["R Shoulder"], dtype=np.float32)
    left_hip = np.array(points["L Hip"], dtype=np.float32)
    right_hip = np.array(points["R Hip"], dtype=np.float32)

    shoulder_center = (left_shoulder + right_shoulder) / 2
    body_shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
    shoulder_vector = left_shoulder - right_shoulder
    angle = np.degrees(np.arctan2(shoulder_vector[1], shoulder_vector[0]))

    garment = measure_shirt(shirt)
    # Global heuristic, not a measurement of real garment size in centimeters.
    desired_torso_width = body_shoulder_width * 1.08
    base_scale = desired_torso_width / garment["torso_width"]
    scale = base_scale * 1.03
    scale_x = scale * 0.97
    scale_y = scale

    # The anchor approximates the front collar area.
    anchor_x = shirt_width / 2
    anchor_y = shirt_height * 0.18
    radians = np.radians(angle)
    cos_a, sin_a = np.cos(radians), np.sin(radians)
    matrix = np.array([
        [scale_x * cos_a, -scale_y * sin_a, 0],
        [scale_x * sin_a, scale_y * cos_a, 0],
    ], dtype=np.float32)

    matrix[0, 2] = shoulder_center[0] - (
        matrix[0, 0] * anchor_x + matrix[0, 1] * anchor_y
    )
    matrix[1, 2] = shoulder_center[1] - (
        matrix[1, 0] * anchor_x + matrix[1, 1] * anchor_y
    )

    return cv2.warpAffine(
        shirt,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
