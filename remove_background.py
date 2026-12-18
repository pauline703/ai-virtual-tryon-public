"""Extract a shirt from a photo against a turquoise background."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def remove_background(source, destination):
    """Save the largest non-turquoise region as a transparent PNG."""
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Could not load image: {source}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    background_mask = cv2.inRange(
        hsv,
        np.array([80, 35, 25]),
        np.array([110, 255, 255]),
    )
    foreground_mask = cv2.bitwise_not(background_mask)
    contours, _ = cv2.findContours(
        foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("No foreground shape detected; check the background color.")

    clean_mask = np.zeros_like(foreground_mask)
    largest_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, cv2.FILLED)

    result = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    result[:, :, 3] = clean_mask
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), result):
        raise ValueError(f"Could not write PNG: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Source shirt photo")
    parser.add_argument("output", help="Destination transparent PNG")
    args = parser.parse_args()
    remove_background(args.input, args.output)
    print(f"Saved transparent T-shirt to {args.output}")


if __name__ == "__main__":
    main()
