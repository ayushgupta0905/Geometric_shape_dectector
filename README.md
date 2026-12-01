# Geometric Shape Detector (Drone Club – Programming Task 2)

A Python + OpenCV app that detects shapes in an image or live webcam feed, names them, draws their outline, and measures area, perimeter and bounding box.

![Result](detected_output.png)

## How it works

| Step | What happens | OpenCV functions |
|------|--------------|------------------|
| 1. Preprocessing | Grayscale → Gaussian blur → Otsu threshold → Canny edges → morphological close | `cvtColor`, `GaussianBlur`, `threshold`, `Canny`, `morphologyEx` |
| 2. Contour detection | Find outer outlines, ignore blobs smaller than `MIN_AREA` (noise) | `findContours`, `contourArea` |
| 3. Classification | Simplify outline to its corners and count them | `approxPolyDP` |
| 4. Measurements | Area, perimeter, bounding box, drawn on the image | `contourArea`, `arcLength`, `boundingRect`, `drawContours`, `rectangle`, `putText` |

**Corner count → shape:** 3 = Triangle, 4 = Square / Rectangle / Quadrilateral, 5 = Pentagon, 6 = Hexagon, many corners and round = Circle.

**4-sided shapes:** all corners ≈ 90° → Square (width ≈ height, measured with `minAreaRect` so tilted squares work) or Rectangle; otherwise Quadrilateral.

## Setup

```bash
pip install opencv-python numpy
```

## Usage

```bash
python shape_detector.py --demo             # generates sample_shapes.png and runs on it
python shape_detector.py --image photo.jpg  # your own image
python shape_detector.py --webcam           # live camera (q = quit, s = screenshot)
```

Outputs: `detected_output.png`, `step_threshold.png`, `step_edges.png`, plus a results table in the terminal.

## Tuning

Edit the settings at the top of `shape_detector.py`: `MIN_AREA`, `EPSILON_FACTOR`, `RIGHT_ANGLE_TOL`, `SQUARE_TOL`.

## Tips for best results

Use shapes on a plain, evenly lit background (e.g. drawn on white paper).