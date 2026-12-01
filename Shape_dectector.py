"""
Shape Detector  -  Drone Club Programming Task 2
=================================================
Detects geometric shapes in an image or live webcam video, names them,
draws their outline, and measures area, perimeter and bounding box.

Pipeline (same order as the task sheet):
    1. Preprocessing      -> grayscale, blur, threshold, Canny edges
    2. Contour detection  -> find outlines, throw away tiny noise blobs
    3. Classification     -> approxPolyDP + count corners -> shape name
    4. Measurements       -> area, perimeter, bounding box, drawn on image

How to run:
    python shape_detector.py --demo                 (makes a test image and runs on it)
    python shape_detector.py --image my_photo.jpg   (your own image)
    python shape_detector.py --webcam               (live camera, press q to quit)
"""

import argparse
import math
import os

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# SETTINGS  (change these numbers to tune the detector)
# ---------------------------------------------------------------------------
MIN_AREA = 600          # contours smaller than this (in pixels) are treated as noise
EPSILON_FACTOR = 0.03   # how much to simplify an outline (bigger = fewer corners)
RIGHT_ANGLE_TOL = 12    # degrees: how far from 90 a corner may be and still count as "right angle"
SQUARE_TOL = 0.12       # width/height may differ by 12% and still be called a square


# ---------------------------------------------------------------------------
# STEP 0 (optional): make a test image so you can try the code immediately
# ---------------------------------------------------------------------------
def create_sample_image(filename="sample_shapes.png"):
    """Draws a triangle, square, rectangle, quadrilateral, pentagon and hexagon."""
    canvas = np.full((650, 950, 3), 255, dtype=np.uint8)  # white background

    # Triangle
    triangle = np.array([[150, 60], [60, 220], [240, 220]], dtype=np.int32)
    cv2.fillPoly(canvas, [triangle], (40, 90, 220))

    # Square 150 x 150
    cv2.rectangle(canvas, (340, 70), (490, 220), (35, 160, 60), -1)

    # Rectangle 230 x 120
    cv2.rectangle(canvas, (600, 85), (830, 205), (210, 110, 30), -1)

    # Quadrilateral (trapezoid: 4 sides, no right angles)
    quad = np.array([[100, 360], [220, 360], [270, 510], [50, 510]], dtype=np.int32)
    cv2.fillPoly(canvas, [quad], (180, 60, 180))

    # Regular polygons (pentagon = 5 corners, hexagon = 6 corners)
    for corners, cx, cy, color in [(5, 440, 445, (20, 165, 215)),
                                   (6, 730, 445, (140, 95, 45))]:
        points = []
        for i in range(corners):
            angle = math.radians(-90 + i * 360 / corners)
            points.append([int(cx + 85 * math.cos(angle)),
                           int(cy + 85 * math.sin(angle))])
        cv2.fillPoly(canvas, [np.array(points, dtype=np.int32)], color)

    cv2.imwrite(filename, canvas)
    return filename


# ---------------------------------------------------------------------------
# STEP 1: PREPROCESSING
# ---------------------------------------------------------------------------
def preprocess(frame):
    """
    Turns a colour image into a clean black-and-white 'mask' where the shapes are white.

    Returns (gray, blurred, thresh, edges, mask) so you can inspect every stage.
    """
    # 1a. Grayscale: colour is not needed to find shapes, one channel is easier.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1b. Gaussian blur: smooths tiny random speckles (noise) so they are not
    #     mistaken for shape edges.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1c. Threshold (Otsu picks the best cut-off automatically).
    #     Shapes should end up WHITE. If the background is bright (e.g. white
    #     paper) shapes are darker, so we invert the result.
    background_is_bright = np.mean(blurred) > 127
    mode = cv2.THRESH_BINARY_INV if background_is_bright else cv2.THRESH_BINARY
    _, thresh = cv2.threshold(blurred, 0, 255, mode + cv2.THRESH_OTSU)

    # 1d. Canny edge detection: finds sharp brightness changes = shape borders.
    #     This also catches light-coloured shapes that thresholding can miss.
    edges = cv2.Canny(blurred, 50, 150)

    # 1e. Combine both, then 'close' small gaps so each outline is one closed loop.
    combined = cv2.bitwise_or(thresh, edges)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    return gray, blurred, thresh, edges, mask


# ---------------------------------------------------------------------------
# STEP 3 helpers: decide what shape a polygon is
# ---------------------------------------------------------------------------
def corner_angle(p_prev, p_corner, p_next):
    """Returns the angle (in degrees) at p_corner between its two neighbours."""
    v1 = p_prev - p_corner
    v2 = p_next - p_corner
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))


def all_corners_are_right_angles(approx):
    """True if all 4 corners are about 90 degrees (so it's a square or rectangle)."""
    pts = approx.reshape(4, 2).astype(np.float32)
    for i in range(4):
        angle = corner_angle(pts[i - 1], pts[i], pts[(i + 1) % 4])
        if abs(angle - 90) > RIGHT_ANGLE_TOL:
            return False
    return True


def classify_shape(contour, approx):
    """Names the shape from the number of corners in the simplified outline."""
    corners = len(approx)

    if corners == 3:
        return "Triangle"

    if corners == 4:
        if all_corners_are_right_angles(approx):
            # minAreaRect gives the TRUE width/height even if the shape is tilted
            (_, _), (w, h), _ = cv2.minAreaRect(approx)
            if min(w, h) > 0 and abs(w / h - 1) <= SQUARE_TOL:
                return "Square"
            return "Rectangle"
        return "Quadrilateral"

    if corners == 5:
        return "Pentagon"

    if corners == 6:
        return "Hexagon"

    # Many corners: a circle has area close to the maximum for its perimeter.
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * math.pi * area / (perimeter ** 2 + 1e-9)  # 1.0 = perfect circle
    if circularity > 0.85:
        return "Circle"
    return f"Polygon ({corners} sides)"


# ---------------------------------------------------------------------------
# STEPS 2 + 3 + 4: find contours, classify, measure, draw
# ---------------------------------------------------------------------------
def detect_shapes(frame):
    """
    Runs the whole pipeline on one image.
    Returns (annotated_image, list_of_results).
    """
    output = frame.copy()
    _, _, _, _, mask = preprocess(frame)

    # STEP 2: find the outer outline of every white blob
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for contour in contours:
        # Ignore tiny blobs (noise)
        area = cv2.contourArea(contour)
        if area < MIN_AREA:
            continue

        # STEP 4: measurements
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)

        # STEP 3: simplify the outline to its corners, then name the shape
        approx = cv2.approxPolyDP(contour, EPSILON_FACTOR * perimeter, True)
        name = classify_shape(contour, approx)

        results.append({"shape": name, "corners": len(approx),
                        "area": round(area, 1), "perimeter": round(perimeter, 1),
                        "bbox": (x, y, w, h)})

        # Draw: green outline, blue bounding box, text label
        cv2.drawContours(output, [approx], -1, (0, 200, 0), 2)
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 120, 0), 2)
        label_y = max(y - 22, 18)  # keep text inside the picture
        cv2.putText(output, name, (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(output, f"A:{int(area)} P:{int(perimeter)}", (x, label_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    return output, results


# ---------------------------------------------------------------------------
# RUN MODES
# ---------------------------------------------------------------------------
def print_table(results):
    """Prints the measurements neatly in the terminal."""
    print(f"\nDetected {len(results)} shape(s):")
    print("-" * 78)
    print(f"{'#':<4}{'Shape':<18}{'Area (px^2)':<14}{'Perimeter (px)':<17}{'Bounding box (x,y,w,h)'}")
    print("-" * 78)
    for i, r in enumerate(results, start=1):
        print(f"{i:<4}{r['shape']:<18}{r['area']:<14}{r['perimeter']:<17}{r['bbox']}")


def run_image_mode(image_path, show_window=True):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"OpenCV could not read '{image_path}' (is it a valid image?)")

    annotated, results = detect_shapes(frame)
    print_table(results)

    # Save the intermediate steps too - great screenshots for your README
    gray, blurred, thresh, edges, mask = preprocess(frame)
    cv2.imwrite("step_threshold.png", thresh)
    cv2.imwrite("step_edges.png", edges)
    cv2.imwrite("detected_output.png", annotated)
    print("\nSaved: detected_output.png, step_threshold.png, step_edges.png")

    if show_window:
        cv2.imshow("Shape Detection (press any key to close)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam_mode(camera_index):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Try --camera 1, or use --demo / --image.")

    print("Live detection started. Press 'q' to quit, 's' to save a screenshot.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, _ = detect_shapes(frame)
        cv2.imshow("Shape Detection - Live (q = quit, s = save)", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite("webcam_capture.png", annotated)
            print("Saved webcam_capture.png")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Geometric shape detector (Drone Club Task 2)")
    parser.add_argument("--image", help="path to an input image")
    parser.add_argument("--webcam", action="store_true", help="use live webcam")
    parser.add_argument("--demo", action="store_true", help="generate a sample image and run on it")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--no-window", action="store_true", help="don't open a window (just save files)")
    args = parser.parse_args()

    if args.demo:
        path = create_sample_image()
        run_image_mode(path, show_window=not args.no_window)
    elif args.image:
        run_image_mode(args.image, show_window=not args.no_window)
    elif args.webcam:
        run_webcam_mode(args.camera)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()