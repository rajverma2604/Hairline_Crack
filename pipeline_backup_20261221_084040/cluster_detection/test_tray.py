#!/usr/bin/env python3

import argparse
import csv
import time

import cv2
import numpy as np

from pathlib import Path
from datetime import datetime

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

from regions import propose, window, grid_boxes
from test import deduplicate

register_heif_opener()


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

CLUSTER = BASE / "pipeline/cluster_detection"

EGG_MODEL = BASE / "models/egg_counting.pt"

CRACK_MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

OUTPUT = CLUSTER / "output/Tray_Test_OBB"

DEVICE = 1

EGG_IMGSZ = 1280
CRACK_IMGSZ = 1280
    
EGG_CONF = 0.25
CRACK_CONF = 0.075
GOOD_CONF = 0.05

PADDING = 0.03

MAX_REGIONS = 3

ZOOMS = [1.5, 2.0, 3.0]

USE_FALLBACK = True

GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


# ==========================================================
# READ ORIGINAL IMAGE
# ==========================================================

def read_image(path):

    with Image.open(path) as img:

        img = ImageOps.exif_transpose(img)

        img = img.convert("RGB")

        return cv2.cvtColor(
            np.array(img),
            cv2.COLOR_RGB2BGR
        )


# ==========================================================
# CRACK INFERENCE
# ==========================================================

def predict_cracks(model, image):

    result = model.predict(
        source=image,
        imgsz=CRACK_IMGSZ,
        conf=CRACK_CONF,
        classes=[0],
        device=DEVICE,
        rect=False,
        verbose=False
    )[0]

    if result.obb is None or len(result.obb) == 0:
        return []

    polygons = result.obb.xyxyxyxy.cpu().numpy()
    scores = result.obb.conf.cpu().numpy()
    classes = result.obb.cls.cpu().numpy()

    detections = []

    for polygon, score, cls in zip(
        polygons, scores, classes
    ):

        if int(cls) != 0:
            continue

        if float(score) < CRACK_CONF:
            continue

        points = polygon.reshape(4, 2)

        x1 = float(points[:, 0].min())
        y1 = float(points[:, 1].min())

        x2 = float(points[:, 0].max())
        y2 = float(points[:, 1].max())

        detections.append((
            (x1, y1, x2, y2),
            float(score)
        ))

    return detections


# ==========================================================
# PROGRESSIVE CLUSTER INSPECTION
# ==========================================================

def inspect_egg(model, crop):

    started = time.perf_counter()

    h, w = crop.shape[:2]

    hits = []

    calls = 0

    proposal_ms = 0.0

    inference_ms = 0.0

    detection_stage = "NONE"

    # ------------------------------------------------------
    # INSPECT AND MAP CRACK COORDINATES
    # ------------------------------------------------------

    def inspect(view, tag, transform):

        nonlocal calls, inference_ms

        start = time.perf_counter()

        predictions = predict_cracks(
            model,
            view
        )

        inference_ms += (
            time.perf_counter() - start
        ) * 1000

        calls += 1

        ox, oy, zoom = transform

        for box, confidence in predictions:

            x1, y1, x2, y2 = box

            mapped = (

                max(0, x1 / zoom + ox),

                max(0, y1 / zoom + oy),

                min(w, x2 / zoom + ox),

                min(h, y2 / zoom + oy)

            )

            hits.append((

                mapped,

                confidence,

                tag

            ))

        return bool(predictions)

    # ------------------------------------------------------
    # STAGE 1: FULL EGG DETECTION
    # ------------------------------------------------------

    baseline = inspect(

        crop,

        "BASELINE",

        (0, 0, 1)

    )

    if baseline:

        detection_stage = "BASELINE"

    # ------------------------------------------------------
    # STAGE 2: GENERATE CLUSTERS ONLY IF REQUIRED
    # ------------------------------------------------------

    if not hits:

        start = time.perf_counter()

        candidates, _ = propose(

            crop,

            MAX_REGIONS

        )

        proposal_ms = (

            time.perf_counter() - start

        ) * 1000

        # --------------------------------------------------
        # STAGE 3: TARGETED REGION ZOOM
        # --------------------------------------------------

        for index, (_, box) in enumerate(

            candidates,

            start=1

        ):

            for zoom in ZOOMS:

                view, transform = window(

                    crop,

                    box,

                    zoom

                )

                tag = f"R{index}_{zoom:g}x"

                found = inspect(

                    view,

                    tag,

                    transform

                )

                if found:

                    detection_stage = tag

                    break

            if hits:
                break

    # ------------------------------------------------------
    # STAGE 4: FALLBACK REGION INSPECTION
    # ------------------------------------------------------

    if USE_FALLBACK and not hits:

        fallback = grid_boxes(

            crop,

            zoom=1.5

        )

        for index, box in enumerate(

            fallback,

            start=1

        ):

            view, transform = window(

                crop,

                box,

                zoom=1.5

            )

            tag = f"FALLBACK_{index}"

            if inspect(view, tag, transform):

                detection_stage = tag

                break

    # ------------------------------------------------------
    # FINAL EGG RESULT
    # ------------------------------------------------------

    unique = deduplicate(hits)

    return {

        "status": "BROKEN" if unique else "GOOD",

        "baseline": "BROKEN" if baseline else "NO_CRACK",

        "stage": detection_stage,

        "cracks": unique,

        "calls": calls,

        "proposal_ms": proposal_ms,

        "inference_ms": inference_ms,

        "total_ms": (

            time.perf_counter() - started

        ) * 1000

    }


# ==========================================================
# EMPTY SLOT FILTER
# ==========================================================

def verify_egg(crop):

    h, w = crop.shape[:2]

    if min(h, w) < 16:
        return False

    hsv = cv2.cvtColor(

        crop,

        cv2.COLOR_BGR2HSV

    )

    warm = (

        cv2.inRange(

            hsv,

            (0, 65, 35),

            (28, 255, 255)

        )

        |

        cv2.inRange(

            hsv,

            (165, 65, 35),

            (179, 255, 255)

        )

    )

    warm = cv2.morphologyEx(

        warm,

        cv2.MORPH_OPEN,

        np.ones((3, 3), np.uint8)

    )

    shell = np.zeros(

        (h, w),

        dtype=np.uint8

    )

    center = shell.copy()

    cv2.ellipse(

        shell,

        (w // 2, h // 2),

        (int(w * 0.43), int(h * 0.43)),

        0, 0, 360, 255, -1

    )

    cv2.ellipse(

        center,

        (w // 2, h // 2),

        (int(w * 0.25), int(h * 0.30)),

        0, 0, 360, 255, -1

    )

    shell_ratio = (

        np.count_nonzero((warm > 0) & (shell > 0))

        / max(np.count_nonzero(shell), 1)

    )

    center_ratio = (

        np.count_nonzero((warm > 0) & (center > 0))

        / max(np.count_nonzero(center), 1)

    )

    return (

        shell_ratio >= 0.35

        and center_ratio >= 0.40

    )


# ==========================================================
# DRAW LABEL
# ==========================================================

def draw_label(image, box, text, color):

    x1, y1, x2, y2 = map(int, box)

    scale = max(0.45, image.shape[1] / 3000)

    thickness = max(2, round(image.shape[1] / 1000))

    cv2.rectangle(

        image,

        (x1, y1),

        (x2, y2),

        color,

        thickness

    )

    cv2.putText(

        image,

        text,

        (x1, max(20, y1 - 7)),

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        color,

        thickness,

        cv2.LINE_AA

    )


# ==========================================================
# MAIN TRAY PROCESSING
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--image",

        type=Path,

        default=None

    )

    parser.add_argument(

        "--disable-egg-filter",

        action="store_true"

    )

    args = parser.parse_args()

    if args.image is None:

        input_dir = CLUSTER / "input"

        extensions = {
            ".jpg", ".jpeg", ".png",
            ".bmp", ".webp", ".heic", ".heif"
        }

        images = sorted(
            p for p in input_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in extensions
        )

        if not images:
            raise SystemExit(
                f"No images found in {input_dir}"
            )

        if len(images) > 1:
            print("Multiple input images found.")
            print("Automatically selecting:", images[0].name)

        args.image = images[0]

    if not args.image.is_file():
        raise FileNotFoundError(args.image)

    started = time.perf_counter()

    run_id = datetime.now().strftime(

        "%Y%m%d_%H%M%S"

    )

    output = OUTPUT / run_id / args.image.stem

    output.mkdir(parents=True)

    image = read_image(args.image)

    annotated = image.copy()

    h, w = image.shape[:2]

    print("=" * 70)

    print("PROGRESSIVE CLUSTER TRAY INSPECTION")

    print("=" * 70)

    print("Image:", args.image.name)

    print("Resolution:", w, "x", h)

    egg_model = YOLO(str(EGG_MODEL))

    crack_model = YOLO(str(CRACK_MODEL))

    if egg_model.task != "detect":

        raise ValueError("Expected egg detection model")

    if crack_model.task != "obb":
        raise ValueError("Expected YOLO OBB crack model")

    names = {
        int(k): str(v).lower()
        for k, v in crack_model.names.items()
    }

    if names != {0: "broken", 1: "good"}:
        raise ValueError(
            f"Unexpected model classes: {names}"
        )

    print("Egg model:", EGG_MODEL)
    print("Crack model:", CRACK_MODEL)
    print("Model classes:", crack_model.names)
    print("Broken confidence:", CRACK_CONF)
    print("Zoom levels:", ZOOMS)


    # ------------------------------------------------------
    # MODEL 1: EGG DETECTION
    # ------------------------------------------------------

    start = time.perf_counter()

    detected = egg_model.predict(

        source=image,

        imgsz=EGG_IMGSZ,

        conf=EGG_CONF,

        device=DEVICE,

        max_det=1000,

        verbose=False

    )[0]

    egg_detection_ms = (

        time.perf_counter() - start

    ) * 1000

    boxes = detected.boxes.xyxy.cpu().numpy()

    boxes = sorted(

        boxes,

        key=lambda b: (b[1], b[0])

    )

    good = 0

    broken = 0

    ignored = 0

    baseline_broken = 0

    recovered = 0

    total_calls = 0

    total_cracks = 0

    total_proposal_ms = 0

    total_inference_ms = 0

    rows = []

    print("Egg candidates:", len(boxes))

    # ------------------------------------------------------
    # MODEL 2: PROGRESSIVE CRACK DETECTION
    # ------------------------------------------------------

    for index, box in enumerate(boxes, start=1):

        x1, y1, x2, y2 = map(int, box)

        x1, y1 = max(0, x1), max(0, y1)

        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:

            ignored += 1

            continue

        if not args.disable_egg_filter:

            if not verify_egg(image[y1:y2, x1:x2]):

                ignored += 1

                continue

        pad_x = round((x2 - x1) * PADDING)

        pad_y = round((y2 - y1) * PADDING)

        cx1 = max(0, x1 - pad_x)

        cy1 = max(0, y1 - pad_y)

        cx2 = min(w, x2 + pad_x)

        cy2 = min(h, y2 + pad_y)

        # Crop directly from original image.

        crop = image[cy1:cy2, cx1:cx2].copy()

        result = inspect_egg(

            crack_model,

            crop

        )

        total_calls += result["calls"]

        total_cracks += len(result["cracks"])

        total_proposal_ms += result["proposal_ms"]

        total_inference_ms += result["inference_ms"]

        if result["baseline"] == "BROKEN":

            baseline_broken += 1

        if result["status"] == "BROKEN":

            broken += 1

            color = RED

            if result["baseline"] == "NO_CRACK":

                recovered += 1

        else:

            good += 1

            color = GREEN

        draw_label(

            annotated,

            (x1, y1, x2, y2),

            f"{index} {result['status']}",

            color

        )

        # --------------------------------------------------
        # MAP CRACK BOX TO ORIGINAL TRAY
        # --------------------------------------------------

        for crack_box, confidence, stage in result["cracks"]:

            bx1, by1, bx2, by2 = crack_box

            mapped = (

                bx1 + cx1,

                by1 + cy1,

                bx2 + cx1,

                by2 + cy1

            )

            draw_label(

                annotated,

                mapped,

                f"C:{confidence:.2f}",

                YELLOW

            )

        rows.append({

            "egg_id": index,

            "status": result["status"],

            "baseline": result["baseline"],

            "detection_stage": result["stage"],

            "crack_count": len(result["cracks"]),

            "model_calls": result["calls"],

            "crop_width": crop.shape[1],

            "crop_height": crop.shape[0],

            "proposal_ms": round(result["proposal_ms"], 2),

            "inference_ms": round(result["inference_ms"], 2),

            "total_ms": round(result["total_ms"], 2)

        })

        print(

            f"Egg {index:03d} | "

            f"{result['status']:6s} | "

            f"Stage: {result['stage']:15s} | "

            f"Calls: {result['calls']:2d} | "

            f"Time: {result['total_ms']:.2f} ms",

            flush=True

        )

    # ------------------------------------------------------
    # FINAL SUMMARY HEADER
    # ------------------------------------------------------

    elapsed = time.perf_counter() - started

    total = good + broken

    header_height = max(

        150,

        round(w * 0.055)

    )

    header = np.full(

        (header_height, w, 3),

        24,

        dtype=np.uint8

    )

    font = max(0.7, w / 2200)

    thick = max(2, round(w / 1200))

    text = (

        f"Total: {total}  |  "

        f"Good: {good}  |  "

        f"Broken: {broken}  |  "

        f"Ignored: {ignored}"

    )

    cv2.putText(

        header,

        "PROGRESSIVE CLUSTER CRACK DETECTION",

        (20, int(header_height * 0.25)),

        cv2.FONT_HERSHEY_SIMPLEX,

        font,

        WHITE,

        thick,

        cv2.LINE_AA

    )

    cv2.putText(

        header,

        text,

        (20, int(header_height * 0.55)),

        cv2.FONT_HERSHEY_SIMPLEX,

        font,

        GREEN,

        thick,

        cv2.LINE_AA

    )

    cv2.putText(

        header,

        f"Additional detections: {recovered} | "

        f"Calls: {total_calls} | "

        f"Time: {elapsed:.2f}s",

        (20, int(header_height * 0.85)),

        cv2.FONT_HERSHEY_SIMPLEX,

        font * 0.8,

        YELLOW,

        thick,

        cv2.LINE_AA

    )

    final = np.vstack([header, annotated])

    final_path = output / "FINAL_RESULT.png"

    if not cv2.imwrite(str(final_path), final):

        raise IOError(f"Cannot save {final_path}")

    # ------------------------------------------------------
    # SAVE REPORT
    # ------------------------------------------------------

    if rows:

        with (output / "report.csv").open(

            "w", newline=""

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(rows[0].keys())

            )

            writer.writeheader()

            writer.writerows(rows)

    # ------------------------------------------------------
    # TERMINAL SUMMARY
    # ------------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL TRAY RESULT")

    print("=" * 70)

    print("Egg candidates       :", len(boxes))

    print("Total valid eggs     :", total)

    print("Good eggs            :", good)

    print("Broken eggs          :", broken)

    print("Ignored candidates   :", ignored)

    print("Detected cracks      :", total_cracks)

    print("Baseline broken      :", baseline_broken)

    print("Additional detections:", recovered)

    print("Crack model calls    :", total_calls)

    print("Egg detection time   :", round(egg_detection_ms, 2), "ms")

    print("Cluster proposal time:", round(total_proposal_ms, 2), "ms")

    print("Crack inference time :", round(total_inference_ms, 2), "ms")

    print("Total processing time:", round(elapsed, 3), "sec")

    if total:

        print(

            "Average calls/egg    :",

            round(total_calls / total, 2)

        )

    print("Final image:", final_path)

    print("=" * 70)


if __name__ == "__main__":

    main()

