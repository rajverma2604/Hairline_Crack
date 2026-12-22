#!/usr/bin/env python3

import cv2
import csv
import sys
import time
import torch
import argparse
import numpy as np

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from ultralytics import YOLO


# ==========================================================
# REUSE EXISTING EGG PROCESSING FUNCTIONS
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(BASE / "scripts/Multi_Scale")
)

from test_yolo26m import (

    verify_egg,

    crop_egg,

    draw_label,

    save_image

)


# ==========================================================
# CONFIGURATION
# ==========================================================

EGG_MODEL = BASE / "models/egg_counting.pt"

OBB_MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

INPUT_DIR = BASE / "testing/input"

OUTPUT_DIR = BASE / "testing/output/OBB"

DEVICE = 1

EGG_IMG_SIZE = 1280

OBB_IMG_SIZE = 1280

BATCH_SIZE = 8

EGG_CONF = 0.25

BROKEN_CONF = 0.25

GOOD_CONF = 0.25

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

STATUS_COLORS = {

    "BROKEN": (0, 0, 255),

    "GOOD": (0, 220, 0),

    "REVIEW": (0, 165, 255)

}

ANNOTATION_COLORS = {

    0: (0, 255, 255),

    1: (255, 255, 0)

}


# ==========================================================
# GPU SYNCHRONIZATION
# ==========================================================

def synchronize(device):

    torch.cuda.synchronize(device)


# ==========================================================
# DRAW ORIENTED BOUNDING BOX
# ==========================================================

def draw_obb(image, points, cls, confidence):

    points = np.rint(
        points
    ).astype(np.int32)

    color = ANNOTATION_COLORS[cls]

    cv2.polylines(

        image,

        [points.reshape(-1, 1, 2)],

        True,

        color,

        2,

        cv2.LINE_AA

    )

    label = (

        "CRACK" if cls == 0

        else "GOOD SURFACE"

    )

    anchor = points[
        np.argmin(points[:, 1])
    ]

    draw_label(

        image,

        f"{label} {confidence:.2f}",

        int(anchor[0]),

        int(anchor[1]),

        color

    )


# ==========================================================
# EXTRACT OBB PREDICTIONS
# ==========================================================

def get_detections(result, args):

    detections = []

    if result.obb is None:

        return detections

    points = (
        result.obb.xyxyxyxy.cpu().numpy()
    )

    classes = (
        result.obb.cls.cpu().numpy()
    )

    confidences = (
        result.obb.conf.cpu().numpy()
    )

    for polygon, cls, confidence in zip(

        points,

        classes,

        confidences

    ):

        cls = int(cls)

        confidence = float(confidence)

        if cls == 0:

            threshold = args.broken_conf

        elif cls == 1:

            threshold = args.good_conf

        else:

            continue

        if confidence < threshold:

            continue

        detections.append({

            "class_id": cls,

            "confidence": confidence,

            "points": polygon.reshape(4, 2)

        })

    return detections


# ==========================================================
# SUMMARY HEADER
# ==========================================================

def add_header(image, stats):

    h, w = image.shape[:2]

    header_height = max(
        100,
        int(h * 0.08)
    )

    header = np.full(

        (header_height, w, 3),

        25,

        dtype=np.uint8

    )

    lines = [

        (
            f"TOTAL: {stats['eggs']} | "

            f"GOOD: {stats['good']} | "

            f"BROKEN: {stats['broken']} | "

            f"REVIEW: {stats['review']}"
        ),

        (
            f"CRACKS: {stats['crack_regions']} | "

            f"TIME: {stats['seconds']:.2f}s"
        )

    ]

    scale = max(
        0.25,
        min(1.5, w / 1600)
    )

    for index, text in enumerate(lines):

        text_width = cv2.getTextSize(

            text,

            cv2.FONT_HERSHEY_SIMPLEX,

            scale,

            1

        )[0][0]

        effective_scale = min(

            scale,

            scale * (w - 20) / max(text_width, 1)

        )

        cv2.putText(

            header,

            text,

            (
                10,
                int(header_height * (index + 1) / 2.6)
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            effective_scale,

            (255, 255, 255),

            1,

            cv2.LINE_AA

        )

    return np.vstack(
        (header, image)
    )


# ==========================================================
# PROCESS COMPLETE TRAY
# ==========================================================

def process_image(
    path,
    egg_model,
    obb_model,
    output,
    args
):

    start = time.perf_counter()

    image = cv2.imread(str(path))

    if image is None:

        raise RuntimeError(
            f"Unreadable image: {path}"
        )

    height, width = image.shape[:2]

    annotated = image.copy()

    destination = output / path.stem

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================================
    # EGG DETECTION
    # ======================================================

    synchronize(args.device)

    t0 = time.perf_counter()

    result = egg_model.predict(

        image,

        imgsz=EGG_IMG_SIZE,

        conf=args.egg_conf,

        device=args.device,

        max_det=1000,

        verbose=False,

        half=False

    )[0]

    synchronize(args.device)

    egg_detection_ms = (

        time.perf_counter() - t0

    ) * 1000

    candidates = []

    if result.boxes is not None:

        for box, confidence in zip(

            result.boxes.xyxy.cpu().numpy(),

            result.boxes.conf.cpu().numpy()

        ):

            x1, y1, x2, y2 = map(int, box)

            x1 = max(0, x1)

            y1 = max(0, y1)

            x2 = min(width, x2)

            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:

                continue

            candidates.append({

                "box": (x1, y1, x2, y2),

                "confidence": float(confidence)

            })

    candidates.sort(

        key=lambda item: (

            item["box"][1],

            item["box"][0]

        )

    )

    # ======================================================
    # VERIFY EGGS AND CROP
    # ======================================================

    eggs = []

    ignored = 0

    crop_start = time.perf_counter()

    for egg_id, candidate in enumerate(

        candidates, start=1

    ):

        x1, y1, x2, y2 = candidate["box"]

        valid, shell_ratio, center_ratio = verify_egg(

            image[y1:y2, x1:x2],

            0.35,

            0.40

        )

        if args.disable_egg_filter:

            valid = True

        crop, crop_box = crop_egg(

            image,

            candidate["box"]

        )

        if not valid or crop.size == 0:

            ignored += 1

            if crop.size:

                save_image(

                    destination / "Ignored" /

                    f"egg_{egg_id:03d}.jpg",

                    crop

                )

            continue

        eggs.append({

            "egg_id": egg_id,

            "box": candidate["box"],

            "crop": crop,

            "crop_box": crop_box,

            "egg_confidence": candidate["confidence"],

            "shell_ratio": shell_ratio,

            "center_ratio": center_ratio

        })

    crop_ms = (

        time.perf_counter() - crop_start

    ) * 1000

    # ======================================================
    # OBB INFERENCE
    # ======================================================

    predictions = []

    model_inference_ms = 0.0

    synchronize(args.device)

    obb_start = time.perf_counter()

    for index in range(
        0,
        len(eggs),
        args.batch
    ):

        batch = eggs[
            index:index + args.batch
        ]

        results = obb_model.predict(

            source=[egg["crop"] for egg in batch],

            imgsz=args.imgsz,

            conf=min(
                args.broken_conf,
                args.good_conf
            ),

            device=args.device,

            verbose=False,

            half=False

        )

        predictions.extend(results)

        model_inference_ms += sum(

            r.speed.get("inference", 0)

            for r in results

        )

    synchronize(args.device)

    obb_stage_ms = (

        time.perf_counter() - obb_start

    ) * 1000

    if len(predictions) != len(eggs):

        raise RuntimeError(
            "OBB prediction count mismatch."
        )

    # ======================================================
    # CLASSIFICATION AND ANNOTATION
    # ======================================================

    counts = {

        "BROKEN": 0,

        "GOOD": 0,

        "REVIEW": 0

    }

    crack_regions = 0

    good_regions = 0

    rows = []

    region_rows = []

    for egg, prediction in zip(
        eggs,
        predictions
    ):

        detections = get_detections(
            prediction,
            args
        )

        broken_boxes = [

            item for item in detections

            if item["class_id"] == 0

        ]

        good_boxes = [

            item for item in detections

            if item["class_id"] == 1

        ]

        crack_regions += len(broken_boxes)

        good_regions += len(good_boxes)

        if broken_boxes:

            status = "BROKEN"

        elif good_boxes:

            status = "GOOD"

        else:

            status = "REVIEW"

        counts[status] += 1

        color = STATUS_COLORS[status]

        x1, y1, x2, y2 = egg["box"]

        cv2.rectangle(

            annotated,

            (x1, y1),

            (x2, y2),

            color,

            2

        )

        draw_label(

            annotated,

            f"{egg['egg_id']} {status} "

            f"{egg['egg_confidence']:.2f}",

            x1,

            y1,

            color

        )

        crop = egg["crop"]

        crop_annotated = crop.copy()

        crop_x, crop_y, _, _ = egg["crop_box"]

        for item in detections:

            cls = item["class_id"]

            confidence = item["confidence"]

            points = item["points"]

            draw_obb(

                crop_annotated,

                points,

                cls,

                confidence

            )

            global_points = (

                points +

                np.array([crop_x, crop_y])

            )

            if cls == 0 or args.show_good_regions:

                draw_obb(

                    annotated,

                    global_points,

                    cls,

                    confidence

                )

            region_row = {

                "egg_id": egg["egg_id"],

                "class_id": cls,

                "class": (
                    "Broken" if cls == 0
                    else "Good"
                ),

                "confidence": round(
                    confidence, 5
                )

            }

            for corner, point in enumerate(

                global_points, start=1

            ):

                region_row[f"x{corner}"] = round(
                    float(point[0]), 3
                )

                region_row[f"y{corner}"] = round(
                    float(point[1]), 3
                )

            region_rows.append(region_row)

        filename = (
            f"egg_{egg['egg_id']:03d}.jpg"
        )

        if args.save_crops:

            save_image(

                destination / status /

                "Original" / filename,

                crop

            )

            save_image(

                destination / status /

                "Annotated" / filename,

                crop_annotated

            )

        max_broken_conf = max(

            (
                item["confidence"]

                for item in broken_boxes
            ),

            default=0.0

        )

        max_good_conf = max(

            (
                item["confidence"]

                for item in good_boxes
            ),

            default=0.0

        )

        rows.append({

            "egg_id": egg["egg_id"],

            "status": status,

            "egg_confidence": round(
                egg["egg_confidence"], 4
            ),

            "crack_regions": len(broken_boxes),

            "good_regions": len(good_boxes),

            "max_broken_confidence": round(
                max_broken_conf, 4
            ),

            "max_good_confidence": round(
                max_good_conf, 4
            ),

            "crop_width": crop.shape[1],

            "crop_height": crop.shape[0],

            "model_inference_ms": round(

                prediction.speed.get(
                    "inference", 0
                ),

                3

            )

        })

        print(

            f"Egg {egg['egg_id']:03d} | "

            f"{status:6} | "

            f"Broken: {len(broken_boxes)} | "

            f"Good: {len(good_boxes)} | "

            f"Crack conf: {max_broken_conf:.3f}"

        )

    # ======================================================
    # PERFORMANCE REPORT
    # ======================================================

    elapsed = time.perf_counter() - start

    stats = {

        "image": path.name,

        "imgsz": args.imgsz,

        "eggs": len(eggs),

        "good": counts["GOOD"],

        "broken": counts["BROKEN"],

        "review": counts["REVIEW"],

        "ignored": ignored,

        "crack_regions": crack_regions,

        "good_regions": good_regions,

        "egg_detection_ms": round(
            egg_detection_ms, 3
        ),

        "verification_cropping_ms": round(
            crop_ms, 3
        ),

        "obb_stage_ms": round(
            obb_stage_ms, 3
        ),

        "obb_stage_ms_per_egg": round(

            obb_stage_ms / max(len(eggs), 1),

            3

        ),

        "model_inference_ms_per_egg": round(

            model_inference_ms / max(len(eggs), 1),

            3

        ),

        "seconds": round(elapsed, 3),

        "processing_fps": round(

            1 / elapsed if elapsed else 0,

            3

        )

    }

    save_image(

        destination / "RESULT.jpg",

        add_header(
            annotated,
            stats
        )

    )

    if rows:

        with (destination / "egg_details.csv").open(

            "w", newline=""

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(rows[0].keys())

            )

            writer.writeheader()

            writer.writerows(rows)

    if region_rows:

        with (destination / "surface_regions.csv").open(

            "w", newline=""

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(region_rows[0].keys())

            )

            writer.writeheader()

            writer.writerows(region_rows)

    stats["end_to_end_seconds"] = round(

        time.perf_counter() - start,

        3

    )

    print("\n===== FINAL IMAGE SUMMARY =====")

    for key, value in stats.items():

        print(f"{key:30}: {value}")

    print("Output:", destination)

    return stats


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", type=Path, default=INPUT_DIR
    )

    parser.add_argument(
        "--imgsz", type=int, default=OBB_IMG_SIZE
    )

    parser.add_argument(
        "--batch", type=int, default=BATCH_SIZE
    )

    parser.add_argument(
        "--device", type=int, default=DEVICE
    )

    parser.add_argument(
        "--egg-conf", type=float, default=EGG_CONF
    )

    parser.add_argument(
        "--broken-conf", type=float, default=BROKEN_CONF
    )

    parser.add_argument(
        "--good-conf", type=float, default=GOOD_CONF
    )

    parser.add_argument(
        "--save-crops", action="store_true"
    )

    parser.add_argument(
        "--show-good-regions", action="store_true"
    )

    parser.add_argument(
        "--disable-egg-filter", action="store_true"
    )

    args = parser.parse_args()

    for threshold in (

        args.egg_conf,

        args.broken_conf,

        args.good_conf

    ):

        if not 0 < threshold <= 1:

            parser.error(
                "Confidence must be within (0, 1]."
            )

    for path in (
        EGG_MODEL,
        OBB_MODEL
    ):

        if not path.is_file():

            raise FileNotFoundError(path)

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable.")

    if args.input.is_file():

        images = [args.input]

    elif args.input.is_dir():

        images = sorted(

            p for p in args.input.iterdir()

            if p.is_file()

            and p.suffix.lower() in EXTENSIONS

        )

    else:

        raise FileNotFoundError(args.input)

    if not images:

        raise RuntimeError("No test images found.")

    if len({p.stem for p in images}) != len(images):

        raise RuntimeError(
            "Duplicate input filename stems."
        )

    timestamp = datetime.now(

        ZoneInfo("Asia/Kolkata")

    ).strftime("%Y%m%d_%H%M%S")

    output = OUTPUT_DIR / (

        f"test_{args.imgsz}_{timestamp}"

    )

    output.mkdir(

        parents=True,

        exist_ok=False

    )

    egg_model = YOLO(str(EGG_MODEL))

    obb_model = YOLO(
        str(OBB_MODEL),
        task="obb"
    )

    print("=" * 75)

    print(" YOLO26S OBB HAIRLINE CRACK TESTING")

    print("=" * 75)

    print("Egg model:", EGG_MODEL)

    print("OBB model:", OBB_MODEL)

    print("Egg imgsz:", EGG_IMG_SIZE)

    print("OBB imgsz:", args.imgsz)

    print("Broken confidence:", args.broken_conf)

    print("Good confidence:", args.good_conf)

    # Warm up models.

    dummy = np.zeros(
        (320, 320, 3),
        dtype=np.uint8
    )

    egg_model.predict(

        dummy,

        imgsz=EGG_IMG_SIZE,

        device=args.device,

        verbose=False,

        half=False

    )

    obb_model.predict(

        [dummy] * args.batch,

        imgsz=args.imgsz,

        device=args.device,

        verbose=False,

        half=False

    )

    synchronize(args.device)

    summaries = []

    for path in images:

        summaries.append(

            process_image(

                path,

                egg_model,

                obb_model,

                output,

                args

            )

        )

    with (output / "test_summary.csv").open(

        "w", newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(summaries[0].keys())

        )

        writer.writeheader()

        writer.writerows(summaries)

    total_eggs = sum(
        s["eggs"] for s in summaries
    )

    total_obb_ms = sum(
        s["obb_stage_ms"] for s in summaries
    )

    print("\n===== FINAL TEST SUMMARY =====")

    print("Images:", len(summaries))

    print("Eggs:", total_eggs)

    print("Good:", sum(
        s["good"] for s in summaries
    ))

    print("Broken:", sum(
        s["broken"] for s in summaries
    ))

    print("Review:", sum(
        s["review"] for s in summaries
    ))

    print(

        "Average OBB stage per egg:",

        round(
            total_obb_ms / max(total_eggs, 1),
            3
        ),

        "ms"

    )

    print("Results:", output)


if __name__ == "__main__":
    main()
