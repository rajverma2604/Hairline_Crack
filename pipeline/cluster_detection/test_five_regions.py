#!/usr/bin/env python3

import argparse
import csv
import time
import cv2
import torch
import numpy as np

from pathlib import Path
from datetime import datetime
from collections import Counter

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

# Reuse our existing empty-slot verification.
from test_tray import verify_egg

register_heif_opener()


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

CLUSTER = BASE / "pipeline/cluster_detection"

EGG_MODEL = BASE / "models/egg_counting.pt"

CRACK_MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

INPUT = CLUSTER / "input/New_Photos"

OUTPUT = CLUSTER / "output/Five_Region_Test"

DEVICE = 1

EGG_IMGSZ = 1280
CRACK_IMGSZ = 1280

EGG_CONF = 0.25

BROKEN_CONF = 0.2
GOOD_CONF = 0.2

BATCH_SIZE = 4

EARLY_EXIT = True

PADDING = 0.03

MERGE_IOU = 0.35

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".heic", ".heif"
}

REGION_NAMES = [
    "FULL",
    "TL",
    "TR",
    "BL",
    "BR"
]

RED = (0, 0, 255)
GREEN = (0, 220, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)

REGION_COLORS = {
    "FULL": WHITE,
    "TL": (255, 100, 0),
    "TR": (0, 255, 255),
    "BL": (255, 0, 255),
    "BR": (0, 165, 255)
}


# ==========================================================
# READ IMAGE
# ==========================================================

def read_image(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        return cv2.cvtColor(
            np.asarray(image),
            cv2.COLOR_RGB2BGR
        )


# ==========================================================
# SAVE IMAGE
# ==========================================================

def save_image(path, image):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(path),
        image
    )

    if not success:

        raise RuntimeError(
            f"Unable to save: {path}"
        )


# ==========================================================
# SAVE CSV
# ==========================================================

def save_csv(path, rows, fields=None):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if fields is None:

        if not rows:
            return

        fields = list(rows[0].keys())

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)


# ==========================================================
# GPU SYNCHRONIZATION
# ==========================================================

def synchronize(device):

    torch.cuda.synchronize(device)


# ==========================================================
# CROP EGG FROM ORIGINAL IMAGE
# ==========================================================

def crop_egg(image, box):

    h, w = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    bw = x2 - x1
    bh = y2 - y1

    px = round(bw * PADDING)
    py = round(bh * PADDING)

    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)

    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)

    crop = image[
        cy1:cy2,
        cx1:cx2
    ].copy()

    return crop, (cx1, cy1, cx2, cy2)


# ==========================================================
# GENERATE EXACTLY FIVE VIEWS
# ==========================================================

def generate_regions(image):

    h, w = image.shape[:2]

    if min(h, w) < 2:

        raise ValueError(
            "Egg crop too small for quadrant division."
        )

    mx = w // 2
    my = h // 2

    coordinates = {

        "FULL": (0, 0, w, h),

        "TL": (0, 0, mx, my),

        "TR": (mx, 0, w, my),

        "BL": (0, my, mx, h),

        "BR": (mx, my, w, h)

    }

    regions = []

    for name, box in coordinates.items():

        x1, y1, x2, y2 = box

        view = image[
            y1:y2,
            x1:x2
        ].copy()

        regions.append({

            "name": name,

            "image": view,

            "offset_x": x1,

            "offset_y": y1,

            "box": box

        })

    return regions


# ==========================================================
# DRAW QUADRANT DIVISION
# ==========================================================

def draw_regions(image):

    output = image.copy()

    h, w = output.shape[:2]

    mx = w // 2
    my = h // 2

    thickness = max(
        1,
        round(min(h, w) / 200)
    )

    cv2.line(
        output,
        (mx, 0),
        (mx, h - 1),
        CYAN,
        thickness
    )

    cv2.line(
        output,
        (0, my),
        (w - 1, my),
        CYAN,
        thickness
    )

    positions = {

        "TL": (8, 25),

        "TR": (mx + 8, 25),

        "BL": (8, my + 25),

        "BR": (mx + 8, my + 25)

    }

    for name, position in positions.items():

        cv2.putText(
            output,
            name,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            CYAN,
            2,
            cv2.LINE_AA
        )

    return output


# ==========================================================
# ROTATED IOU
# ==========================================================

def rotated_iou(points_a, points_b):

    rect_a = cv2.minAreaRect(
        np.asarray(
            points_a,
            dtype=np.float32
        )
    )

    rect_b = cv2.minAreaRect(
        np.asarray(
            points_b,
            dtype=np.float32
        )
    )

    area_a = rect_a[1][0] * rect_a[1][1]

    area_b = rect_b[1][0] * rect_b[1][1]

    if min(area_a, area_b) <= 0:

        return 0.0

    _, intersection = cv2.rotatedRectangleIntersection(
        rect_a,
        rect_b
    )

    if intersection is None:

        return 0.0

    hull = cv2.convexHull(intersection)

    intersection_area = abs(
        cv2.contourArea(hull)
    )

    union = (
        area_a +
        area_b -
        intersection_area
    )

    return (
        intersection_area / union
        if union > 0 else 0.0
    )


# ==========================================================
# REMOVE DUPLICATE OBB DETECTIONS
# ==========================================================

def deduplicate(detections, threshold):

    ordered = sorted(

        detections,

        key=lambda item: item["confidence"],

        reverse=True

    )

    kept = []

    for candidate in ordered:

        duplicate = None

        for existing in kept:

            if existing["class_id"] != candidate["class_id"]:

                continue

            overlap = rotated_iou(

                candidate["points"],

                existing["points"]

            )

            if overlap >= threshold:

                duplicate = existing

                break

        if duplicate is None:

            item = candidate.copy()

            item["sources"] = [
                candidate["region"]
            ]

            kept.append(item)

        else:

            if candidate["region"] not in duplicate["sources"]:

                duplicate["sources"].append(
                    candidate["region"]
                )

    return kept


# ==========================================================
# DRAW ORIENTED BOX
# ==========================================================

def draw_obb(image, points, text, color):

    points = np.rint(
        points
    ).astype(np.int32)

    points[:, 0] = np.clip(

        points[:, 0],

        0,

        image.shape[1] - 1

    )

    points[:, 1] = np.clip(

        points[:, 1],

        0,

        image.shape[0] - 1

    )

    cv2.polylines(

        image,

        [points.reshape(-1, 1, 2)],

        True,

        color,

        2,

        cv2.LINE_AA

    )

    anchor = points[
        np.argmin(points[:, 1])
    ]

    cv2.putText(

        image,

        text,

        (
            int(anchor[0]),
            max(15, int(anchor[1]) - 4)
        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        color,

        1,

        cv2.LINE_AA

    )


# ==========================================================
# DRAW COMPLETE EGG BOUNDARY
# ==========================================================

def draw_egg(image, box, label, color):

    x1, y1, x2, y2 = map(int, box)

    thickness = max(
        2,
        round(image.shape[1] / 1400)
    )

    scale = max(
        0.45,
        image.shape[1] / 2800
    )

    cv2.rectangle(

        image,

        (x1, y1),

        (x2, y2),

        color,

        thickness

    )

    cv2.putText(

        image,

        label,

        (x1, max(20, y1 - 8)),

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        color,

        thickness,

        cv2.LINE_AA

    )


# ==========================================================
# EXTRACT OBB PREDICTIONS
# ==========================================================

def extract_detections(result, region, args):

    detections = []

    if result.obb is None:

        return detections

    polygons = (
        result.obb.xyxyxyxy.cpu().numpy()
    )

    classes = (
        result.obb.cls.cpu().numpy()
    )

    scores = (
        result.obb.conf.cpu().numpy()
    )

    for polygon, cls, score in zip(

        polygons,

        classes,

        scores

    ):

        cls = int(cls)

        score = float(score)

        if cls == 0:

            threshold = args.broken_conf

        elif cls == 1:

            threshold = args.good_conf

        else:

            continue

        if score < threshold:

            continue

        local_points = polygon.reshape(
            4, 2
        ).astype(np.float32)

        # Map quadrant coordinates back to the egg crop.
        #
        # Ultralytics already returns coordinates in the
        # original view resolution.

        global_points = local_points + np.array(

            [
                region["offset_x"],
                region["offset_y"]
            ],

            dtype=np.float32

        )

        detections.append({

            "class_id": cls,

            "confidence": score,

            "region": region["name"],

            "local_points": local_points,

            "points": global_points

        })

    return detections


# ==========================================================
# RUN ALL FIVE REGION INFERENCES
# ==========================================================

def inspect_egg(model, crop, args):

    started = time.perf_counter()

    regions = generate_regions(crop)

    predictions = []

    model_ms = 0.0

    synchronize(args.device)

    inference_started = time.perf_counter()

    # Explicitly limit the batch size.
    # Five views with batch=4 means two prediction batches.

    effective_batch = 1 if EARLY_EXIT else args.batch

    for offset in range(
        0,
        len(regions),
        effective_batch
    ):

        batch = regions[
            offset:offset + effective_batch
        ]

        results = model.predict(

            source=[
                region["image"]
                for region in batch
            ],

            imgsz=args.imgsz,

            conf=min(

                args.broken_conf,

                args.good_conf

            ),

            device=args.device,

            rect=False,

            verbose=False

        )

        if len(results) != len(batch):

            raise RuntimeError(
                "Region prediction count mismatch."
            )

        for result in results:

            model_ms += result.speed.get(
                "inference", 0
            )

            predictions.append(
                result.cpu()
            )

        if EARLY_EXIT:
            crack_found = any(
                result.obb is not None
                and bool((
                    (result.obb.cls == 0)
                    & (result.obb.conf >= args.broken_conf)
                ).any().item())
                for result in results
            )

            if crack_found:
                break

    synchronize(args.device)

    inference_ms = (

        time.perf_counter() - inference_started

    ) * 1000

    all_detections = []

    region_results = []

    for region, prediction in zip(

        regions,

        predictions

    ):

        detections = extract_detections(

            prediction,

            region,

            args

        )

        all_detections.extend(
            detections
        )

        broken_count = sum(

            d["class_id"] == 0

            for d in detections

        )

        good_count = sum(

            d["class_id"] == 1

            for d in detections

        )

        region_results.append({

            "region": region,

            "detections": detections,

            "broken": broken_count,

            "good": good_count,

            "inference_ms": prediction.speed.get(
                "inference", 0
            )

        })

    broken_raw = [

        d for d in all_detections

        if d["class_id"] == 0

    ]

    good_raw = [

        d for d in all_detections

        if d["class_id"] == 1

    ]

    merged_broken = deduplicate(

        broken_raw,

        args.merge_iou

    )

    merged_good = deduplicate(

        good_raw,

        args.merge_iou

    )

    baseline_broken = (
        region_results[0]["broken"] > 0
    )

    quadrant_broken = any(

        item["broken"] > 0

        for item in region_results[1:]

    )

    # Broken predictions always take priority.
    # Good acceptance requires evidence from the full egg.
    # A clean quadrant alone cannot certify a complete egg.

    if merged_broken:

        status = "BROKEN"

    elif region_results[0]["good"] > 0:

        status = "GOOD"

    else:

        status = "REVIEW"

    return {

        "status": status,

        "regions": region_results,

        "broken": merged_broken,

        "good": merged_good,

        "raw_broken": len(broken_raw),

        "raw_good": len(good_raw),

        "baseline_broken": baseline_broken,

        "quadrant_broken": quadrant_broken,

        "recovered": (

            not baseline_broken

            and quadrant_broken

        ),

        "views": len(predictions),

        "model_ms": model_ms,

        "inference_ms": inference_ms,

        "total_ms": (

            time.perf_counter() - started

        ) * 1000

    }


# ==========================================================
# SAVE INDIVIDUAL EGG RESULTS
# ==========================================================

def save_egg_results(destination, crop, result, args):

    save_image(

        destination / "original.jpg",

        crop

    )

    save_image(

        destination / "region_division.jpg",

        draw_regions(crop)

    )

    combined = crop.copy()

    for item in result["broken"]:

        sources = "+".join(item["sources"])

        draw_obb(

            combined,

            item["points"],

            f"{sources} {item['confidence']:.3f}",

            YELLOW

        )

    if args.show_good_regions:

        for item in result["good"]:

            draw_obb(

                combined,

                item["points"],

                f"Good {item['confidence']:.3f}",

                CYAN

            )

    save_image(

        destination / "combined_result.jpg",

        combined

    )

    region_rows = []

    for item in result["regions"]:

        region = item["region"]

        name = region["name"]

        view = region["image"]

        annotated = view.copy()

        for detection in item["detections"]:

            cls = detection["class_id"]

            if cls == 1 and not args.show_good_regions:

                continue

            color = (

                YELLOW if cls == 0

                else CYAN

            )

            label = (

                "Broken" if cls == 0

                else "Good"

            )

            draw_obb(

                annotated,

                detection["local_points"],

                f"{label} {detection['confidence']:.3f}",

                color

            )

        save_image(

            destination / f"{name}_original.jpg",

            view

        )

        save_image(

            destination / f"{name}_detected.jpg",

            annotated

        )

        region_rows.append({

            "region": name,

            "width": view.shape[1],

            "height": view.shape[0],

            "broken_detections": item["broken"],

            "good_detections": item["good"],

            "inference_ms": round(
                item["inference_ms"], 3
            )

        })

    save_csv(

        destination / "region_report.csv",

        region_rows

    )


# ==========================================================
# ADD TRAY SUMMARY
# ==========================================================

def add_summary(image, stats):

    h, w = image.shape[:2]

    header_h = max(
        90,
        round(h * 0.07)
    )

    header = np.full(

        (header_h, w, 3),

        25,

        dtype=np.uint8

    )

    text = (

        f"EGGS: {stats['eggs']} | "

        f"BROKEN: {stats['broken']} | "

        f"GOOD: {stats['good']} | "

        f"REVIEW: {stats['review']} | "

        f"RECOVERED: {stats['recovered']}"

    )

    scale = max(
        0.3,
        w / 2800
    )

    tw = cv2.getTextSize(

        text,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        2

    )[0][0]

    scale *= min(
        1.0,
        (w - 30) / max(tw, 1)
    )

    cv2.putText(

        header,

        text,

        (15, header_h // 2 + 8),

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        WHITE,

        2,

        cv2.LINE_AA

    )

    return np.vstack(
        [header, image]
    )


# ==========================================================
# PROCESS COMPLETE TRAY
# ==========================================================

def process_tray(path, egg_model, crack_model, output, args):

    started = time.perf_counter()

    image = read_image(path)

    annotated = image.copy()

    h, w = image.shape[:2]

    destination = output / path.stem

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\n" + "=" * 75)

    print("Image:", path.name)

    print("Resolution:", w, "x", h)

    # ------------------------------------------------------
    # STAGE 1: EGG DETECTION
    # ------------------------------------------------------

    synchronize(args.device)

    detect_started = time.perf_counter()

    prediction = egg_model.predict(

        source=image,

        imgsz=EGG_IMGSZ,

        conf=args.egg_conf,

        device=args.device,

        max_det=1000,

        verbose=False

    )[0]

    synchronize(args.device)

    egg_detection_ms = (

        time.perf_counter() - detect_started

    ) * 1000

    candidates = []

    if prediction.boxes is not None:

        for box, confidence in zip(

            prediction.boxes.xyxy.cpu().numpy(),

            prediction.boxes.conf.cpu().numpy()

        ):

            candidates.append({

                "box": box,

                "confidence": float(confidence)

            })

    candidates.sort(

        key=lambda item: (

            item["box"][1],

            item["box"][0]

        )

    )

    print("Egg candidates:", len(candidates))

    counts = Counter()

    totals = Counter()

    rows = []

    region_rows = []

    crack_rows = []

    # ------------------------------------------------------
    # STAGE 2: PROCESS EACH EGG
    # ------------------------------------------------------

    for egg_id, candidate in enumerate(

        candidates,

        start=1

    ):

        x1, y1, x2, y2 = map(

            int,

            candidate["box"]

        )

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:

            totals["ignored"] += 1

            continue

        box = (x1, y1, x2, y2)

        egg_crop = image[
            y1:y2,
            x1:x2
        ]

        if (

            not args.disable_egg_filter

            and not verify_egg(egg_crop)

        ):

            totals["ignored"] += 1

            continue

        crop, crop_box = crop_egg(

            image,

            box

        )

        if min(crop.shape[:2]) < 2:

            totals["ignored"] += 1

            continue

        result = inspect_egg(

            crack_model,

            crop,

            args

        )

        status = result["status"]

        counts[status] += 1

        totals["views"] += result["views"]

        totals["raw_cracks"] += result["raw_broken"]

        totals["cracks"] += len(result["broken"])

        totals["baseline_broken"] += int(

            result["baseline_broken"]

        )

        totals["quadrant_broken"] += int(

            result["quadrant_broken"]

        )

        totals["recovered"] += int(

            result["recovered"]

        )

        totals["model_ms"] += result["model_ms"]

        totals["inference_ms"] += result["inference_ms"]

        totals["inspection_ms"] += result["total_ms"]

        color = {

            "BROKEN": RED,

            "GOOD": GREEN,

            "REVIEW": ORANGE

        }[status]

        draw_egg(

            annotated,

            box,

            f"{egg_id} {status}",

            color

        )

        ox, oy = crop_box[:2]

        # Map crack OBB from egg coordinates to tray.

        for crack_id, detection in enumerate(

            result["broken"],

            start=1

        ):

            tray_points = detection["points"] + np.array(

                [ox, oy],

                dtype=np.float32

            )

            draw_obb(

                annotated,

                tray_points,

                f"{detection['confidence']:.3f}",

                YELLOW

            )

            row = {

                "egg_id": egg_id,

                "crack_id": crack_id,

                "confidence": round(

                    detection["confidence"], 5

                ),

                "sources": "+".join(

                    detection["sources"]

                )

            }

            for corner, point in enumerate(

                tray_points,

                start=1

            ):

                row[f"x{corner}"] = round(

                    float(point[0]), 3

                )

                row[f"y{corner}"] = round(

                    float(point[1]), 3

                )

            crack_rows.append(row)

        region_counts = {

            item["region"]["name"]: item["broken"]

            for item in result["regions"]

        }

        for item in result["regions"]:

            region = item["region"]

            region_rows.append({

                "egg_id": egg_id,

                "region": region["name"],

                "width": region["image"].shape[1],

                "height": region["image"].shape[0],

                "broken": item["broken"],

                "good": item["good"],

                "inference_ms": round(

                    item["inference_ms"], 3

                )

            })

        rows.append({

            "egg_id": egg_id,

            "status": status,

            "egg_confidence": round(

                candidate["confidence"], 5

            ),

            "FULL": region_counts.get("FULL", "SKIPPED"),

            "TL": region_counts.get("TL", "SKIPPED"),

            "TR": region_counts.get("TR", "SKIPPED"),

            "BL": region_counts.get("BL", "SKIPPED"),

            "BR": region_counts.get("BR", "SKIPPED"),

            "raw_cracks": result["raw_broken"],

            "merged_cracks": len(result["broken"]),

            "full_egg_detected": int(

                result["baseline_broken"]

            ),

            "quadrant_detected": int(

                result["quadrant_broken"]

            ),

            "recovered_by_quadrants": int(

                result["recovered"]

            ),

            "views": result["views"],

            "model_ms": round(

                result["model_ms"], 3

            ),

            "inference_ms": round(

                result["inference_ms"], 3

            ),

            "total_ms": round(

                result["total_ms"], 3

            )

        })

        print(

            f"Egg {egg_id:03d} | "

            f"{status:6s} | "

            f"FULL: {region_counts.get('FULL', 'SKIPPED')} | "

            f"TL: {region_counts.get('TL', 'SKIPPED')} | "

            f"TR: {region_counts.get('TR', 'SKIPPED')} | "

            f"BL: {region_counts.get('BL', 'SKIPPED')} | "

            f"BR: {region_counts.get('BR', 'SKIPPED')} | "

            f"Merged: {len(result['broken'])} | "

            f"{result['total_ms']:.1f} ms"

        )

        if args.save_regions:

            egg_destination = (

                destination / "Eggs" /

                status /

                f"egg_{egg_id:03d}"

            )

            save_egg_results(

                egg_destination,

                crop,

                result,

                args

            )

    # ------------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------------

    eggs = sum(counts.values())

    elapsed = time.perf_counter() - started

    summary = {

        "image": path.name,

        "egg_candidates": len(candidates),

        "eggs": eggs,

        "good": counts["GOOD"],

        "broken": counts["BROKEN"],

        "review": counts["REVIEW"],

        "ignored": totals["ignored"],

        "baseline_broken": totals["baseline_broken"],

        "quadrant_broken": totals["quadrant_broken"],

        "recovered": totals["recovered"],

        "views": totals["views"],

        "raw_cracks": totals["raw_cracks"],

        "merged_cracks": totals["cracks"],

        "egg_detection_ms": round(

            egg_detection_ms, 3

        ),

        "model_inference_ms": round(

            totals["model_ms"], 3

        ),

        "five_region_inference_ms": round(

            totals["inference_ms"], 3

        ),

        "inspection_ms": round(

            totals["inspection_ms"], 3

        ),

        "inference_ms_per_view": round(

            totals["model_ms"] /

            max(totals["views"], 1),

            3

        ),

        "inference_ms_per_egg": round(

            totals["inference_ms"] /

            max(eggs, 1),

            3

        ),

        "inspection_ms_per_egg": round(

            totals["inspection_ms"] /

            max(eggs, 1),

            3

        ),

        "processing_seconds": round(

            elapsed, 3

        )

    }

    save_image(

        destination / "FINAL_RESULT.jpg",

        add_summary(

            annotated,

            summary

        )

    )

    save_csv(

        destination / "egg_report.csv",

        rows

    )

    save_csv(

        destination / "region_report.csv",

        region_rows

    )

    save_csv(

        destination / "crack_coordinates.csv",

        crack_rows

    )

    summary["end_to_end_seconds"] = round(

        time.perf_counter() - started,

        3

    )

    save_csv(

        destination / "summary.csv",

        [summary]

    )

    print("\n===== FINAL TRAY SUMMARY =====")

    for key, value in summary.items():

        print(f"{key:30s}: {value}")

    print(

        "Expected views:",

        eggs * 5

    )

    print(

        "Actual views:",

        totals["views"]

    )

    print("Output:", destination)

    return summary


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(

        description="Five-region egg crack detection"

    )

    parser.add_argument(

        "--input",

        type=Path,

        default=INPUT

    )

    parser.add_argument(

        "--imgsz",

        type=int,

        default=CRACK_IMGSZ

    )

    parser.add_argument(

        "--batch",

        type=int,

        default=BATCH_SIZE

    )

    parser.add_argument(

        "--device",

        type=int,

        default=DEVICE

    )

    parser.add_argument(

        "--egg-conf",

        type=float,

        default=EGG_CONF

    )

    parser.add_argument(

        "--broken-conf",

        type=float,

        default=BROKEN_CONF

    )

    parser.add_argument(

        "--good-conf",

        type=float,

        default=GOOD_CONF

    )

    parser.add_argument(

        "--merge-iou",

        type=float,

        default=MERGE_IOU

    )

    parser.add_argument(

        "--save-regions",

        action="store_true"

    )

    parser.add_argument(

        "--show-good-regions",

        action="store_true"

    )

    parser.add_argument(

        "--disable-egg-filter",

        action="store_true"

    )

    parser.add_argument(

        "--single-egg",

        action="store_true",

        help="Treat input images as individual egg crops."

    )

    args = parser.parse_args()

    if args.batch < 1:

        parser.error("Batch must be at least 1.")

    if args.imgsz < 32:

        parser.error("Invalid image size.")

    for threshold in (

        args.egg_conf,

        args.broken_conf,

        args.good_conf,

        args.merge_iou

    ):

        if not 0 < threshold <= 1:

            parser.error(

                "Thresholds must be within (0, 1]."

            )

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable.")

    if not 0 <= args.device < torch.cuda.device_count():

        raise RuntimeError("Invalid GPU device.")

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

        raise RuntimeError("No input images found.")

    if len({p.stem for p in images}) != len(images):

        raise RuntimeError("Duplicate image filename stems.")

    output = OUTPUT / datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    output.mkdir(

        parents=True,

        exist_ok=False

    )

    if not CRACK_MODEL.is_file():

        raise FileNotFoundError(CRACK_MODEL)

    crack_model = YOLO(

        str(CRACK_MODEL),

        task="obb"

    )

    if crack_model.task != "obb":

        raise RuntimeError("Expected OBB crack model.")

    names = {

        int(k): str(v).lower()

        for k, v in crack_model.names.items()

    }

    if names != {0: "broken", 1: "good"}:

        raise RuntimeError(

            f"Unexpected model classes: {names}"

        )

    egg_model = None

    if not args.single_egg:

        if not EGG_MODEL.is_file():

            raise FileNotFoundError(EGG_MODEL)

        egg_model = YOLO(str(EGG_MODEL))

        if egg_model.task != "detect":

            raise RuntimeError("Expected egg detection model.")

    print("=" * 75)

    print(" FIVE REGION EGG CRACK DETECTION")

    print("=" * 75)

    print("GPU:", torch.cuda.get_device_name(args.device))

    print("Crack model:", CRACK_MODEL)

    print("Images:", len(images))

    print("Regions per egg: 5")

    print("Regions:", REGION_NAMES)

    print("Resolution:", args.imgsz)

    print("Broken confidence:", args.broken_conf)

    print("Good confidence:", args.good_conf)

    print("Batch:", args.batch)

    print("Merge IoU:", args.merge_iou)

    print("Early exit:", "ENABLED" if EARLY_EXIT else "DISABLED")

    print("Output:", output)

    # ------------------------------------------------------
    # MODEL WARM-UP
    # ------------------------------------------------------

    dummy = np.zeros(

        (320, 320, 3),

        dtype=np.uint8

    )

    if egg_model is not None:

        egg_model.predict(

            source=dummy,

            imgsz=EGG_IMGSZ,

            device=args.device,

            verbose=False

        )

    crack_model.predict(

        source=[dummy] * args.batch,

        imgsz=args.imgsz,

        device=args.device,

        rect=False,

        verbose=False

    )

    synchronize(args.device)

    summaries = []

    # ------------------------------------------------------
    # SINGLE EGG TEST MODE
    # ------------------------------------------------------

    if args.single_egg:

        for path in images:

            image = read_image(path)

            result = inspect_egg(

                crack_model,

                image,

                args

            )

            save_egg_results(

                output / path.stem,

                image,

                result,

                args

            )

            row = {

                "image": path.name,

                "status": result["status"],

                "views": result["views"],

                "baseline_broken": int(

                    result["baseline_broken"]

                ),

                "recovered": int(

                    result["recovered"]

                ),

                "raw_cracks": result["raw_broken"],

                "merged_cracks": len(

                    result["broken"]

                ),

                "model_ms": round(

                    result["model_ms"], 3

                ),

                "inference_ms": round(

                    result["inference_ms"], 3

                ),

                "total_ms": round(

                    result["total_ms"], 3

                )

            }

            summaries.append(row)

            print(row)

    # ------------------------------------------------------
    # COMPLETE TRAY TEST MODE
    # ------------------------------------------------------

    else:

        for path in images:

            summary = process_tray(

                path,

                egg_model,

                crack_model,

                output,

                args

            )

            summaries.append(summary)

    save_csv(

        output / "ALL_IMAGES_SUMMARY.csv",

        summaries

    )

    print("\n===== ALL IMAGES COMPLETED =====")

    print("Images:", len(summaries))

    if not args.single_egg:

        eggs = sum(

            row["eggs"]

            for row in summaries

        )

        views = sum(

            row["views"]

            for row in summaries

        )

        total_ms = sum(

            row["five_region_inference_ms"]

            for row in summaries

        )

        print("Total eggs:", eggs)

        print("Total views:", views)

        print("Maximum possible views:", eggs * 5)

        print("Baseline broken:", sum(

            row["baseline_broken"]

            for row in summaries

        ))

        print("Recovered by quadrants:", sum(

            row["recovered"]

            for row in summaries

        ))

        print("Final broken:", sum(

            row["broken"]

            for row in summaries

        ))

        print("Average inference ms/egg:", round(

            total_ms / max(eggs, 1),

            3

        ))

    print("Results:", output)


if __name__ == "__main__":

    main()

