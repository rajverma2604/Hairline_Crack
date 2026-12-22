#!/usr/bin/env python3

import argparse
import csv
import time

from pathlib import Path
from datetime import datetime

import cv2

from regions import (
    propose,
    window,
    grid_boxes
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

CLUSTER_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL = (
    BASE / "models/hairline_crack_detector.pt"
)

EXTENSIONS = {

    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"

}


# ==========================================================
# SAVE IMAGE
# ==========================================================

def save(path, image):

    if not cv2.imwrite(str(path), image):

        raise IOError(
            f"Cannot save: {path}"
        )


# ==========================================================
# DRAW BOUNDING BOX
# ==========================================================

def draw(image, box, color, text=""):

    x1, y1, x2, y2 = map(
        int,
        box
    )

    cv2.rectangle(

        image,

        (x1, y1),

        (x2, y2),

        color,

        2

    )

    if text:

        cv2.putText(

            image,

            text,

            (max(0, x1), max(14, y1 - 4)),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            color,

            1,

            cv2.LINE_AA

        )


# ==========================================================
# EXISTING CRACK MODEL INFERENCE
# ==========================================================

def infer(model, image, args):

    result = model.predict(

        source=image,

        imgsz=args.imgsz,

        conf=args.conf,

        device=args.device,

        verbose=False,

        rect=False

    )[0]

    predictions = []

    boxes = (
        result.boxes.xyxy.cpu().numpy()
    )

    scores = (
        result.boxes.conf.cpu().numpy()
    )

    for box, confidence in zip(
        boxes,
        scores
    ):

        predictions.append((

            tuple(map(float, box)),

            float(confidence)

        ))

    return predictions


# ==========================================================
# REMOVE DUPLICATE CRACK BOXES
# ==========================================================

def deduplicate(hits):

    kept = []

    sorted_hits = sorted(

        hits,

        key=lambda item: item[1],

        reverse=True

    )

    for box, confidence, tag in sorted_hits:

        duplicate = False

        for existing, _, _ in kept:

            intersection = (

                max(
                    0,
                    min(box[2], existing[2])
                    - max(box[0], existing[0])
                )

                *

                max(
                    0,
                    min(box[3], existing[3])
                    - max(box[1], existing[1])
                )

            )

            area1 = (

                (box[2] - box[0])

                * (box[3] - box[1])

            )

            area2 = (

                (existing[2] - existing[0])

                * (existing[3] - existing[1])

            )

            union = (
                area1 + area2 - intersection
            )

            iou = (
                intersection / max(union, 1e-9)
            )

            if iou > 0.45:

                duplicate = True

                break

        if not duplicate:

            kept.append((

                box,

                confidence,

                tag

            ))

    return kept


# ==========================================================
# PROCESS INDIVIDUAL EGG
# ==========================================================

def process(path, output, model, args):

    started = time.perf_counter()

    image = cv2.imread(str(path))

    if image is None:

        raise ValueError(
            f"Unreadable image: {path}"
        )

    h, w = image.shape[:2]

    output.mkdir(parents=True)

    patches = output / "zoomed_regions"

    patches.mkdir()

    save(
        output / "01_original.png",
        image
    )

    # ------------------------------------------------------
    # GENERATE SUSPICIOUS REGIONS
    # ------------------------------------------------------

    proposal_start = time.perf_counter()

    candidates, maps = propose(

        image,

        args.max_regions

    )

    proposal_ms = (

        time.perf_counter() - proposal_start

    ) * 1000

    for index, (name, mask) in enumerate(

        maps.items(),

        start=2

    ):

        save(

            output / f"{index:02d}_{name}.png",

            mask

        )

    # ------------------------------------------------------
    # DRAW CLUSTERS
    # ------------------------------------------------------

    cluster_preview = image.copy()

    for index, (rank, box) in enumerate(

        candidates,

        start=1

    ):

        draw(

            cluster_preview,

            box,

            (0, 255, 255),

            f"R{index} {rank:.2f}"

        )

    save(

        output / "10_clusters.png",

        cluster_preview

    )

    # ------------------------------------------------------
    # INFERENCE VARIABLES
    # ------------------------------------------------------

    hits = []

    baseline = []

    details = []

    calls = 0

    inference_ms = 0

    # ------------------------------------------------------
    # INSPECT ONE IMAGE OR ZOOM REGION
    # ------------------------------------------------------

    def inspect(view, tag, transform):

        nonlocal calls, inference_ms

        inference_start = time.perf_counter()

        predictions = infer(

            model,

            view,

            args

        )

        elapsed = (

            time.perf_counter()
            - inference_start

        ) * 1000

        inference_ms += elapsed

        calls += 1

        preview = view.copy()

        offset_x, offset_y, zoom = transform

        for box, confidence in predictions:

            draw(

                preview,

                box,

                (0, 0, 255),

                f"{confidence:.2f}"

            )

            # Map zoom coordinates back
            # to original egg crop.

            x1, y1, x2, y2 = box

            mapped = (

                max(
                    0,
                    x1 / zoom + offset_x
                ),

                max(
                    0,
                    y1 / zoom + offset_y
                ),

                min(
                    w,
                    x2 / zoom + offset_x
                ),

                min(
                    h,
                    y2 / zoom + offset_y
                )

            )

            hits.append((

                mapped,

                confidence,

                tag

            ))

        save(

            patches / f"{tag}_raw.png",

            view

        )

        save(

            patches / f"{tag}_pred.png",

            preview

        )

        details.append({

            "view": tag,

            "offset_x": offset_x,

            "offset_y": offset_y,

            "zoom": zoom,

            "detections": len(predictions),

            "elapsed_ms": round(elapsed, 2)

        })

        return predictions

    # ------------------------------------------------------
    # FULL EGG BASELINE INFERENCE
    # ------------------------------------------------------

    if model is not None:

        baseline = inspect(

            image,

            "full",

            (0, 0, 1)

        )

        # --------------------------------------------------
        # TARGETED REGION INFERENCE
        # --------------------------------------------------

        if not (args.progressive and baseline):

            for index, (_, box) in enumerate(

                candidates,

                start=1

            ):

                for zoom in args.zooms:

                    view, transform = window(

                        image,

                        box,

                        zoom

                    )

                    inspect(

                        view,

                        f"R{index}_z{zoom:g}",

                        transform

                    )

                    if args.progressive and hits:
                        break

                if args.progressive and hits:
                    break

        # --------------------------------------------------
        # OVERLAPPING FALLBACK INSPECTION
        # --------------------------------------------------

        if args.fallback and not hits:

            fallback_boxes = grid_boxes(

                image,

                zoom=1.5

            )

            for index, box in enumerate(

                fallback_boxes,

                start=1

            ):

                view, transform = window(

                    image,

                    box,

                    zoom=1.5

                )

                inspect(

                    view,

                    f"fallback_{index}",

                    transform

                )

                if args.progressive and hits:
                    break

        # --------------------------------------------------
        # FINAL RESULT ON ORIGINAL IMAGE
        # --------------------------------------------------

        final = image.copy()

        unique = deduplicate(hits)

        for box, confidence, tag in unique:

            draw(

                final,

                box,

                (0, 0, 255),

                f"{confidence:.2f} {tag}"

            )

        save(

            output / "11_final_result.png",

            final

        )

    else:

        unique = []

        # Save candidate zooms even when
        # YOLO inference is disabled.

        for index, (_, box) in enumerate(

            candidates,

            start=1

        ):

            for zoom in args.zooms:

                view, transform = window(

                    image,

                    box,

                    zoom

                )

                save(

                    patches / f"R{index}_z{zoom:g}_raw.png",

                    view

                )

    # ------------------------------------------------------
    # SAVE INSPECTION REPORT
    # ------------------------------------------------------

    if details:

        with (

            output / "inspections.csv"

        ).open("w", newline="") as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(
                    details[0].keys()
                )

            )

            writer.writeheader()

            writer.writerows(details)

    total_ms = (

        time.perf_counter() - started

    ) * 1000

    return {

        "image": str(path),

        "candidates": len(candidates),

        "baseline": (

            "BROKEN" if baseline

            else "NO_CRACK" if model

            else "NOT_RUN"

        ),

        "result": (

            (
                "BROKEN"
                if unique
                else "NO_CRACK"
            )

            if model

            else "NOT_RUN"

        ),

        "boxes": len(unique),

        "model_calls": calls,

        "proposal_ms": round(
            proposal_ms,
            2
        ),

        "model_wall_ms": round(
            inference_ms,
            2
        ),

        "total_ms": round(
            total_ms,
            2
        )

    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--input",

        type=Path,

        default=CLUSTER_DIR / "input"

    )

    parser.add_argument(

        "--model",

        type=Path,

        default=DEFAULT_MODEL

    )

    parser.add_argument(

        "--device",

        default="1"

    )

    parser.add_argument(

        "--imgsz",

        type=int,

        default=1280

    )

    parser.add_argument(

        "--conf",

        type=float,

        default=0.25

    )

    parser.add_argument(

        "--max-regions",

        type=int,

        default=3

    )

    parser.add_argument(

        "--zooms",

        type=float,

        nargs="+",

        default=[1.5, 2.0, 3.0]

    )

    parser.add_argument(

        "--proposals-only",

        action="store_true"

    )

    parser.add_argument(

        "--fallback",

        action="store_true"

    )

    parser.add_argument(

        "--progressive",

        action="store_true"

    )

    args = parser.parse_args()

    if args.max_regions < 1:

        parser.error(
            "max-regions must be positive"
        )

    if any(z <= 1 for z in args.zooms):

        parser.error(
            "Zoom must be greater than 1"
        )

    # ------------------------------------------------------
    # LOAD INPUT IMAGES
    # ------------------------------------------------------

    if args.input.is_file():

        files = [args.input]

    else:

        files = sorted(

            path

            for path in args.input.rglob("*")

            if path.is_file()

            and path.suffix.lower() in EXTENSIONS

        )

    if not files:

        raise SystemExit(
            f"No input images: {args.input}"
        )

    # ------------------------------------------------------
    # LOAD EXISTING MODEL
    # ------------------------------------------------------

    model = None

    if not args.proposals_only:

        from ultralytics import YOLO

        if not args.model.is_file():

            raise FileNotFoundError(
                args.model
            )

        model = YOLO(str(args.model))

        if (

            model.task != "detect"

            or set(model.names.values()) != {"crack"}

        ):

            raise ValueError(

                f"Expected crack detection model. "
                f"Found: {model.names}"

            )

    # ------------------------------------------------------
    # CREATE TIMESTAMPED OUTPUT
    # ------------------------------------------------------

    run_id = datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    output = (

        CLUSTER_DIR / "output" / run_id

    )

    output.mkdir(parents=True)

    rows = []

    print("=" * 70)

    print("CLUSTER BASED CRACK INSPECTION")

    print("=" * 70)

    print("Input images:", len(files))

    print("Max regions:", args.max_regions)

    print("Zoom levels:", args.zooms)

    print("Proposals only:", args.proposals_only)

    print("Progressive:", args.progressive)

    print("Fallback:", args.fallback)

    print("=" * 70)

    for index, path in enumerate(

        files,

        start=1

    ):

        folder = output / (

            f"{index:04d}_{path.stem}"

        )

        row = process(

            path,

            folder,

            model,

            args

        )

        rows.append(row)

        print(

            f"[{index}/{len(files)}] "

            f"{path.name} | "

            f"Regions: {row['candidates']} | "

            f"Baseline: {row['baseline']} | "

            f"Result: {row['result']} | "

            f"Calls: {row['model_calls']} | "

            f"Time: {row['total_ms']} ms",

            flush=True

        )

    with (

        output / "report.csv"

    ).open("w", newline="") as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())

        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n" + "=" * 70)

    print("CLUSTER INSPECTION COMPLETED")

    print("Output:", output)

    print("=" * 70)


if __name__ == "__main__":

    main()

