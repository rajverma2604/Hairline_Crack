#!/usr/bin/env python3

import csv
import json
import argparse

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from ultralytics import YOLO


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

DATASET = BASE / "dataset/Training_OBB/data.yaml"

REPORT_DIR = BASE / "reports/OBB"

DEVICE = 1

IMG_SIZE = 1280

BATCH_SIZE = 4

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def percentage(numerator, denominator):

    return (
        numerator / denominator * 100
        if denominator else 0.0
    )


# ==========================================================
# EGG LEVEL CLASSIFICATION
# ==========================================================

def evaluate_eggs(model, args, output):

    images = sorted(

        p for p in (

            DATASET.parent / "images/val"

        ).iterdir()

        if p.is_file()

        and p.suffix.lower() in EXTENSIONS

    )

    if not images:

        raise RuntimeError("Validation dataset is empty.")

    tp = fp = tn = fn = 0

    review_broken = 0

    review_good = 0

    rows = []

    import gc
    import torch

    gc.collect()
    torch.cuda.empty_cache()

    # Explicitly limit prediction batch size.
    def generate_predictions():

        for offset in range(0, len(images), args.batch):

            batch_paths = images[offset:offset + args.batch]

            batch_results = model.predict(

                source=[str(p) for p in batch_paths],

                imgsz=args.imgsz,

                conf=min(
                    args.broken_conf,
                    args.good_conf
                ),

                device=args.device,

                batch=args.batch,

                stream=False,

                verbose=False,

                half=False

            )

            if len(batch_results) != len(batch_paths):

                raise RuntimeError(
                    "Batch prediction count mismatch."
                )

            for result in batch_results:

                yield result.cpu()

            del batch_results

    predictions = generate_predictions()

    for path, prediction in zip(images, predictions):

        label_path = (

            DATASET.parent /

            "labels/val" /

            f"{path.stem}.txt"

        )

        classes = {

            int(float(line.split()[0]))

            for line in label_path.read_text().splitlines()

            if line.strip()

        }

        actual = (

            "BROKEN" if 0 in classes

            else "GOOD"

        )

        broken_scores = []

        good_scores = []

        if prediction.obb is not None:

            for cls, conf in zip(

                prediction.obb.cls.cpu().tolist(),

                prediction.obb.conf.cpu().tolist()

            ):

                if int(cls) == 0:

                    broken_scores.append(conf)

                elif int(cls) == 1:

                    good_scores.append(conf)

        broken_conf = max(
            broken_scores,
            default=0.0
        )

        good_conf = max(
            good_scores,
            default=0.0
        )

        if broken_conf >= args.broken_conf:

            predicted = "BROKEN"

        elif good_conf >= args.good_conf:

            predicted = "GOOD"

        else:

            predicted = "REVIEW"

        if actual == "BROKEN":

            if predicted == "BROKEN":

                tp += 1

            else:

                fn += 1

                if predicted == "REVIEW":

                    review_broken += 1

        else:

            if predicted == "BROKEN":

                fp += 1

            elif predicted == "GOOD":

                tn += 1

            else:

                review_good += 1

        rows.append({

            "image": path.name,

            "actual": actual,

            "predicted": predicted,

            "broken_confidence": round(
                broken_conf, 5
            ),

            "good_confidence": round(
                good_conf, 5
            )

        })

    if len(rows) != len(images):

        raise RuntimeError(
            "Prediction count mismatch."
        )

    precision = percentage(tp, tp + fp)

    recall = percentage(tp, tp + fn)

    f1 = (

        2 * precision * recall / (precision + recall)

        if precision + recall else 0.0

    )

    report = {

        "total_eggs": len(rows),

        "true_broken": tp,

        "false_broken": fp,

        "correct_good": tn,

        "undetected_broken": fn,

        "broken_sent_to_review": review_broken,

        "good_sent_to_review": review_good,

        "broken_incorrectly_accepted_as_good": (
            fn - review_broken
        ),

        "broken_precision_percent": precision,

        "broken_recall_percent": recall,

        "broken_f1_percent": f1,

        "overall_accuracy_percent": percentage(
            tp + tn,
            len(rows)
        ),

        "review_rate_percent": percentage(
            review_good + review_broken,
            len(rows)
        )

    }

    with (output / "egg_validation.csv").open(

        "w", newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())

        )

        writer.writeheader()

        writer.writerows(rows)

    return report


# ==========================================================
# MAIN VALIDATION
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--imgsz", type=int, default=IMG_SIZE
    )

    parser.add_argument(
        "--batch", type=int, default=BATCH_SIZE
    )

    parser.add_argument(
        "--device", type=int, default=DEVICE
    )

    parser.add_argument(
        "--broken-conf", type=float, default=0.25
    )

    parser.add_argument(
        "--good-conf", type=float, default=0.25
    )

    args = parser.parse_args()

    for threshold in (
        args.broken_conf,
        args.good_conf
    ):

        if not 0 < threshold <= 1:

            parser.error(
                "Confidence must be within (0, 1]."
            )

    timestamp = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).strftime("%Y%m%d_%H%M%S")

    run_name = (
        f"validation_{args.imgsz}_{timestamp}"
    )

    model = YOLO(str(MODEL), task="obb")

    results = model.val(

        data=str(DATASET),

        split="val",

        imgsz=args.imgsz,

        batch=args.batch,

        device=args.device,

        conf=0.001,

        half=False,

        plots=True,

        project=str(REPORT_DIR),

        name=run_name,

        exist_ok=False,

        verbose=True

    )

    output = Path(results.save_dir)

    box = results.box

    rows = []

    for metric_index, class_id in enumerate(

        box.ap_class_index

    ):

        p, r, map50, map5095 = box.class_result(
            metric_index
        )

        f1 = (

            2 * p * r / (p + r)

            if p + r else 0.0

        )

        rows.append({

            "class_id": int(class_id),

            "class": model.names[int(class_id)],

            "precision_percent": round(p * 100, 2),

            "recall_percent": round(r * 100, 2),

            "f1_percent": round(f1 * 100, 2),

            "map50_percent": round(map50 * 100, 2),

            "map50_95_percent": round(map5095 * 100, 2)

        })

    with (output / "class_metrics.csv").open(

        "w", newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())

        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n===== CLASS LEVEL RESULTS =====")

    for row in rows:

        print(json.dumps(row, indent=2))

    egg_report = evaluate_eggs(

        model,

        args,

        output

    )

    speed = results.speed

    report = {

        "model": MODEL.name,

        "imgsz": args.imgsz,

        "classes": rows,

        "mean_map50_percent": float(box.map50 * 100),

        "mean_map50_95_percent": float(box.map * 100),

        "preprocess_ms": float(
            speed.get("preprocess", 0)
        ),

        "inference_ms": float(
            speed.get("inference", 0)
        ),

        "postprocess_ms": float(
            speed.get("postprocess", 0)
        ),

        "egg_classification": egg_report

    }

    with (output / "validation_summary.json").open(

        "w"

    ) as file:

        json.dump(report, file, indent=4)

    print("\n===== EGG LEVEL VALIDATION =====")

    print(json.dumps(egg_report, indent=4))

    print("\n===== PERFORMANCE =====")

    print(
        "Inference per egg:",
        report["inference_ms"],
        "ms"
    )

    print("Reports:", output)


if __name__ == "__main__":
    main()
