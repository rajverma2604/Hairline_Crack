#!/usr/bin/env python3

import csv
import json
import torch
import shutil
import argparse

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

PRETRAINED_MODEL = BASE / "models/yolo26s-obb.pt"

# REFERENCE_MODEL = BASE / "models/hairline_crack_detector.pt"
REFERENCE_MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

FINAL_MODEL = BASE / "models/hairline_crack_yolo26s_obb.pt"

DATASET = BASE / "dataset/Training_OBB/data.yaml"

TRAINING_DIR = BASE / "training/OBB"

HISTORY_DIR = BASE / "models/history"

DEVICE = 1

EPOCHS = 150

IMG_SIZE = 1280

BATCH_SIZE = 4


# ==========================================================
# VERIFY DATASET
# ==========================================================

def verify_dataset():

    manifest = DATASET.parent / "manifest.csv"

    if not DATASET.is_file():

        raise FileNotFoundError(DATASET)

    if not manifest.is_file():

        raise FileNotFoundError(manifest)

    groups = {}

    counts = {}

    with manifest.open(newline="") as file:

        for row in csv.DictReader(file):

            group = row["source_group"]

            split = row["split"]

            category = row["category"]

            if group in groups and groups[group] != split:

                raise RuntimeError(
                    f"Dataset leakage: {group}"
                )

            groups[group] = split

            image = (

                DATASET.parent /

                "images" /

                split /

                row["training_image"]

            )

            label = (

                DATASET.parent /

                "labels" /

                split /

                f"{image.stem}.txt"

            )

            if not image.is_file():

                raise FileNotFoundError(image)

            if not label.is_file():

                raise FileNotFoundError(label)

            lines = [

                line.split()

                for line in label.read_text().splitlines()

                if line.strip()

            ]

            if not lines:

                raise RuntimeError(
                    f"Empty OBB label: {label}"
                )

            expected_class = int(row["class_id"])

            for line in lines:

                if len(line) != 9:

                    raise RuntimeError(
                        f"Invalid OBB format: {label}"
                    )

                if float(line[0]) != expected_class:

                    raise RuntimeError(
                        f"Wrong class: {label}"
                    )

            key = (split, category)

            counts[key] = counts.get(key, 0) + 1

    print("\n===== DATASET DISTRIBUTION =====")

    for key, count in sorted(counts.items()):

        print(key, count)

    print("Dataset leakage: NONE DETECTED")


# ==========================================================
# SAVE BEST MODEL
# ==========================================================

def save_best_model(model):

    run_dir = Path(model.trainer.save_dir)

    best_model = run_dir / "weights/best.pt"

    if not best_model.is_file():

        raise FileNotFoundError(best_model)

    if FINAL_MODEL.exists():

        HISTORY_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).strftime("%Y%m%d_%H%M%S")

        backup = HISTORY_DIR / (
            f"{FINAL_MODEL.stem}_{timestamp}.pt"
        )

        shutil.copy2(
            FINAL_MODEL,
            backup
        )

        print("Previous OBB model backed up:", backup)

    shutil.copy2(
        best_model,
        FINAL_MODEL
    )

    print("\n===== TRAINING COMPLETED =====")

    print("Best weights:", best_model)

    print("Final model:", FINAL_MODEL)

    print("Training reports:", run_dir)


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=EPOCHS
    )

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
        "--resume", type=Path, default=None
    )

    args = parser.parse_args()

    verify_dataset()

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable.")

    if torch.cuda.device_count() <= args.device:

        raise RuntimeError(
            f"GPU {args.device} unavailable."
        )

    if args.resume:

        if not args.resume.is_file():

            raise FileNotFoundError(args.resume)

        print("Resuming:", args.resume)

        model = YOLO(str(args.resume), task="obb")

        model.train(resume=True)

        save_best_model(model)

        return

    for path in (
        PRETRAINED_MODEL,
        REFERENCE_MODEL
    ):

        if not path.is_file():

            raise FileNotFoundError(path)

    timestamp = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).strftime("%Y%m%d_%H%M%S")

    run_name = (
        f"yolo26s_obb_{args.imgsz}_{timestamp}"
    )

    reference = YOLO(str(REFERENCE_MODEL))

    previous_args = reference.ckpt.get(
        "train_args", {}
    )

    if not previous_args:

        raise RuntimeError(
            "Reference training configuration unavailable."
        )

    allowed = {

        "optimizer",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "warmup_momentum",
        "warmup_bias_lr",
        "cos_lr",
        "patience",
        "amp",
        "seed",
        "deterministic",
        "workers",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "fliplr",
        "flipud"

    }

    train_args = {

        key: value

        for key, value in previous_args.items()

        if key in allowed

        and key in DEFAULT_CFG_DICT

    }

    del reference

    train_args.update({

        "data": str(DATASET),

        "epochs": args.epochs,

        "imgsz": args.imgsz,

        "batch": args.batch,

        "device": args.device,

        "project": str(TRAINING_DIR),

        "name": run_name,

        "optimizer": "AdamW",

        "lr0": 0.0005,

        "patience": 35,

        "amp": True,

        "seed": 42,

        "deterministic": True,

        "mosaic": 0.0,

        "mixup": 0.0,

        "copy_paste": 0.0,

        "multi_scale": 0.0,

        "pretrained": True,

        "resume": False,

        "exist_ok": False,

        "save": True,

        "save_period": 10,

        "plots": True,

        "val": True

    })

    print("=" * 75)

    print(" YOLO26S OBB HAIRLINE CRACK TRAINING")

    print("=" * 75)

    print("Pretrained model:", PRETRAINED_MODEL)

    print("Reference model:", REFERENCE_MODEL)

    print("Dataset:", DATASET)

    print("GPU:", torch.cuda.get_device_name(args.device))

    print("Class 0: Broken")

    print("Class 1: Good")

    print(json.dumps(
        train_args,
        indent=4,
        default=str
    ))

    model = YOLO(
        str(PRETRAINED_MODEL),
        task="obb"
    )

    model.train(**train_args)

    save_best_model(model)


if __name__ == "__main__":
    main()
