#!/usr/bin/env python3

import cv2
import time
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO


# HEIC support and configuration
register_heif_opener()

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE.parent / "models/egg_counting.pt"
RAW_DIR = BASE / "dataset/raw"
CROP_DIR = BASE / "dataset/crops"

DEVICE = 0
IMGSZ = 1280
CONFIDENCE = 0.25
PADDING = 0.03

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"
}


def read_image(path):
    try:
        with Image.open(path) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            pil_image = pil_image.convert("RGB")
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as error:
        print(f"ERROR: Cannot read {path.name}: {error}")
        return None


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model not found: {MODEL_PATH}")

    images = sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise SystemExit("No supported images found in dataset/raw/")

    print("=" * 70)
    print(" HAIRLINE CRACK - EGG CROPPING SERVICE")
    print("=" * 70)

    model = YOLO(str(MODEL_PATH))
    print("Model:", MODEL_PATH.name)
    print("Classes:", model.names)
    print("Input images:", len(images))
    print("Image size:", IMGSZ)
    print("Confidence:", CONFIDENCE)
    print("GPU:", DEVICE)
    print("Padding:", PADDING)
    print("Input:", RAW_DIR)
    print("Output:", CROP_DIR)
    print("=" * 70)

    start = time.perf_counter()
    total_eggs = 0
    processed = 0
    failed = 0
    zero_detections = 0

    for index, path in enumerate(images, 1):
        image = read_image(path)

        if image is None:
            failed += 1
            continue

        height, width = image.shape[:2]

        # Detect individual eggs; YOLO returns original-image coordinates.
        result = model.predict(
            source=image,
            imgsz=IMGSZ,
            conf=CONFIDENCE,
            device=DEVICE,
            max_det=1000,
            verbose=False,
            save=False
        )[0]

        boxes = sorted(
            result.boxes.xyxy.cpu().numpy(),
            key=lambda b: (b[1], b[0])
        )

        egg_count = 0
        if len(boxes) == 0:
            zero_detections += 1

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            # Add 3% of bounding-box width/height on each corresponding side.
            pad_x = int((x2 - x1) * PADDING)
            pad_y = int((y2 - y1) * PADDING)

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(width, x2 + pad_x)
            y2 = min(height, y2 + pad_y)

            if x2 <= x1 or y2 <= y1:
                continue

            # Crop from the original decoded image, not the resized model input.
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            egg_id = egg_count + 1
            filename = (
                f"{path.stem}_{path.suffix[1:].lower()}"
                f"_egg_{egg_id:03d}.jpg"
            )

            output_path = CROP_DIR / filename
            saved = cv2.imwrite(
                str(output_path),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, 100]
            )

            if saved:
                egg_count += 1
            else:
                print(f"ERROR: Cannot save {filename}")

        total_eggs += egg_count
        processed += 1

        print(
            f"[{index}/{len(images)}] "
            f"{path.name} | "
            f"Resolution: {width}x{height} | "
            f"Detected: {len(boxes)} | "
            f"Cropped: {egg_count}"
        )

    elapsed = time.perf_counter() - start
    print("\n" + "=" * 70)
    print(" CROPPING COMPLETED")
    print("=" * 70)
    print("Total input images :", len(images))
    print("Processed images   :", processed)
    print("Failed images      :", failed)
    print("Zero detections    :", zero_detections)
    print("Total egg crops    :", total_eggs)
    print("Processing time    :", f"{elapsed:.2f} seconds")
    print("Output directory   :", CROP_DIR)
    print("Original images modified: NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
