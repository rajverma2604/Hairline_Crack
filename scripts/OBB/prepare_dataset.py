#!/usr/bin/env python3

import cv2
import csv
import re
import random
import shutil
import argparse
import hashlib
import numpy as np

from pathlib import Path
from collections import Counter, defaultdict


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

SOURCE = BASE / "dataset/Orientated_Training_dataset"

OUTPUT = BASE / "dataset/Training_OBB"

OLD_MANIFEST = BASE / "dataset/Training/manifest.csv"

VAL_RATIO = 0.20

SEED = 42

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASSES = {
    "broken": 0,
    "good": 1
}


# ==========================================================
# SOURCE GROUP IDENTIFICATION
# ==========================================================

def source_group(stem):

    stem = re.sub(
        r"^(broken_|good_)",
        "",
        stem,
        flags=re.IGNORECASE
    )

    match = re.search(
        r"_egg_\d+(?:_|$)",
        stem,
        flags=re.IGNORECASE
    )

    if match:
        return stem[:match.start()]

    raise RuntimeError(
        f"Cannot identify original tray group: {stem}"
    )


# ==========================================================
# READ EXISTING TRAINING SPLIT
# ==========================================================

def existing_split():

    mapping = {}

    if not OLD_MANIFEST.is_file():

        print("Previous manifest unavailable.")

        return mapping

    with OLD_MANIFEST.open(newline="") as file:

        for row in csv.DictReader(file):

            group = row["source_group"].strip()

            split = row["split"].strip()

            if split not in ("train", "val"):
                raise RuntimeError(
                    f"Invalid split: {split}"
                )

            if group in mapping and mapping[group] != split:
                raise RuntimeError(
                    f"Previous split leakage: {group}"
                )

            mapping[group] = split

    return mapping


# ==========================================================
# VALIDATE OBB LABEL
# ==========================================================

def validate_label(path, expected_class, width, height):

    lines = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    if not lines:
        raise RuntimeError(f"Empty label: {path}")

    for line_no, line in enumerate(lines, 1):

        values = np.asarray(
            line.split(),
            dtype=np.float64
        )

        if len(values) != 9:

            raise RuntimeError(
                f"{path}:{line_no}: Expected 9 values"
            )

        if not np.all(np.isfinite(values)):

            raise RuntimeError(
                f"Non-finite values: {path}"
            )

        if values[0] != expected_class:

            raise RuntimeError(
                f"Incorrect class ID: {path}"
            )

        coordinates = values[1:]

        if np.any(coordinates < 0) or np.any(coordinates > 1):

            raise RuntimeError(
                f"Invalid coordinates: {path}"
            )

        points = (
            coordinates.reshape(4, 2)
            * [width, height]
        ).astype(np.float32)

        contour = points.reshape(-1, 1, 2)

        area = abs(cv2.contourArea(contour))

        if area <= 0 or not cv2.isContourConvex(contour):

            raise RuntimeError(
                f"Invalid OBB geometry: {path}"
            )

        rect = cv2.minAreaRect(points)

        rw, rh = rect[1]

        if min(rw, rh) <= 0:

            raise RuntimeError(
                f"Zero-sized OBB: {path}"
            )

        if area / (rw * rh) < 0.98:

            raise RuntimeError(
                f"Non-rectangular OBB: {path}"
            )

    return len(lines)


# ==========================================================
# COLLECT SOURCE DATASET
# ==========================================================

def collect_dataset():

    records = []

    hashes = {}

    for category, class_id in CLASSES.items():

        image_dir = (
            SOURCE / category / f"{category}_images"
        )

        label_dir = (
            SOURCE / category / f"{category}_labels"
        )

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )

        labels = sorted(label_dir.glob("*.txt"))

        if not images:

            raise RuntimeError(
                f"No images: {image_dir}"
            )

        image_stems = [p.stem for p in images]

        if len(image_stems) != len(set(image_stems)):

            raise RuntimeError(
                f"Duplicate image stems: {image_dir}"
            )

        if set(image_stems) != {p.stem for p in labels}:

            raise RuntimeError(
                f"Image-label mismatch: {category}"
            )

        for image_path in images:

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            image = cv2.imread(str(image_path))

            if image is None:

                raise RuntimeError(
                    f"Unreadable image: {image_path}"
                )

            height, width = image.shape[:2]

            annotations = validate_label(

                label_path,

                class_id,

                width,

                height

            )

            digest = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            if digest in hashes:

                raise RuntimeError(
                    f"Duplicate image content:\n"
                    f"{image_path}\n"
                    f"{hashes[digest]}"
                )

            hashes[digest] = image_path

            records.append({

                "category": category,

                "class_id": class_id,

                "source_group": source_group(
                    image_path.stem
                ),

                "image": image_path,

                "label": label_path,

                "annotations": annotations,

                "width": width,

                "height": height,

                "filename": (
                    f"{category}_{image_path.name}"
                )

            })

    return records


# ==========================================================
# GROUPED TRAIN / VALIDATION SPLIT
# ==========================================================

def create_split(records, fresh_split=False):

    groups = defaultdict(list)

    for record in records:

        groups[record["source_group"]].append(record)

    previous = (
        {} if fresh_split
        else existing_split()
    )

    assignment = {}

    for group in groups:

        if group in previous:

            assignment[group] = previous[group]

    fixed_groups = len(assignment)

    new_groups = sorted(
        set(groups) - set(assignment)
    )

    totals = Counter(
        r["category"] for r in records
    )

    targets = {

        category: count * VAL_RATIO

        for category, count in totals.items()

    }

    # Try deterministic grouped assignments and select
    # the closest class-balanced validation distribution.

    rng = random.Random(SEED)

    best_assignment = None

    best_score = float("inf")

    for _ in range(500):

        trial = assignment.copy()

        val_counts = Counter()

        for group, split in trial.items():

            if split == "val":

                val_counts.update(

                    r["category"]

                    for r in groups[group]

                )

        order = new_groups.copy()

        rng.shuffle(order)

        for group in order:

            group_counts = Counter(

                r["category"]

                for r in groups[group]

            )

            current_error = sum(

                ((val_counts[c] - targets[c]) / totals[c]) ** 2

                for c in totals

            )

            candidate_error = sum(

                (
                    (
                        val_counts[c]

                        + group_counts[c]

                        - targets[c]

                    ) / totals[c]

                ) ** 2

                for c in totals

            )

            if candidate_error < current_error:

                trial[group] = "val"

                val_counts.update(group_counts)

            else:

                trial[group] = "train"

        if any(

            val_counts[c] == 0

            or val_counts[c] == totals[c]

            for c in totals

        ):

            continue

        score = sum(

            ((val_counts[c] - targets[c]) / totals[c]) ** 2

            for c in totals

        )

        if score < best_score:

            best_score = score

            best_assignment = trial

    if best_assignment is None:

        raise RuntimeError(

            "Unable to create a valid grouped split. "

            "Check previous group assignments."

        )

    for record in records:

        record["split"] = best_assignment[
            record["source_group"]
        ]

    print("Total source groups:", len(groups))

    print("Previous groups preserved:", fixed_groups)

    print("New source groups:", len(new_groups))

    return records


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--fresh-split",

        action="store_true"

    )

    args = parser.parse_args()

    if OUTPUT.exists():

        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    print("=" * 70)

    print(" YOLO26S OBB DATASET PREPARATION")

    print("=" * 70)

    records = collect_dataset()

    records = create_split(
        records,
        args.fresh_split
    )

    counts = Counter()

    annotation_counts = Counter()

    for record in records:

        key = (
            record["split"],
            record["category"]
        )

        counts[key] += 1

        annotation_counts[key] += record["annotations"]

    for split in ("train", "val"):

        for category in CLASSES:

            if counts[split, category] == 0:

                raise RuntimeError(
                    f"Empty split: {split}/{category}"
                )

    for split in ("train", "val"):

        (OUTPUT / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (OUTPUT / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )

    manifest = []

    for record in records:

        split = record["split"]

        filename = record["filename"]

        image_output = (
            OUTPUT / "images" / split / filename
        )

        label_output = (
            OUTPUT / "labels" / split /
            f"{Path(filename).stem}.txt"
        )

        shutil.copy2(
            record["image"],
            image_output
        )

        shutil.copy2(
            record["label"],
            label_output
        )

        manifest.append({

            "split": split,

            "category": record["category"],

            "class_id": record["class_id"],

            "source_group": record["source_group"],

            "source_image": str(record["image"]),

            "training_image": filename,

            "annotations": record["annotations"],

            "width": record["width"],

            "height": record["height"]

        })

    yaml = f"""path: {OUTPUT}
train: images/train
val: images/val

nc: 2

names:
  0: Broken
  1: Good
"""

    (OUTPUT / "data.yaml").write_text(yaml)

    with (OUTPUT / "manifest.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(manifest[0].keys())

        )

        writer.writeheader()

        writer.writerows(manifest)

    print("\n===== FINAL DATASET SUMMARY =====")

    for key, count in sorted(counts.items()):

        split, category = key

        print(

            f"{split:6} | {category:6} | "

            f"Images: {count:4} | "

            f"Annotations: {annotation_counts[key]}"

        )

    print("Total images:", len(records))

    print(
        "Total annotations:",
        sum(annotation_counts.values())
    )

    print("Output:", OUTPUT)

    print("Original dataset modified: NO")

    print("Image recompression: NO")

    print("Source group leakage: NONE DETECTED")


if __name__ == "__main__":
    main()
