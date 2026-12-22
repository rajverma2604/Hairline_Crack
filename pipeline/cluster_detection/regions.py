#!/usr/bin/env python3

import cv2
import numpy as np


# ==========================================================
# SUSPICIOUS REGION IDENTIFICATION
# ==========================================================

def propose(image, max_regions=3):

    h, w = image.shape[:2]

    if min(h, w) < 16:
        raise ValueError("Egg crop too small")

    # ------------------------------------------------------
    # HSV COLOR ANALYSIS
    # ------------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    warm_mask = (
        cv2.inRange(
            hsv,
            (0, 45, 25),
            (35, 255, 255)
        )
        |
        cv2.inRange(
            hsv,
            (165, 45, 25),
            (179, 255, 255)
        )
    )

    # ------------------------------------------------------
    # SHELL MASK
    # ------------------------------------------------------

    shell_mask = np.zeros(
        (h, w),
        dtype=np.uint8
    )

    cv2.ellipse(

        shell_mask,

        (w // 2, h // 2),

        (
            max(1, int(0.49 * w)),
            max(1, int(0.49 * h))
        ),

        0,
        0,
        360,
        255,
        -1

    )

    mask = shell_mask

    # ------------------------------------------------------
    # LAB COLOR SPACE
    # ------------------------------------------------------

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    ).astype(np.float32)

    luminance = lab[:, :, 0]

    yellow = (
        lab[:, :, 2]
        - 0.6 * lab[:, :, 1]
    )

    # ------------------------------------------------------
    # ILLUMINATION CORRECTION
    # ------------------------------------------------------

    sigma = max(
        3,
        min(h, w) * 0.055
    )

    background = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigma
    )

    residual = luminance - background

    color_residual = (
        yellow
        - cv2.GaussianBlur(
            yellow,
            (0, 0),
            sigma
        )
    )

    def normalize_positive(values):

        valid = np.abs(
            values[mask > 0]
        )

        scale = max(
            float(np.percentile(valid, 98)),
            2.0
        )

        return np.clip(
            values / scale,
            0,
            1
        )

    color_response = normalize_positive(
        color_residual
    )

    illumination_corrected = np.clip(
        128 + residual * 2,
        0,
        255
    ).astype(np.uint8)

    # ------------------------------------------------------
    # DIRECTIONAL LINE DETECTION
    # ------------------------------------------------------

    line_response = np.zeros(
        (h, w),
        dtype=np.float32
    )

    kernel_lengths = sorted(set([

        7,

        max(
            9,
            int(min(h, w) * 0.045) | 1
        ),

        max(
            13,
            int(min(h, w) * 0.08) | 1
        )

    ]))

    for length in kernel_lengths:

        for angle in range(0, 180, 30):

            kernel = np.zeros(
                (length, length),
                dtype=np.uint8
            )

            center = length // 2

            dx = int(round(
                center * np.cos(
                    np.deg2rad(angle)
                )
            ))

            dy = int(round(
                center * np.sin(
                    np.deg2rad(angle)
                )
            ))

            cv2.line(

                kernel,

                (center - dx, center - dy),

                (center + dx, center + dy),

                1,
                1

            )

            # Detect both bright and dark lines.

            for sign in (1, -1):

                ridge = cv2.morphologyEx(

                    np.maximum(
                        sign * residual,
                        0
                    ),

                    cv2.MORPH_OPEN,

                    kernel

                )

                line_response = np.maximum(
                    line_response,
                    ridge
                )

    line_response = normalize_positive(
        line_response
    )

    # ------------------------------------------------------
    # COMBINED SUSPICIOUS PIXEL SCORE
    # ------------------------------------------------------

    score = (

        0.70 * line_response

        + 0.30 * color_response

    ) * (mask > 0)

    valid_scores = score[mask > 0]

    threshold = max(

        0.20,

        float(
            np.percentile(
                valid_scores,
                90
            )
        )

    )

    candidate_map = (
        np.uint8(score >= threshold) * 255
    )

    candidate_map[mask == 0] = 0

    # ------------------------------------------------------
    # MERGE NEARBY SUSPICIOUS PIXELS
    # ------------------------------------------------------

    kernel_size = max(

        3,

        int(min(h, w) * 0.015) | 1

    )

    merge_kernel = cv2.getStructuringElement(

        cv2.MORPH_ELLIPSE,

        (kernel_size, kernel_size)

    )

    cluster_map = cv2.dilate(

        candidate_map,

        merge_kernel

    )

    # ------------------------------------------------------
    # CONNECTED COMPONENT ANALYSIS
    # ------------------------------------------------------

    count, ids, stats, _ = (
        cv2.connectedComponentsWithStats(
            cluster_map
        )
    )

    candidates = []

    for i in range(1, count):

        x, y, bw, bh, area = map(
            int,
            stats[i]
        )

        original_pixels = (

            (ids == i)

            & (candidate_map > 0)

        )

        pixel_count = np.count_nonzero(
            original_pixels
        )

        if pixel_count < max(
            4,
            int(h * w * 0.00005)
        ):
            continue

        if max(bw, bh) < max(
            5,
            min(h, w) * 0.025
        ):
            continue

        rank = (

            float(
                np.percentile(
                    score[original_pixels],
                    90
                )
            )

            * np.log1p(pixel_count)

        )

        candidates.append((

            rank,

            (x, y, x + bw, y + bh)

        ))

    # ------------------------------------------------------
    # SELECT TOP SUSPICIOUS REGIONS
    # ------------------------------------------------------

    candidates.sort(reverse=True)

    selected = []

    for rank, box in candidates:

        cx = (box[0] + box[2]) / 2

        cy = (box[1] + box[3]) / 2

        duplicate = any(

            abs(
                cx - (b[0] + b[2]) / 2
            ) < w * 0.12

            and

            abs(
                cy - (b[1] + b[3]) / 2
            ) < h * 0.12

            for _, b in selected

        )

        if duplicate:
            continue

        selected.append(
            (rank, box)
        )

        if len(selected) >= max_regions:
            break

    # ------------------------------------------------------
    # INTERMEDIATE OUTPUTS
    # ------------------------------------------------------

    maps = {

        "shell_mask":
            shell_mask,

        "warm_mask":
            warm_mask,

        "illumination_corrected":
            illumination_corrected,

        "color_response":
            np.uint8(color_response * 255),

        "line_response":
            np.uint8(line_response * 255),

        "candidate_map":
            candidate_map,

        "cluster_map":
            cluster_map,

        "score":
            np.uint8(score * 255)

    }

    return selected, maps


# ==========================================================
# REGION-BASED INTERNAL ZOOM
# ==========================================================

def window(image, box, zoom):

    h, w = image.shape[:2]

    window_w = w / zoom

    window_h = h / zoom

    cx = (box[0] + box[2]) / 2

    cy = (box[1] + box[3]) / 2

    offset_x = float(

        np.clip(

            cx - window_w / 2,

            0,

            w - window_w

        )

    )

    offset_y = float(

        np.clip(

            cy - window_h / 2,

            0,

            h - window_h

        )

    )

    matrix = np.array([

        [zoom, 0, -offset_x * zoom],

        [0, zoom, -offset_y * zoom]

    ], dtype=np.float64)

    zoomed = cv2.warpAffine(

        image,

        matrix,

        (w, h),

        flags=cv2.INTER_LINEAR,

        borderMode=cv2.BORDER_REPLICATE

    )

    return zoomed, (
        offset_x,
        offset_y,
        zoom
    )


# ==========================================================
# OVERLAPPING FALLBACK REGIONS
# ==========================================================

def grid_boxes(image, zoom=1.5):

    h, w = image.shape[:2]

    window_w = w / zoom

    window_h = h / zoom

    n = int(
        np.ceil((zoom - 1) / 0.75)
    ) + 1

    return [

        (
            x,
            y,
            x + window_w,
            y + window_h
        )

        for y in np.linspace(
            0,
            h - window_h,
            n
        )

        for x in np.linspace(
            0,
            w - window_w,
            n
        )

    ]

