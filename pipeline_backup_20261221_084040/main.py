#!/usr/bin/env python3

import cv2
import csv
import yaml
import json
import math
import time
import argparse
import random

from pathlib import Path
from datetime import datetime
from dataclasses import asdict

from egg_detector import EggDetector
from crack_detector import CrackDetector
from state_manager import StateManager
from counter import EggCounter
from zones import Zones
from renderer import Renderer


BASE = Path(__file__).resolve().parent.parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True
    )

    parser.add_argument(
        "--tracking-only",
        action="store_true"
    )

    parser.add_argument(
        "--direction",
        choices=["down","up","left","right"]
    )

    parser.add_argument(
        "--line",
        type=float
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0
    )

    parser.add_argument(
        "--simulate-cracks",
        type=int,
        default=0
    )

    args = parser.parse_args()

    simulated_ids = set()
    rng = random.Random(42)

    if args.simulate_cracks < 0:
        parser.error("Invalid simulation count.")

    if args.simulate_cracks and not args.tracking_only:
        parser.error("Simulation requires --tracking-only.")


    # Load configuration

    config = yaml.safe_load(
        (BASE/"pipeline/config.yaml").read_text()
    )

    if args.direction:

        config["counting"]["direction"] = args.direction

    if args.line is not None:

        config["counting"]["line_position"] = args.line

    line = config["counting"]["line_position"]

    hysteresis = config["counting"]["hysteresis"]

    if not 0 < line < 1:

        parser.error("Counting line must be between 0 and 1.")

    if not 0 <= hysteresis < min(line,1-line):

        parser.error("Invalid counting hysteresis.")


    # Verify models

    egg_model = BASE/config["models"]["egg"]

    crack_model = BASE/config["models"]["crack"]

    if not egg_model.is_file():

        raise FileNotFoundError(egg_model)

    if not args.tracking_only:

        if not crack_model.is_file():

            raise FileNotFoundError(
                f"{crack_model}. "
                "Use --tracking-only until training is ready."
            )


    # Load components

    detector = EggDetector(egg_model, config)

    crack_detector = None

    if not args.tracking_only:

        crack_detector = CrackDetector(
            crack_model,
            config
        )

    states = StateManager()

    counter = EggCounter(config, states)

    renderer = Renderer(config)


    # Open video source

    source = (
        int(args.source)
        if args.source.isdecimal()
        else args.source
    )

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        raise RuntimeError(
            f"Unable to open: {args.source}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(fps) or fps <= 0:

        fps = 25.0


    # Output directory

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (
        BASE/config["output"]["directory"]
        /f"pipeline_{run_id}"
    )

    output.mkdir(parents=True)

    video_path = output/"processed.mp4"

    writer = None

    frame_number = 0

    started = time.perf_counter()

    completed = False

    events = (output/"events.csv").open(
        "w",
        newline=""
    )

    event_writer = csv.writer(events)

    event_writer.writerow([

        "frame",

        "video_seconds",

        "egg_id",

        "event",

        "status",

        "confidence"

    ])


    def save_event(state, event):

        event_writer.writerow([

            frame_number,

            round((frame_number-1)/fps,3),

            state.track_id,

            event,

            state.status(
                config["crack_detection"]["min_inspections"]
            ),

            state.max_crack_confidence

        ])

        events.flush()


    print("="*70)
    print(" HAIRLINE CRACK VIDEO PIPELINE")
    print("="*70)

    print("Source:", args.source)

    print("Tracking only:", args.tracking_only)

    print("FPS:", fps)

    print("Direction:", config["counting"]["direction"])

    print("Counting line:", line)

    print("Output:", output)


    try:

        while True:

            success, frame = cap.read()

            if not success:

                completed = True

                break

            frame_number += 1

            height, width = frame.shape[:2]


            # Initialize output video

            if writer is None:

                writer = cv2.VideoWriter(

                    str(video_path),

                    cv2.VideoWriter_fourcc(*"mp4v"),

                    fps,

                    (width,height)

                )

                if not writer.isOpened():

                    raise RuntimeError(
                        "Cannot create output video."
                    )




            # STAGE 1: Egg detection and tracking

            eggs = detector.detect(frame)

            zone = Zones(config)

            inspect_jobs = []

            counting_jobs = []

            cracks = {}

            interval = config[
                "crack_detection"
            ]["inspect_every"]

            minimum = config[
                "crack_detection"
            ]["min_inspections"]

            # STAGE 2: Zone-based processing

            for egg in eggs:

                state = states.observe(
                    egg["id"],
                    frame_number
                )

                if state.counted:
                    continue

                # Register genuine line crossings.

                crossing = counter.ready_to_count(
                    egg,
                    state,
                    width,
                    height
                )

                action = zone.action(
                    egg,
                    state,
                    width,
                    height
                )

                # Before START: tracking only.

                if action == "wait":
                    continue

                # At or beyond STOP:
                # lock the decision permanently.

                if action in ("lock", "count"):

                    if not state.finalized:

                        states.finalize(
                            egg["id"],
                            frame_number,
                            minimum
                        )

                        save_event(
                            state,
                            "INSPECTION_FINALIZED"
                        )

                    if action == "count" and crossing:

                        counting_jobs.append(egg)

                    continue

                if state.finalized:
                    continue

                if state.cracked:
                    continue

                if crack_detector is None:
                    continue

                # Between START and STOP:
                # run crack inference every third frame.

                if action == "inspect":

                    regular = (
                        frame_number
                        - state.last_inspected
                        >= interval
                    )

                    if regular:

                        inspect_jobs.append(egg)

            # STAGE 3: Crack detection

            if crack_detector and inspect_jobs:

                cracks = crack_detector.inspect(
                    frame,
                    inspect_jobs
                )

                for track_id, hits in cracks.items():

                    state = states.eggs[track_id]

                    if state.finalized or state.counted:
                        continue

                    confidence = max(
                        (
                            hit["confidence"]
                            for hit in hits
                        ),
                        default=None
                    )

                    newly_cracked = states.inspect(
                        track_id,
                        frame_number,
                        confidence
                    )

                    if newly_cracked:

                        save_event(
                            state,
                            "CRACK_CONFIRMED"
                        )

            # STAGE 4: Count finalized eggs

            for egg in counting_jobs:

                state = states.eggs[egg["id"]]

                if not state.finalized:
                    continue

                if counter.update(
                    egg,
                    state,
                    frame_number,
                    width,
                    height
                ):

                    save_event(
                        state,
                        "COUNTED"
                    )

            # STAGE 5: Draw original frame

            counts = counter.summary()

            annotated = renderer.draw(

                frame,

                eggs,

                states,

                cracks,

                counts

            )
            zone.draw(annotated)


            # STAGE 6: Save annotated video

            writer.write(annotated)


            # Live progress logs

            if (
                frame_number
                % config["output"]["log_every"]
                == 0
            ):

                elapsed = (
                    time.perf_counter()-started
                )

                print(

                    f"Frame: {frame_number} | "

                    f"Visible: {len(eggs)} | "

                    f"Total: {counts['total']} | "

                    f"Cracked: {counts['cracked']} | "

                    f"No crack: {counts['no_crack']} | "

                    f"Pending: {counts['uninspected']} | "

                    f"FPS: {frame_number/max(elapsed,0.001):.2f}",

                    flush=True

                )

            if (
                args.max_frames > 0
                and frame_number >= args.max_frames
            ):
                break


    except KeyboardInterrupt:

        print("\nProcessing stopped by user.")


    finally:

        cap.release()

        if writer is not None:

            writer.release()

        events.close()


        # Save individual tracking records

        with (output/"egg_tracks.csv").open(

            "w",

            newline=""

        ) as file:

            if states.eggs:

                rows = [
                    asdict(state)
                    for state in states.eggs.values()
                ]

                csv_writer = csv.DictWriter(

                    file,

                    fieldnames=list(rows[0])

                )

                csv_writer.writeheader()

                csv_writer.writerows(rows)


        # Final summary

        elapsed = time.perf_counter()-started

        summary = counter.summary()

        summary.update({

            "frames": frame_number,

            "unique_tracks": len(states.eggs),

            "tracking_only": args.tracking_only,

            "source_ended": completed,

            "processing_fps": round(
                frame_number/max(elapsed,0.001),
                2
            ),

            "processing_seconds": round(elapsed,2),

            "config": config

        })

        (output/"summary.json").write_text(

            json.dumps(summary,indent=2)

        )

        print("\n===== FINAL SUMMARY =====")

        print(json.dumps(summary,indent=2))

        print("\nOutput:", output)

    if frame_number == 0:

        raise RuntimeError("No video frames were decoded.")


if __name__ == "__main__":

    main()
