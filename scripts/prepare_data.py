"""CLI for dataset extraction, CSV combining, custom preprocessing, and webcam collection."""

from __future__ import annotations

import argparse
from pathlib import Path

from gesture_recognition.config import get_data_dir
from gesture_recognition.preprocessing import (
    combine_landmark_csvs,
    extract_hagrid_json_dir,
    extract_image_folder_landmarks,
    preprocess_custom_landmarks,
)


def _collect_webcam(output_csv: Path) -> None:
    import cv2
    import mediapipe as mp
    import pandas as pd

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    rows = []

    print("Press 's' to save a gesture sample, 'q' to quit.")
    try:
        with mp_hands.Hands(max_num_hands=1) as hands:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                        )
                        if (cv2.waitKey(1) & 0xFF) == ord("s"):
                            label = input("Enter label for this gesture: ").strip()
                            coords = [
                                coord
                                for lm in hand_landmarks.landmark
                                for coord in (lm.x, lm.y, lm.z)
                            ]
                            rows.append(coords + [label])
                            print(f"Saved gesture: {label}")

                cv2.imshow("Hand Gesture Data Collection", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not rows:
        print("No samples recorded.")
        return

    columns = (
        [f"x_{i}" for i in range(21)]
        + [f"y_{i}" for i in range(21)]
        + [f"z_{i}" for i in range(21)]
        + ["gesture_label"]
    )
    df_new = pd.DataFrame(rows, columns=columns)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.is_file():
        df_new = pd.concat([pd.read_csv(output_csv), df_new], ignore_index=True)
    df_new.to_csv(output_csv, index=False)
    print(f"Saved samples to '{output_csv}'.")


def main() -> None:
    data_dir = get_data_dir()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_hagrid = subparsers.add_parser("extract-hagrid", help="Convert HaGRID annotation JSONs.")
    p_hagrid.add_argument("--input-dir", type=Path, required=True)
    p_hagrid.add_argument(
        "--output-csv", type=Path, default=data_dir / "datasets" / "hagrid_ml_dataset.csv"
    )
    p_hagrid.add_argument(
        "--output-json", type=Path, default=data_dir / "datasets" / "hagrid_dl_dataset.json"
    )

    p_images = subparsers.add_parser(
        "extract-images", help="Extract MediaPipe landmarks from an image folder."
    )
    p_images.add_argument("--image-folder", type=Path, required=True)
    p_images.add_argument("--label", type=str, required=True)
    p_images.add_argument("--output-csv", type=Path, default=None)

    p_combine = subparsers.add_parser("combine-csv", help="Combine per-gesture landmark CSVs.")
    p_combine.add_argument("--input-dir", type=Path, default=data_dir / "data")
    p_combine.add_argument(
        "--output-csv", type=Path, default=data_dir / "data" / "combined_landmarks.csv"
    )

    p_prep = subparsers.add_parser(
        "preprocess-custom", help="Add pairwise 3D distances and scale custom CSV."
    )
    p_prep.add_argument(
        "--input-csv", type=Path, default=data_dir / "data" / "combined_landmarks.csv"
    )
    p_prep.add_argument(
        "--output-csv", type=Path, default=data_dir / "data" / "preprocessed_data.csv"
    )

    p_collect = subparsers.add_parser("collect-webcam", help="Record webcam landmarks to CSV.")
    p_collect.add_argument(
        "--output-csv", type=Path, default=data_dir / "Project Files" / "gesture_data.csv"
    )

    args = parser.parse_args()
    if args.command == "extract-hagrid":
        ml_n, dl_n = extract_hagrid_json_dir(args.input_dir, args.output_csv, args.output_json)
        print(f"Extracted {ml_n} ML rows and {dl_n} DL records.")
    elif args.command == "extract-images":
        out = args.output_csv or (data_dir / "data" / f"{args.label}_landmarks.csv")
        n = extract_image_folder_landmarks(args.image_folder, args.label, out)
        print(f"Extracted {n} samples to '{out}'.")
    elif args.command == "combine-csv":
        n = combine_landmark_csvs(args.input_dir.glob("*.csv"), args.output_csv)
        print(f"Combined {n} rows into '{args.output_csv}'.")
    elif args.command == "preprocess-custom":
        n = preprocess_custom_landmarks(args.input_csv, args.output_csv)
        print(f"Preprocessed {n} rows into '{args.output_csv}'.")
    elif args.command == "collect-webcam":
        _collect_webcam(args.output_csv)


if __name__ == "__main__":
    main()
