import argparse
from pathlib import Path

import cv2
import face_recognition
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recognize people from a dataset inside a video."
    )
    parser.add_argument(
        "--dataset",
        default="dataset",
        help="Path to the dataset folder. One subfolder per person.",
    )
    parser.add_argument(
        "--video",
        default="video.mp4",
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Optional output video path with detections drawn.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.50,
        help="Lower values make matching stricter. Default: 0.50",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="Process every Nth frame for better speed. Default: 2",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show the processed video in a window while running.",
    )
    return parser.parse_args()


def get_image_files(folder_path: Path):
    valid_suffixes = {".jpg", ".jpeg", ".png"}
    return sorted(
        file_path
        for file_path in folder_path.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in valid_suffixes
    )


def load_dataset(dataset_path: Path):
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    known_encodings = []
    known_names = []

    person_folders = sorted(path for path in dataset_path.iterdir() if path.is_dir())
    if not person_folders:
        raise ValueError(
            f"No person folders found in dataset: {dataset_path}. "
            "Create folders like dataset/person_1 and add face images."
        )

    for person_folder in person_folders:
        image_files = get_image_files(person_folder)
        if not image_files:
            print(f"Skipping {person_folder.name}: no image files found.")
            continue

        for image_path in image_files:
            image = face_recognition.load_image_file(str(image_path))
            face_locations = face_recognition.face_locations(image, model="hog")

            if not face_locations:
                print(f"Skipping {image_path.name}: no face found.")
                continue

            encodings = face_recognition.face_encodings(
                image,
                known_face_locations=face_locations,
            )
            if not encodings:
                print(f"Skipping {image_path.name}: could not generate encoding.")
                continue

            known_encodings.append(encodings[0])
            known_names.append(person_folder.name)

    if not known_encodings:
        raise ValueError(
            "No valid face encodings were created from the dataset. "
            "Use clearer face images with one visible face."
        )

    return known_encodings, known_names


def create_video_writer(capture: cv2.VideoCapture, output_path: Path):
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 20.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def draw_match(frame, location, label, distance):
    top, right, bottom, left = location
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
    text = f"{label} {distance:.2f}"
    cv2.rectangle(frame, (left, bottom - 30), (right, bottom), (0, 255, 0), cv2.FILLED)
    cv2.putText(
        frame,
        text,
        (left + 6, bottom - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
    )


def recognize_faces_in_frame(frame, known_encodings, known_names, tolerance: float):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    matches = []

    for location, encoding in zip(face_locations, face_encodings):
        distances = face_recognition.face_distance(known_encodings, encoding)
        if len(distances) == 0:
            continue

        best_match_index = int(np.argmin(distances))
        best_distance = float(distances[best_match_index])

        if best_distance <= tolerance:
            name = known_names[best_match_index]
            matches.append(
                {
                    "name": name,
                    "distance": best_distance,
                    "location": {
                        "top": int(location[0]),
                        "right": int(location[1]),
                        "bottom": int(location[2]),
                        "left": int(location[3]),
                    },
                }
            )

    return matches


def process_video(
    known_encodings,
    known_names,
    video_path: Path,
    output_path: Path,
    tolerance: float,
    frame_skip: int,
    display: bool,
):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    writer = create_video_writer(capture, output_path)
    frame_number = 0
    detections = []

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_number += 1
            annotated_frame = frame.copy()

            if frame_number % max(frame_skip, 1) == 0:
                matches = recognize_faces_in_frame(
                    frame=frame,
                    known_encodings=known_encodings,
                    known_names=known_names,
                    tolerance=tolerance,
                )

                for match in matches:
                    location = match["location"]
                    name = match["name"]
                    distance = float(match["distance"])
                    draw_match(
                        annotated_frame,
                        (
                            location["top"],
                            location["right"],
                            location["bottom"],
                            location["left"],
                        ),
                        name,
                        distance,
                    )
                    detections.append((frame_number, name, distance))
                    print(
                        f"{name} found in frame {frame_number} "
                        f"with distance {distance:.4f}"
                    )

            writer.write(annotated_frame)

            if display:
                cv2.imshow("Face Recognition in Video", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        writer.release()
        cv2.destroyAllWindows()

    return detections


def summarize_detections(detections):
    if not detections:
        return {
            "recognized_people": [],
            "total_matched_frames": 0,
            "matched_frame_numbers": [],
        }

    unique_frames = np.unique(np.array([frame for frame, _, _ in detections]))
    unique_names = sorted({name for _, name, _ in detections})
    return {
        "recognized_people": unique_names,
        "total_matched_frames": int(len(unique_frames)),
        "matched_frame_numbers": unique_frames.tolist(),
    }


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    video_path = Path(args.video)
    output_path = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    known_encodings, known_names = load_dataset(dataset_path)
    detections = process_video(
        known_encodings=known_encodings,
        known_names=known_names,
        video_path=video_path,
        output_path=output_path,
        tolerance=args.tolerance,
        frame_skip=args.frame_skip,
        display=args.display,
    )

    if detections:
        summary = summarize_detections(detections)
        print("\nSummary")
        print(f"Recognized people: {', '.join(summary['recognized_people'])}")
        print(f"Total matched frames: {summary['total_matched_frames']}")
        print(
            "Matched frame numbers: "
            f"{', '.join(map(str, summary['matched_frame_numbers']))}"
        )
        print(f"Saved annotated video to: {output_path}")
    else:
        print("No known person from the dataset was found in the video.")


if __name__ == "__main__":
    main()
