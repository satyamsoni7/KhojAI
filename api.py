from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from main import load_dataset, process_video, recognize_faces_in_frame, summarize_detections


app = FastAPI(title="Face Recognition API", version="1.0.0")
DATASET_PATH = Path("dataset")


def get_known_faces():
    try:
        return load_dataset(DATASET_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health")
def health():
    known_encodings, known_names = get_known_faces()
    return {
        "status": "ok",
        "dataset_path": str(DATASET_PATH),
        "loaded_images": len(known_encodings),
        "loaded_people": sorted(set(known_names)),
    }


@app.post("/recognize-image")
async def recognize_image(
    file: UploadFile = File(...),
    tolerance: float = Form(0.50),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required.")

    contents = await file.read()
    image_array = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    known_encodings, known_names = get_known_faces()
    matches = recognize_faces_in_frame(
        frame=frame,
        known_encodings=known_encodings,
        known_names=known_names,
        tolerance=tolerance,
    )

    return {
        "filename": file.filename,
        "matches_found": len(matches),
        "matches": matches,
    }


@app.post("/recognize-video")
async def recognize_video(
    file: UploadFile = File(...),
    tolerance: float = Form(0.50),
    frame_skip: int = Form(2),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Video file is required.")

    suffix = Path(file.filename).suffix or ".mp4"
    with NamedTemporaryFile(delete=False, suffix=suffix) as input_temp:
        input_temp.write(await file.read())
        input_video_path = Path(input_temp.name)

    with NamedTemporaryFile(delete=False, suffix=".mp4") as output_temp:
        output_video_path = Path(output_temp.name)

    try:
        known_encodings, known_names = get_known_faces()
        detections = process_video(
            known_encodings=known_encodings,
            known_names=known_names,
            video_path=input_video_path,
            output_path=output_video_path,
            tolerance=tolerance,
            frame_skip=frame_skip,
            display=False,
        )
        summary = summarize_detections(detections)
        return {
            "filename": file.filename,
            "summary": summary,
            "detections": [
                {
                    "frame_number": frame_number,
                    "name": name,
                    "distance": distance,
                }
                for frame_number, name, distance in detections
            ],
            "output_video_path": str(output_video_path),
        }
    finally:
        if input_video_path.exists():
            input_video_path.unlink()
