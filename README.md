# Face Recognition in Video Using AI

This project identifies one or more known people from a dataset and searches for them in a video file using Python, OpenCV, and the `face_recognition` library.

## Project Structure

```text
project/
|-- dataset/
|   |-- person_1/
|   |   |-- img1.jpg
|   |   |-- img2.jpg
|   |-- person_2/
|   |   |-- img1.jpg
|-- video.mp4
|-- main.py
|-- requirements.txt
|-- README.md
```

## Features

- Detect faces in video frames
- Match people from a dataset of face images
- Draw a green bounding box around recognized faces
- Print the frame number and name where each person is found
- Save an output video with detections

## Technologies Used

- Python
- OpenCV
- face_recognition
- NumPy

## How It Works

1. Load all person folders from `dataset/`
2. Extract face encodings from each image
3. Read the video (`video.mp4`) frame by frame
4. Detect faces in each frame
5. Generate face encodings for detected faces
6. Compare each detected face with known dataset encodings
7. Mark recognized faces and print frame number with person name

## Installation

1. Create a virtual environment:

```powershell
python -m venv .venv
```

2. Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run the Project

Prepare your dataset and video in the project folder:

- `dataset/person_name/` : one folder per person
- Add 2 to 10 clear images for each person
- `video.mp4` : video where the person should be detected

Example:

```text
dataset/
|-- alice/
|   |-- 1.jpg
|   |-- 2.jpg
|-- bob/
|   |-- 1.jpg
|   |-- 2.jpg
```

Run:

```powershell
python main.py --dataset dataset --video video.mp4 --display
```

You can also save output to a custom file:

```powershell
python main.py --dataset dataset --video video.mp4 --output result.mp4 --display
```

## Test With Thunder Client

This project can also run as an API for testing in Thunder Client.

Install the new API dependencies:

```powershell
pip install -r requirements.txt
```

Start the API server:

```powershell
uvicorn api:app --reload
```

By default the API runs at:

```text
http://127.0.0.1:8000
```

### 1. Health Check

- Method: `GET`
- URL: `http://127.0.0.1:8000/health`

### 2. Test With an Image

- Method: `POST`
- URL: `http://127.0.0.1:8000/recognize-image`
- Body type: `form-data`
- Fields:
  - `file` : choose an image file
  - `tolerance` : example `0.50`

### 3. Test With a Video

- Method: `POST`
- URL: `http://127.0.0.1:8000/recognize-video`
- Body type: `form-data`
- Fields:
  - `file` : choose a video file
  - `tolerance` : example `0.50`
  - `frame_skip` : example `2`

The response will return JSON with recognized names and frame details.

## Useful Options

- `--tolerance 0.50` : lower value means stricter face matching
- `--frame-skip 2` : processes every 2nd frame for faster execution
- `--display` : shows the video window during processing

Example:

```powershell
python main.py --dataset dataset --video video.mp4 --tolerance 0.45 --frame-skip 3 --display
```

## Sample Output

- Console:

```text
Person found in frame 45 with distance 0.4123
```

- Video:
  - Green rectangle around the recognized face
  - Output saved as `output.mp4`

## Limitations

- Needs clear and front-facing images in the dataset
- Performance depends on lighting and video quality
- Similar-looking faces may cause false matches
- `face_recognition` installation can be difficult on some systems

## How To Proceed Further

### 1. Improve Accuracy

- Use multiple images of the same person and store multiple encodings
- Resize frames carefully instead of skipping too many frames
- Tune the `tolerance` value based on your dataset

### 2. Improve Speed

- Resize each frame before detection
- Process every nth frame
- Use a GPU-based pipeline later if needed

### 3. Add More Features

- Real-time webcam recognition
- Multi-person recognition with labels
- Person attendance logging
- Unknown person alerts
- Track the same person across frames

### 4. Move Toward a Custom ML Model

Right now this project uses a prebuilt face embedding model from `face_recognition`. If you want to build your own ML model later, this is the usual path:

1. Collect a dataset with many images per person
2. Detect and align faces
3. Train a face embedding or face classification model
4. Evaluate accuracy using validation data
5. Deploy the model for video inference

Good next-step models and tools:

- FaceNet
- ArcFace
- InsightFace
- DeepFace

## Next Dataset Step

Start with a small dataset first:

- 2 to 5 people
- 5 to 10 images per person
- Use different face angles and lighting
- Keep only one clear face per image

Suggested structure:

```text
dataset/
|-- person_1/
|   |-- img1.jpg
|   |-- img2.jpg
|   |-- img3.jpg
|-- person_2/
|   |-- img1.jpg
|   |-- img2.jpg
```

This will help you later when you move from simple matching to a trained classifier model.

## Applications

- Security and CCTV monitoring
- Attendance systems
- Criminal identification support
- Smart surveillance

## References

- OpenCV Documentation
- face_recognition Library Documentation
- Research papers on face detection and face embeddings
