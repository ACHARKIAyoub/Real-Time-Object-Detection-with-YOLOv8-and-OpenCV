# YOLOv8 Real-Time Detector
Object detection on webcam, images and videos (80 COCO classes).

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python detect.py                      # webcam
python detect.py --source photo.jpg   # image
python detect.py --source video.mp4 --conf 0.5
```

## Credits
Built with Ultralytics YOLOv8 and OpenCV.