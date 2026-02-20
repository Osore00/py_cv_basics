# 🎯 Real-time Object Detection & Tracking System

A real-time object detection and tracking system using YOLOv8 and OpenCV. This project was created to demonstrate Computer Vision skills for portfolio purposes.

## ✨ Features

- 🎥 **Multiple video sources**: webcam, video files
- 🔍 **Object detection**: using YOLOv8 for detecting objects
- 🎯 **Tracking**: tracking objects across frames with unique ID assignment
- 📊 **Visualization**: bounding boxes, labels with classes and confidence
- 💾 **Saving**: ability to save results to video file
- ⚡ **Optimization**: configurable parameters for speed/accuracy balance

## 🛠️ Technologies

- **Python 3.8+**
- **OpenCV** - video and image processing
- **Ultralytics YOLOv8** - object detection
- **NumPy** - mathematical operations
- **Pytest** - unit testing

## 📦 Installation

### 1. Clone the repository or download the code

```bash
cd cv_python
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

On first run, YOLOv8 will automatically download the model (~6MB for yolov8n.pt).

## 🚀 Usage

### Basic commands

**Run with webcam:**
```bash
python main.py --source 0
```

**Run with video file:**
```bash
python main.py --source path/to/video.mp4
```

**Save results:**
```bash
python main.py --source video.mp4 --output result.mp4
```

**Hide FPS:**
```bash
python main.py --source 0 --no-fps
```

### Controls during execution

- **`q`** - exit program

## ⚙️ Configuration

All settings are located in `config.py`:

### Main parameters:

```python
# YOLO Model
YOLO_MODEL = "yolov8n.pt"  # n=nano, s=small, m=medium, l=large, x=xlarge

# Detection
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence (0.0-1.0)
CLASSES_OF_INTEREST = [0, 2, 3, 5, 7]  # None = all classes

# Tracking
IOU_THRESHOLD = 0.3  # Minimum IoU for matching
MAX_DISAPPEARED = 30  # Frames before removing track

# Visualization
BOX_COLOR = (0, 255, 0)  # BGR: green
DISPLAY_CONFIDENCE = True  # Show confidence
USE_UKRAINIAN = False  # Label translation
```

### YOLOv8 models:

| Model | Size | Speed | Accuracy (mAP) | When to use |
|--------|------|-------|----------------|-------------|
| yolov8n.pt | 6 MB | ~30 FPS | 37.3 | Speed important |
| yolov8s.pt | 22 MB | ~25 FPS | 44.9 | Balanced |
| yolov8m.pt | 52 MB | ~15 FPS | 50.2 | Accuracy important |

### Object classes (COCO):

YOLOv8 recognizes 80 classes. Main ones:
- 0: person
- 2: car
- 3: motorcycle
- 5: bus
- 7: truck
- 16: dog
- 17: cat

Full list in `config.py`

## 🏗️ Project Structure

```
cv_python/
├── main.py              # Main program
├── config.py            # Configuration
├── detector.py          # Detection module (YOLO)
├── tracker.py           # Tracking module
├── utils.py             # Utility functions
├── requirements.txt     # Dependencies
├── tests/              # Unit tests
│   ├── test_utils.py
│   └── test_tracker.py
├── .gitignore          # Git ignore file
├── LICENSE             # MIT License
└── README.md           # Documentation
```

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v
```

Run specific test:

```bash
pytest tests/test_utils.py -v
```

**Test coverage:** 26 tests covering utilities and tracking logic

## 📊 How It Works

### 1. Object Detection

Uses YOLOv8 - a fast and accurate neural network:
- Takes a frame
- Scans the image
- Returns coordinates, classes, and confidence of detected objects

### 2. Object Tracking

Simple IoU (Intersection over Union) based algorithm:
- Compares new detections with previous ones
- If IoU > threshold → same object
- If IoU < threshold → new object
- Assigns unique IDs

### 3. Visualization

- Draws green boxes around objects
- Adds labels: "ID:1 person 0.95"
- Shows FPS and object count

## 🎓 Learning Resources

### Computer Vision basics:
- [OpenCV Python Tutorial](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [PyImageSearch](https://pyimagesearch.com/)

### YOLO:
- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [How YOLO works](https://www.youtube.com/watch?v=ag3DLKsl2vk)

### Object Tracking:
- [SORT Algorithm](https://arxiv.org/abs/1602.00763)

## 🔧 Possible Extensions

The project can be extended for a more comprehensive portfolio:

- [ ] ROS/ROS2 integration
- [ ] Edge device optimization (ONNX, TensorRT)
- [ ] More advanced tracking (Kalman filter, DeepSORT)
- [ ] Analytics (object counting, heat maps)
- [ ] Web interface (Flask/FastAPI)
- [ ] Custom datasets and model fine-tuning

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

Created as a portfolio project for Python/C++ Engineer (Computer Vision) position

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection framework
- [OpenCV](https://opencv.org/) - Computer vision library

---

**Note**: Camera access may require operating system permissions.
