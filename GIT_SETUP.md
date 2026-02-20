# Git Setup Instructions

## Initial Commit

The project has been initialized with Git. Here's what you need to do next:

### 1. Make initial commit

```bash
cd /home/alisar/cv_python
git commit -m "Initial commit: Real-time object detection and tracking system

- YOLOv8 integration for object detection
- IoU-based tracking algorithm
- Support for webcam and video file input
- 26 unit tests with 100% pass rate
- Comprehensive documentation"
```

### 2. Create GitHub repository

Go to GitHub and create a new repository (e.g., `cv-object-detection-tracking`)

**Important:** Do NOT initialize with README, .gitignore, or license (we already have them)

### 3. Add remote and push

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your values:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

### 4. Optional: Add topics/tags on GitHub

Add these topics to your repository for better discoverability:
- `computer-vision`
- `object-detection`
- `object-tracking`
- `yolov8`
- `opencv`
- `python`
- `deep-learning`
- `real-time`
- `portfolio-project`

### 5. Optional: Add demo video/GIF

1. Record a demo of the system in action
2. Upload to GitHub repository or external hosting
3. Add to README:

```markdown
## 🎬 Demo

![Demo](path/to/demo.gif)
```

## What's included in the repository:

```
✅ Source code (config.py, detector.py, tracker.py, main.py, utils.py)
✅ Unit tests (26 tests, 100% pass rate)
✅ Documentation (comprehensive README.md)
✅ Requirements (requirements.txt)
✅ Git configuration (.gitignore)
✅ License (MIT)
```

## Files excluded from Git (.gitignore):

- Virtual environments (venv/, pcv_env/)
- Python cache (__pycache__/, *.pyc)
- IDE files (.vscode/, .idea/)
- YOLO model files (*.pt) - too large, will download automatically
- Video files (*.mp4, *.avi) - too large
- Test outputs and logs

## Best practices:

### Commit message format:
```
feat: Add new feature
fix: Fix bug in tracking algorithm
docs: Update README
test: Add new unit tests
refactor: Improve code structure
perf: Optimize detection speed
```

### Before pushing:
1. Run tests: `pytest tests/ -v`
2. Check code quality: `flake8 *.py` (if installed)
3. Review changes: `git diff --staged`

## Repository description suggestion:

```
Real-time object detection and tracking system using YOLOv8 and OpenCV. 
Features webcam/video support, IoU-based tracking, and comprehensive unit tests. 
Portfolio project demonstrating Computer Vision skills.
```

## README badges (optional):

Add these to the top of README.md:

```markdown
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Tests](https://img.shields.io/badge/tests-26%20passed-brightgreen.svg)
```
