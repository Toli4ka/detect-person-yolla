# 🎭 Person Anonymizer

Real-time person detection and anonymization using YOLO. Automatically detects people in video streams and applies privacy-preserving effects like pixelization, blur, or blackout.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLO](https://img.shields.io/badge/YOLO-v11-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

- **Real-time Detection** — Uses YOLOv11 for fast and accurate person detection
- **Multiple Anonymization Methods** — Choose between pixelization, blur, or blackout
- **Adjustable Strength** — Fine-tune anonymization intensity (0-10 scale)
- **Flexible Input** — Works with webcams or video files
- **Customizable Display** — Toggle bounding boxes and info overlays
- **CLI Interface** — Easy-to-use command line options

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/person-anonymizer.git
cd person-anonymizer

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```txt
ultralytics
opencv-python
matplotlib
click
```

Or install directly:

```bash
pip install ultralytics opencv-python matplotlib click
```

### Basic Usage

```bash
# Run with defaults (webcam, pixelization, strength 5)
python person_anonymizer.py

# Use blur method
python person_anonymizer.py -m blur

# Maximum strength pixelization
python person_anonymizer.py -m pixel -st 10

# Process a video file
python person_anonymizer.py -s /path/to/video.mp4
```

## 📖 CLI Options

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| `--method` | `-m` | Anonymization method: `pixel`, `blur`, `black` | `pixel` |
| `--strength` | `-st` | Anonymization strength (0-10) | `5` |
| `--model` | | Path to YOLO model | `yolo11n-seg.pt` |
| `--confidence` | `-c` | Detection confidence threshold (0.0-1.0) | `0.5` |
| `--camera` | | Camera index | `0` |
| `--source` | `-s` | Video file path (overrides camera) | `None` |
| `--no-boxes` | | Hide bounding boxes and labels | `False` |
| `--no-info` | | Hide FPS and person count overlay | `False` |

### Show Help

```bash
python person_anonymizer.py --help
```

## 🎨 Anonymization Methods

### Pixelization (`-m pixel`)
Applies a mosaic effect by reducing and enlarging the image resolution.

```bash
python person_anonymizer.py -m pixel -st 7
```

### Gaussian Blur (`-m blur`)
Applies a smooth blur effect to obscure details.

```bash
python person_anonymizer.py -m blur -st 8
```

### Blackout (`-m black`)
Completely blacks out the detected person area.

```bash
python person_anonymizer.py -m black
```

## 💪 Strength Guide

| Strength | Effect | Use Case |
|----------|--------|----------|
| 0-2 | Subtle | Light privacy, person still recognizable |
| 3-5 | Medium | Standard privacy protection |
| 6-8 | Strong | High privacy, silhouette only visible |
| 9-10 | Maximum | Complete anonymization |

## 📸 Examples

```bash
# Webcam with strong blur, no UI overlays
python person_anonymizer.py -m blur -st 8 --no-boxes --no-info

# Video file with high confidence threshold
python person_anonymizer.py -s video.mp4 -c 0.7 -m pixel

# Use a different YOLO model
python person_anonymizer.py --model yolo11s-seg.pt

# Use external camera
python person_anonymizer.py --camera 1
```

## 🏗️ Project Structure

```
person-anonymizer/
├── person_anonymizer.py   # Main application
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── yolo11n-seg.pt        # YOLO model (downloaded automatically)
```

## 🔧 How It Works

1. **Capture** — Reads frames from webcam or video file
2. **Detect** — YOLO model identifies persons in each frame
3. **Anonymize** — Applies selected method to detected regions
4. **Display** — Shows processed video with matplotlib

## 📋 Requirements

- Python 3.8+
- Webcam (for live detection) or video file
- ~100MB disk space for YOLO model

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO
- [OpenCV](https://opencv.org/) for image processing
- [Click](https://click.palletsprojects.com/) for CLI interface

---

Made with ❤️ for privacy protection