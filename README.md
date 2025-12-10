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
Applies a gaussian blur effect to obscure details.

```bash
python person_anonymizer.py -m blur -st 8
```

### Blackout (`-m black`)
Completely blacks out the detected person area.

```bash
python person_anonymizer.py -m black
```


## 🔧 How It Works

1. **Capture** — Reads frames from webcam or video file
2. **Detect** — YOLO model identifies persons in each frame
3. **Anonymize** — Applies selected method to detected regions
4. **Display** — Shows processed video with matplotlib

## 📋 TODO

### GUI Interface 
- [ ] Add real-time GUI controls for adjusting parameters during live video
- [ ] Keyboard shortcuts for switching anonymization methods (1=pixel, 2=blur, 3=black)
- [ ] Slider for adjusting strength on the fly
- [ ] Toggle bounding boxes with keypress
- [ ] Pause/resume video processing
- [ ] Build a proper GUI using Tkinter, PyQt, or Gradio
- [ ] Settings panel with all parameters
