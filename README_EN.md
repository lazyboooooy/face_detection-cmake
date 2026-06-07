# Face Detection CPU — Pure CPU Face Detection Decoupled from MediaPipe

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-lightgrey.svg)]()
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)]()

A lightweight, standalone face detection desktop application **decoupled from MediaPipe face_mesh**. Pure CPU inference with zero GPU dependency — detects faces and 6 keypoints (eyes, nose tip, mouth center, ear tragions) in real time via webcam or video file.

> **Based on** Google [MediaPipe 0.10.10](https://github.com/google/mediapipe). Stripped down from the full face_mesh pipeline to keep only the face detection subgraph, removing the 478-keypoint landmark module.

> **中文文档**: [README.md](README.md)

---

## Features

- ✅ **Zero GPU dependency** — pure CPU inference with XNNPACK SIMD acceleration
- ✅ **Lightweight executable** — only 6.8 MB (model: 225 KB)
- ✅ **Real-time detection** — 25–30 FPS on i7-12700H (single-frame inference 3–8 ms)
- ✅ **Multi-face detection** with 6 keypoints per face (eyes, nose, mouth, ears)
- ✅ **Non-blocking pipeline** — renders smoothly even when no face is detected (no deadlock)
- ✅ **Hot-reloadable configuration** — change detection params without recompiling
- ✅ **Video file or webcam input** — auto-detects and switches
- ✅ **Confidence filtering + top-N sorting** — tune `min_detection_confidence` and `max_faces`

---

## Pipeline Architecture

```
   Camera Frame ──▶ PassThroughCalculator ──▶ output_video (always produced)
        │
        └──▶ FaceDetectionShortRangeCpu
                ├── ImageToTensor (128×128)
                ├── TFLite Inference (XNNPACK)
                ├── SSD Anchor Decoder
                └── Weighted NMS (IoU ≥ 0.3)
                        │
                        └──▶ face_detections (optional, may be empty)
                                │
                        OpenCV Rendering (boxes + keypoints)
```

**Core design decision**: Detection rendering is moved **outside** the MediaPipe graph (into OpenCV in `main.cc`). The original face_mesh relied on `FlowLimiterCalculator` back-edge signaling — when no face is detected, `AnnotationOverlayCalculator` waits indefinitely for missing input packets, freezing the pipeline. This project uses `PassThroughCalculator` to guarantee output on every frame, with detection results polled non-blockingly via `QueueSize()`.

---

## Quick Start

### Prerequisites

- **Windows 10/11 x64**
- **Visual Studio 2022** with C++ CMake tools
- **CMake** 3.16+

### Build

```bash
cd face_detection
cmake -B build -S .
cmake --build build --config Release
```

Output: `build/Release/face_detection_cpu.exe`

### Run

```bash
cd build/Release
./face_detection_cpu.exe
```

Uses camera 0 by default. Press any key in the OpenCV window to exit.

### Configuration

Edit `face_detection_config.ini` (auto-copied next to the exe at build time):

```ini
[camera]
camera_index = 0                # Webcam device index

[video]
input =                         # Video file path (leave empty for webcam)
output =                        # Output MP4 (reserved, not yet implemented)

[detection]
min_detection_confidence = 0.5  # Confidence threshold (0.0–1.0)
max_faces = 5                   # Max faces to render (sorted by confidence)

[execution]
num_threads = 2                 # TFLite inference threads (0 = auto)
xnnpack_enable = true           # XNNPACK SIMD acceleration

[paths]
resource_root_dir = resource    # Root for model and graph files
graph_config = graphs/face_detection_desktop_live.pbtxt
```

Command-line overrides (take precedence over INI):

```bash
./face_detection_cpu.exe --input_video_path=D:/video.mp4 --config_file=D:/custom.ini
```

---

## Directory Structure

```
face_detection/
├── CMakeLists.txt                       # Build config (C++17, MSVC)
├── README.md（中文）
├── README_EN.md（English）
├── LICENSE
├── src/
│   ├── main.cc                          # Entry: graph loading, camera, OpenCV rendering
│   ├── glog_config.h                    # GLog pre-include for MSVC
│   └── mediapipe/                       # MediaPipe framework + calculators
│       ├── abseil_log/                  # Abseil log stubs
│       ├── calculators/                 # Core / image / tensor / TFLite / util calculators
│       ├── framework/                   # Graph engine, packets, formats, tools
│       ├── generated_subgraphs/         # Pbtxt → C++ embedded subgraphs
│       ├── gpu/                         # GPU buffer management (Image type only, no OpenGL)
│       ├── tflite_kernels/              # Custom TFLite op kernels
│       └── util/tflite/                 # OpResolver, custom op registration
├── resource/
│   ├── face_detection_config.ini        # Runtime configuration
│   ├── graphs/                          # MediaPipe calculator subgraphs (.pbtxt)
│   └── mediapipe/modules/face_detection/
│       └── face_detection_short_range.tflite  # Detection model (225 KB)
├── 3rdparty/                            # Pre-built third-party dependencies
│   ├── tflite/        (94 MB)           #   opencv/          (62 MB)
│   ├── protobuf/      (36 MB)           #   abseil/          (18 MB)
│   ├── XNNPACK/       (3.7 MB)          #   eigen/           (header-only)
│   └── ... (ruy, cpuinfo, pthreadpool, flatbuffers, etc.)
└── cmake/
    ├── protoc.exe                       # Protocol Buffer compiler
    └── regenerate_subgraphs.py          # Pbtxt → C++ subgraph code generator
```

---

## Detection Model

| Parameter | Value |
|-----------|-------|
| Architecture | SSD (Single Shot MultiBox Detector) |
| Input size | 128×128 RGB |
| Anchors | 896 (4 feature layers, strides [8, 16, 16, 16]) |
| Outputs | Bounding box + 6 keypoints per detection |
| Keypoints | Left eye, right eye, nose tip, mouth center, left ear tragion, right ear tragion |
| Quantization | FP32 (full precision) |
| NMS | Weighted NMS, IoU threshold 0.3 |
| Model size | **225 KB** |

### Keypoint Colors

| Keypoint | Color | BGR Value |
|----------|-------|-----------|
| Left eye | Blue | `(255, 0, 0)` |
| Right eye | Red | `(0, 0, 255)` |
| Nose tip | Yellow | `(0, 255, 255)` |
| Mouth center | Magenta | `(255, 0, 255)` |
| Left ear | Cyan | `(255, 255, 0)` |
| Right ear | Lime green | `(128, 255, 0)` |

---

## Custom TFLite Operators

The project registers 4 custom TFLite ops (down from 6 in the original face_mesh; 2 landmark-specific ops removed):

| Operator | Purpose |
|----------|---------|
| `MaxPoolingWithArgmax2D` | Max pooling with position recording |
| `MaxUnpooling2D` | Max unpooling |
| `Convolution2DTransposeBias` | Transposed convolution with bias |
| `TransformTensorBilinear` | Bilinear tensor transformation |

---

## Comparison with Other Approaches

| Solution | Model | Inference | Dependencies | Model Size | CPU FPS |
|----------|-------|-----------|-------------|------------|---------|
| **This project** | SSD 128×128 (TFLite) | CPU (XNNPACK) | OpenCV + 3rdparty | 225 KB | 25–30 |
| OpenCV Haar | Haar Cascade | CPU | OpenCV | ~900 KB | 30–60 |
| OpenCV DNN | Caffe/MobileNet-SSD | CPU/OpenCL | OpenCV | ~5 MB | 15–25 |
| MediaPipe face_mesh | SSD + Landmark (TFLite) | CPU/GPU | MediaPipe SDK | 2.6 MB | 20–30 |
| YOLO-Face | YOLOv5-n (ONNX) | CPU/GPU | ONNX Runtime | 14 MB | 2–5 (CPU) |

---

## Limitations

- **Short-range model**: 128×128 input resolution — weak on distant or small faces (< 20 px). Swap in `face_detection_full_range.tflite` for long-range use cases.
- **Profile-face robustness**: Detection rate drops significantly for faces rotated beyond 60°, a common limitation of single-stage detectors.
- **Windows only**: Currently MSVC-only. Uses `GetModuleFileNameA` and DirectShow (`CAP_DSHOW`).
- **No video output**: MP4 export is reserved in the config schema but not yet implemented.
- **Large 3rdparty footprint**: ~240 MB of pre-built libraries. Selective source compilation could reduce this to ~50 MB.

---

## Performance (i7-12700H)

| Metric | Value |
|--------|-------|
| Frame processing | 3–8 ms |
| Real-time FPS | 25–30 |
| RAM usage | ~120 MB |
| EXE size | 6.8 MB |
| Model size | 225 KB |

---

## Changes from Original MediaPipe

This project is derived from [MediaPipe](https://github.com/google/mediapipe) 0.10.10 by Google. Original paper: [MediaPipe: A Framework for Building Perception Pipelines](https://arxiv.org/abs/1906.08172).

Differences from the original face_mesh:

- ❌ Removed face landmark (478-keypoint) pipeline
- ❌ Removed GPU/OpenGL dependencies
- ❌ Removed FlowLimiter back-edge mechanism (eliminates deadlock)
- ❌ Removed AnnotationOverlayCalculator (rendering moved to OpenCV)
- ✅ Simplified rendering: externalized from graph to OpenCV layer
- ✅ Added hot-reloadable INI configuration
- ✅ Streamlined from 9+ subgraphs to 5

---

## License

This project is open-sourced under the **Apache License 2.0**. See [LICENSE](LICENSE) for the full text.

The original MediaPipe project is Copyright Google LLC, also under Apache 2.0.

---

## Acknowledgements

- [Google MediaPipe](https://developers.google.com/mediapipe) — original framework and models
- [TensorFlow Lite](https://www.tensorflow.org/lite) — inference engine
- [XNNPACK](https://github.com/google/XNNPACK) — CPU SIMD acceleration
- [OpenCV](https://opencv.org/) — camera I/O and rendering
- [SSD: Single Shot MultiBox Detector](https://arxiv.org/abs/1512.02325) — Liu et al., ECCV 2016
