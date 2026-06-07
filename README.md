# Face Detection CPU — 从 MediaPipe 解耦的纯 CPU 人脸检测

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-lightgrey.svg)]()
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)]()

一个从 **MediaPipe face_mesh** 中解耦出的轻量级独立人脸检测桌面端应用。纯 CPU 推理，零 GPU 依赖，通过摄像头或视频文件实时检测人脸及 6 个关键点（双眼、鼻尖、嘴角、耳屏）。

> **基于** Google [MediaPipe 0.10.10](https://github.com/google/mediapipe)，从完整 face_mesh 管线中剥离出人脸检测子图，移除 landmark 关键点定位部分。
>
> **English Documentation**: [README_EN.md](README_EN.md)

---

## 特性

- ✅ **零 GPU 依赖** — 纯 CPU 推理，XNNPACK SIMD 加速
- ✅ **轻量可执行文件** — 仅 6.8 MB（模型 225 KB）
- ✅ **实时检测** — i7-12700H 上 25~30 FPS（单帧推理 3~8ms）
- ✅ **多人脸检测** + 每张脸 6 个关键点（眼/鼻/嘴/耳）
- ✅ **管道不阻塞** — 即使未检测到人脸也不会死锁，画面始终流畅
- ✅ **运行时热配置** — 改参数无需重新编译
- ✅ **视频文件或摄像头输入** — 自动识别切换
- ✅ **置信度过滤 + Top-N 排序** — 可调 `min_detection_confidence` 和 `max_faces`

---

## 管线架构

```
   摄像头帧 ──▶ PassThroughCalculator ──▶ output_video（始终产出，不阻塞）
        │
        └──▶ FaceDetectionShortRangeCpu
                ├── ImageToTensor（128×128）
                ├── TFLite 推理（XNNPACK）
                ├── SSD 锚框解码
                └── Weighted NMS（IoU ≥ 0.3）
                        │
                        └──▶ face_detections（可选，可能为空）
                                │
                        OpenCV 渲染（检测框 + 关键点）
```

**核心设计决策**：将检测结果渲染从 MediaPipe 图内移到图外（OpenCV 层）。原 face_mesh 依赖 `FlowLimiterCalculator` 的回边信号机制，当画面中没有检测到人脸时 `AnnotationOverlayCalculator` 因缺少输入而永久等待，导致管道死锁。本方案用 `PassThroughCalculator` 保证画面始终产出，检测结果通过非阻塞轮询获取，从架构层面消除了死锁。

---

## 快速开始

### 环境要求

- **Windows 10/11 x64**
- **Visual Studio 2022**（含 C++ CMake 工具）
- **CMake** 3.16+

### 构建

```bash
cd face_detection
cmake -B build -S .
cmake --build build --config Release
```

产物位于 `build/Release/face_detection_cpu.exe`。

### 运行

```bash
cd build/Release
./face_detection_cpu.exe
```

默认使用摄像头 0，在 OpenCV 窗口中按任意键退出。

### 配置

编辑 `face_detection_config.ini`（构建时自动复制到 exe 同目录）：

```ini
[camera]
camera_index = 0                # 摄像头编号

[video]
input =                         # 视频文件路径（留空则用摄像头）
output =                        # 输出 MP4（预留，暂未实现）

[detection]
min_detection_confidence = 0.5  # 置信度阈值 0.0~1.0，越高误检越少
max_faces = 5                   # 最多渲染的人脸数（按置信度排序）

[execution]
num_threads = 2                 # TFLite 推理线程数（0 = 自动）
xnnpack_enable = true           # XNNPACK SIMD 加速

[paths]
resource_root_dir = resource    # 模型和图文件根目录
graph_config = graphs/face_detection_desktop_live.pbtxt
```

命令行参数覆盖（优先级高于 INI）：

```bash
./face_detection_cpu.exe --input_video_path=D:/video.mp4 --config_file=D:/custom.ini
```

---

## 目录结构

```
face_detection/
├── CMakeLists.txt                       # 构建配置（C++17, MSVC）
├── README.md
├── LICENSE
├── src/
│   ├── main.cc                          # 入口：加载图、摄像头捕获、OpenCV 渲染
│   ├── glog_config.h                    # GLog 预包含头文件（MSVC）
│   └── mediapipe/                       # MediaPipe 框架 + 计算器
│       ├── abseil_log/                  # Abseil 日志桩
│       ├── calculators/                 # 核心/图像/张量/TFLite/工具 计算器
│       ├── framework/                   # 图执行引擎、包管理、格式定义
│       ├── generated_subgraphs/         # Pbtxt → C++ 嵌入子图
│       ├── gpu/                         # GPU 缓冲管理（仅 Image 类型，无 OpenGL）
│       ├── tflite_kernels/              # 自定义 TFLite 算子内核
│       └── util/tflite/                 # OpResolver、自定义算子注册
├── resource/
│   ├── face_detection_config.ini        # 运行时配置文件
│   ├── graphs/                          # MediaPipe 计算子图（.pbtxt）
│   └── mediapipe/modules/face_detection/
│       └── face_detection_short_range.tflite  # 检测模型（225 KB）
├── 3rdparty/                            # 预编译第三方依赖
│   ├── tflite/        (94 MB)           #   opencv/          (62 MB)
│   ├── protobuf/      (36 MB)           #   abseil/          (18 MB)
│   ├── XNNPACK/       (3.7 MB)          #   eigen/           (仅头文件)
│   └── ...（ruy, cpuinfo, pthreadpool, flatbuffers 等）
└── cmake/
    ├── protoc.exe                       # Protocol Buffer 编译器
    └── regenerate_subgraphs.py          # Pbtxt → C++ 子图代码生成
```

---

## 检测模型

| 参数 | 值 |
|------|-----|
| 架构 | SSD（Single Shot MultiBox Detector） |
| 输入尺寸 | 128×128 RGB |
| 锚框数量 | 896（4 层特征图，步长 [8, 16, 16, 16]） |
| 输出 | 检测框 + 6 个关键点 |
| 关键点 | 左眼、右眼、鼻尖、嘴角、左耳屏、右耳屏 |
| 量化 | FP32（全精度） |
| NMS | Weighted NMS，IoU 阈值 0.3 |
| 模型大小 | **225 KB** |

### 关键点颜色

| 关键点 | 颜色 | BGR 值 |
|--------|------|--------|
| 左眼 | 蓝色 | `(255, 0, 0)` |
| 右眼 | 红色 | `(0, 0, 255)` |
| 鼻尖 | 黄色 | `(0, 255, 255)` |
| 嘴角 | 品红 | `(255, 0, 255)` |
| 左耳 | 青色 | `(255, 255, 0)` |
| 右耳 | 黄绿 | `(128, 255, 0)` |

---

## 自定义 TFLite 算子

项目注册了 4 个自定义 TFLite 算子（原 face_mesh 有 6 个，移除了 2 个 landmark 专用算子）：

| 算子 | 用途 |
|------|------|
| `MaxPoolingWithArgmax2D` | 最大池化 + 位置记录 |
| `MaxUnpooling2D` | 最大反池化 |
| `Convolution2DTransposeBias` | 转置卷积 + 偏置 |
| `TransformTensorBilinear` | 双线性张量变换 |

---

## 与其他方案对比

| 方案 | 模型 | 推理方式 | 依赖 | 模型大小 | CPU FPS |
|------|------|----------|------|----------|---------|
| **本项目** | SSD 128×128 (TFLite) | CPU (XNNPACK) | OpenCV + 3rdparty | 225 KB | 25~30 |
| OpenCV Haar | Haar Cascade | CPU | OpenCV | ~900 KB | 30~60 |
| OpenCV DNN | Caffe/MobileNet-SSD | CPU/OpenCL | OpenCV | ~5 MB | 15~25 |
| MediaPipe face_mesh | SSD + Landmark (TFLite) | CPU/GPU | MediaPipe SDK | 2.6 MB | 20~30 |
| YOLO-Face | YOLOv5-n (ONNX) | CPU/GPU | ONNX Runtime | 14 MB | 2~5（CPU） |

---

## 局限性

- **短距离模型**：128×128 输入分辨率，远距离/小尺寸人脸（< 20px）检测能力弱。如需远距离检测可替换为 `face_detection_full_range.tflite`。
- **侧脸鲁棒性一般**：大角度侧脸（> 60°）检出率显著下降，这是单阶段检测器的通病。
- **仅支持 Windows**：当前仅支持 MSVC 编译，使用了 `GetModuleFileNameA` 和 DirectShow（`CAP_DSHOW`）。
- **无视频输出**：MP4 写入已在配置中预留参数，但尚未实现。
- **第三方库体积大**：预编译依赖约 240 MB，通过源码选择性编译可压缩至约 50 MB。

---

## 性能数据（i7-12700H）

| 指标 | 数值 |
|------|------|
| 单帧处理耗时 | 3~8 ms |
| 实时帧率 | 25~30 FPS |
| 内存占用 | ~120 MB |
| 可执行文件大小 | 6.8 MB |
| 模型大小 | 225 KB |

---

## 与原项目的差异

本项目基于 [MediaPipe](https://github.com/google/mediapipe) 0.10.10（Google 开源多媒体机器学习管线框架）解耦，原论文：[MediaPipe: A Framework for Building Perception Pipelines](https://arxiv.org/abs/1906.08172)。

相比原 face_mesh 的改动：

- ❌ 移除人脸 landmark（478 关键点）管线
- ❌ 移除 GPU/OpenGL 依赖
- ❌ 移除 FlowLimiter 回边机制（消除死锁）
- ❌ 移除 AnnotationOverlayCalculator（渲染移至 OpenCV）
- ✅ 渲染逻辑简化：从图内移至图外
- ✅ 新增 INI 热配置
- ✅ 子图从 9+ 精简为 5 个

---

## 许可证

本项目基于 **Apache License 2.0** 开源，详见 [LICENSE](LICENSE)。

原始 MediaPipe 项目版权归 Google LLC 所有，同样采用 Apache 2.0 协议。

---

## 致谢

- [Google MediaPipe](https://developers.google.com/mediapipe) — 原始框架与模型
- [TensorFlow Lite](https://www.tensorflow.org/lite) — 推理引擎
- [XNNPACK](https://github.com/google/XNNPACK) — CPU SIMD 加速
- [OpenCV](https://opencv.org/) — 摄像头 I/O 与渲染
- [SSD: Single Shot MultiBox Detector](https://arxiv.org/abs/1512.02325) — Liu et al., ECCV 2016
