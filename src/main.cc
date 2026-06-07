#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/strings/str_cat.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/opencv_highgui_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/opencv_video_inc.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/util/ini_config.h"
#include "mediapipe/util/resource_util.h"

#ifdef _WIN32
#include <windows.h>
#endif

// Command-line flags (override INI config values)
ABSL_FLAG(std::string, config_file, "", "Path to face_detection_config.ini");
ABSL_FLAG(std::string, calculator_graph_config_file, "", "Graph config .pbtxt file");
ABSL_FLAG(std::string, input_video_path, "", "Video file (webcam if not set)");
ABSL_FLAG(std::string, output_video_path, "", "Output .mp4 (window if not set)");
// Forward-declare the resource_root_dir flag (defined in resource_util_windows.cc)
ABSL_DECLARE_FLAG(std::string, resource_root_dir);

// Get the directory of the current executable (hardcoded config path base)
static std::string GetExeDir() {
#ifdef _WIN32
  char buf[MAX_PATH];
  DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
  if (len > 0) {
    std::string path(buf, len);
    size_t pos = path.find_last_of("\\/");
    if (pos != std::string::npos) {
      return path.substr(0, pos);
    }
  }
#endif
  return ".";
}

// Hardcoded config file path — loaded from exe directory by default.
// Use --config_file flag to override.
static std::string GetDefaultConfigPath() {
  return GetExeDir() + "/face_detection_config.ini";
}

// Convert a relative path to absolute, using exe directory as base.
// Leaves absolute paths unchanged.
static std::string MakeAbsolute(const std::string& path) {
  if (path.empty()) return path;
#ifdef _WIN32
  // Already absolute: starts with drive letter or UNC
  if (path.size() >= 2 && path[1] == ':') return path;
  if (path.size() >= 2 && path[0] == '\\' && path[1] == '\\') return path;
#endif
  if (path[0] == '/') return path;  // Unix absolute
  return GetExeDir() + "/" + path;
}

// Load configuration from INI file, with command-line overrides.
// Search order:
//   1) --config_file flag (if set)
//   2) <exe_dir>/face_detection_config.ini                (hardcoded default)
//   3) <exe_dir>/resource/face_detection_config.ini       (fallback)
static bool LoadConfiguration(std::string& graph_config,
                              std::string& input_video,
                              std::string& output_video,
                              std::string& resource_root,
                              int& camera_index,
                              float& min_detection_confidence,
                              int& max_faces) {
  mediapipe::IniConfig ini;

  // Determine INI file path
  std::string ini_path = absl::GetFlag(FLAGS_config_file);
  if (ini_path.empty()) {
    // Hardcoded default paths baked into the binary
    std::string exe_dir = GetExeDir();
    const char* candidates[] = {
        "/face_detection_config.ini",            // next to exe
        "/resource/face_detection_config.ini",   // resource subdirectory
    };
    bool found = false;
    for (const char* suffix : candidates) {
      std::string test_path = exe_dir + suffix;
      FILE* test = fopen(test_path.c_str(), "r");
      if (test) {
        fclose(test);
        ini_path = test_path;
        found = true;
        break;
      }
    }
    if (!found) {
      // Use the primary hardcoded path for error message, even if not found
      ini_path = GetDefaultConfigPath();
    }
  }

  if (!ini.LoadFromFile(ini_path)) {
    fprintf(stderr, "WARNING: Could not load config from %s, using command-line flags only\n",
            ini_path.c_str());
  }

  // Apply config values, command-line flags take precedence
  // Paths section — all relative paths are anchored to exe directory
  resource_root = absl::GetFlag(FLAGS_resource_root_dir);
  if (resource_root.empty()) {
    resource_root = MakeAbsolute(ini.Get("paths", "resource_root_dir", "resource"));
  } else {
    resource_root = MakeAbsolute(resource_root);
  }

  graph_config = absl::GetFlag(FLAGS_calculator_graph_config_file);
  if (graph_config.empty()) {
    graph_config = ini.Get("paths", "graph_config",
                           "graphs/face_detection_desktop_live.pbtxt");
  }

  // Video section
  input_video = absl::GetFlag(FLAGS_input_video_path);
  if (input_video.empty()) {
    input_video = ini.Get("video", "input", "");
  }
  if (!input_video.empty()) {
    input_video = MakeAbsolute(input_video);
  }

  output_video = absl::GetFlag(FLAGS_output_video_path);
  if (output_video.empty()) {
    output_video = ini.Get("video", "output", "");
  }

  // Detection section
  min_detection_confidence =
      static_cast<float>(atof(ini.Get("detection", "min_detection_confidence",
                                      "0.5").c_str()));
  max_faces = ini.GetInt("detection", "max_faces", 5);

  // Camera section
  camera_index = ini.GetInt("camera", "camera_index", 0);

  // Print loaded configuration
  fprintf(stderr, "=== Face Detection Configuration ===\n");
  fprintf(stderr, "  config_file:      %s\n", ini_path.c_str());
  fprintf(stderr, "  resource_root_dir: %s\n", resource_root.c_str());
  fprintf(stderr, "  graph_config:      %s\n", graph_config.c_str());
  fprintf(stderr, "  camera_index:      %d\n", camera_index);
  fprintf(stderr, "  input_video:       %s\n",
          input_video.empty() ? "(webcam)" : input_video.c_str());
  fprintf(stderr, "  output_video:      %s\n",
          output_video.empty() ? "(window)" : output_video.c_str());
  fprintf(stderr, "  min_confidence:    %.2f\n", min_detection_confidence);
  fprintf(stderr, "  max_faces:         %d\n", max_faces);
  fprintf(stderr, "  num_threads:       %d\n", ini.GetInt("execution", "num_threads", 2));
  fprintf(stderr, "  xnnpack:           %s\n",
          ini.GetBool("execution", "xnnpack_enable", true) ? "true" : "false");
  fprintf(stderr, "===================================\n");

  return true;
}

// Colors for the 6 face detection keypoints (BGR).
// Order: left_eye, right_eye, nose_tip, mouth_center, left_ear_tragion,
//        right_ear_tragion
static const cv::Scalar kKeypointColors[] = {
    cv::Scalar(255, 0, 0),    // left eye — blue
    cv::Scalar(0, 0, 255),    // right eye — red
    cv::Scalar(0, 255, 255),  // nose — yellow
    cv::Scalar(255, 0, 255),  // mouth — magenta
    cv::Scalar(255, 255, 0),  // left ear — cyan
    cv::Scalar(128, 255, 0),  // right ear — lime green
};

// Render detection boxes and 6 keypoints directly on the frame using OpenCV.
// This avoids depending on MediaPipe's AnnotationOverlayCalculator
// which requires all input streams to have packets and would block
// when no faces are detected.
static void RenderDetections(
    cv::Mat& frame_bgr,
    const std::vector<mediapipe::Detection>& detections) {
  for (const auto& detection : detections) {
    if (!detection.has_location_data()) continue;
    const auto& ld = detection.location_data();
    if (ld.format() != mediapipe::LocationData::BOUNDING_BOX &&
        ld.format() != mediapipe::LocationData::RELATIVE_BOUNDING_BOX)
      continue;

    float x, y, w, h;
    if (ld.format() == mediapipe::LocationData::RELATIVE_BOUNDING_BOX) {
      x = ld.relative_bounding_box().xmin() * frame_bgr.cols;
      y = ld.relative_bounding_box().ymin() * frame_bgr.rows;
      w = ld.relative_bounding_box().width() * frame_bgr.cols;
      h = ld.relative_bounding_box().height() * frame_bgr.rows;
    } else {
      x = ld.bounding_box().xmin();
      y = ld.bounding_box().ymin();
      w = ld.bounding_box().width();
      h = ld.bounding_box().height();
    }

    // Draw bounding box (green)
    cv::Rect rect(static_cast<int>(x), static_cast<int>(y),
                  static_cast<int>(w), static_cast<int>(h));
    cv::rectangle(frame_bgr, rect, cv::Scalar(0, 255, 0), 2);

    // Draw score label if available
    if (detection.score_size() > 0) {
      float score = detection.score(0);
      char label[32];
      snprintf(label, sizeof(label), "%.0f%%", score * 100);
      int baseline;
      cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                    0.5, 1, &baseline);
      int ty = (static_cast<int>(y) - 5 > 0) ? static_cast<int>(y) - 5 : 0;
      cv::rectangle(frame_bgr,
                    cv::Rect(static_cast<int>(x), ty - ts.height,
                             ts.width, ts.height + baseline),
                    cv::Scalar(0, 255, 0), cv::FILLED);
      cv::putText(frame_bgr, label,
                  cv::Point(static_cast<int>(x), ty),
                  cv::FONT_HERSHEY_SIMPLEX, 0.5,
                  cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }

    // Draw 6 detection keypoints (eyes, nose, mouth, ears)
    if (ld.relative_keypoints_size() > 0) {
      for (int kp_idx = 0;
           kp_idx < ld.relative_keypoints_size() && kp_idx < 6; ++kp_idx) {
        const auto& kp = ld.relative_keypoints(kp_idx);
        int kx = static_cast<int>(kp.x() * frame_bgr.cols);
        int ky = static_cast<int>(kp.y() * frame_bgr.rows);
        const auto& color = kKeypointColors[kp_idx % 6];
        cv::circle(frame_bgr, cv::Point(kx, ky), 3, color, cv::FILLED);
        // Optional: draw a small white border for contrast
        cv::circle(frame_bgr, cv::Point(kx, ky), 4,
                   cv::Scalar(255, 255, 255), 1);
      }
    }
  }
}

absl::Status RunMPPGraph() {
  // Load configuration
  std::string resource_root, graph_config, input_video, output_video;
  int camera_index = 0;
  float min_detection_confidence = 0.5f;
  int max_faces = 5;
  LoadConfiguration(graph_config, input_video, output_video, resource_root,
                    camera_index, min_detection_confidence, max_faces);

  // Apply resource_root_dir to the global flag (used by resource_util)
  if (!resource_root.empty()) {
    absl::SetFlag(&FLAGS_resource_root_dir, resource_root);
  }

  fprintf(stderr, "DEBUG: Loading graph config...\n");
  std::string config_content;

  // Resolve graph_config — always relative to resource_root_dir
  {
    std::string relative_config = graph_config;
    std::string abs_root = resource_root + "/";
    if (relative_config.find(abs_root) == 0) {
      relative_config = relative_config.substr(abs_root.size());
    }
    if (relative_config.find("resource/") == 0) {
      relative_config = relative_config.substr(9);
    }
    MP_ASSIGN_OR_RETURN(std::string resolved_path,
                        mediapipe::PathToResourceAsFile(relative_config));
    fprintf(stderr, "DEBUG: Config path resolved: %s\n", resolved_path.c_str());
    MP_RETURN_IF_ERROR(
        mediapipe::file::GetContents(resolved_path, &config_content));
  }
  fprintf(stderr, "DEBUG: Config loaded (%d bytes)\n",
          (int)config_content.size());

  fprintf(stderr, "DEBUG: Parsing config proto...\n");
  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          config_content);
  fprintf(stderr, "DEBUG: Config parsed OK\n");

  fprintf(stderr, "DEBUG: Creating graph...\n");
  mediapipe::CalculatorGraph graph;
  fprintf(stderr, "DEBUG: Initializing graph...\n");
  MP_RETURN_IF_ERROR(graph.Initialize(config));
  fprintf(stderr, "DEBUG: Graph initialized OK!\n");

  cv::VideoCapture capture;
  bool use_video = !input_video.empty();
  if (use_video) {
    FILE* test = fopen(input_video.c_str(), "rb");
    if (!test) {
      return absl::InternalError(absl::StrCat(
          "Video file not found: ", input_video,
          "\n  Specify a valid file in face_detection_config.ini [video] input=...\n"
          "  Or use --input_video_path=<file> on the command line.\n"
          "  Leave input empty to use webcam."));
    }
    fclose(test);
    capture.open(input_video);
  } else {
    fprintf(stderr,
            "INFO: No video file specified, trying webcam (camera %d)...\n",
            camera_index);
    capture.open(camera_index, cv::CAP_DSHOW);
  }
  if (!capture.isOpened()) {
    if (use_video) {
      return absl::InternalError(absl::StrCat(
          "Cannot open video file: ", input_video,
          "\n  The file exists but OpenCV could not decode it."));
    } else {
      return absl::InternalError(
          "Cannot open webcam (camera 0).\n"
          "  Make sure a camera is connected and accessible.\n"
          "  Or specify a video file in face_detection_config.ini [video] input=...");
    }
  }

  const char* kWindowName = "Face Detection";
  fprintf(stderr, "DEBUG: Starting graph run...\n");
  MP_ASSIGN_OR_RETURN(auto output_poller,
                      graph.AddOutputStreamPoller("output_video"));
  MP_ASSIGN_OR_RETURN(auto detection_poller,
                      graph.AddOutputStreamPoller("face_detections"));
  MP_RETURN_IF_ERROR(graph.StartRun({}));

  bool running = true;
  while (running) {
    cv::Mat frame_raw;
    if (!use_video) {
      if (!capture.grab()) continue;
      for (int drain = 0; drain < 10 && capture.grab(); drain++) {
      }
      if (!capture.retrieve(frame_raw) || frame_raw.empty()) continue;
    } else {
      capture >> frame_raw;
      if (frame_raw.empty()) break;
    }
    cv::Mat frame;
    cv::cvtColor(frame_raw, frame, cv::COLOR_BGR2RGB);
    if (!use_video) cv::flip(frame, frame, 1);

    auto input_frame = absl::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, frame.cols, frame.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    cv::Mat input_mat = mediapipe::formats::MatView(input_frame.get());
    frame.copyTo(input_mat);

    size_t ts =
        (double)cv::getTickCount() / cv::getTickFrequency() * 1e6;
    MP_RETURN_IF_ERROR(graph.AddPacketToInputStream(
        "input_video",
        mediapipe::Adopt(input_frame.release()).At(mediapipe::Timestamp(ts))));

    // Wait for output video (always produced by PassThroughCalculator)
    mediapipe::Packet output_packet;
    if (!output_poller.Next(&output_packet)) break;
    auto& output = output_packet.Get<mediapipe::ImageFrame>();
    cv::Mat output_mat = mediapipe::formats::MatView(&output);
    cv::cvtColor(output_mat, output_mat, cv::COLOR_RGB2BGR);

    // Drain any available detection packets without blocking.
    // QueueSize() tells us if a detection packet is ready; we consume
    // all queued packets and render the last one (most recent).
    std::vector<mediapipe::Detection> latest_detections;
    bool has_detections = false;
    while (detection_poller.QueueSize() > 0) {
      mediapipe::Packet detection_packet;
      if (detection_poller.Next(&detection_packet)) {
        latest_detections =
            detection_packet.Get<std::vector<mediapipe::Detection>>();
        has_detections = true;
      }
    }
    if (has_detections) {
      // Filter by confidence threshold from INI config
      std::vector<mediapipe::Detection> filtered;
      for (const auto& d : latest_detections) {
        if (d.score_size() > 0 &&
            d.score(0) >= min_detection_confidence) {
          filtered.push_back(d);
        }
      }
      // Sort by confidence descending, then truncate to max_faces
      std::sort(filtered.begin(), filtered.end(),
                [](const mediapipe::Detection& a,
                   const mediapipe::Detection& b) {
                  float sa = a.score_size() > 0 ? a.score(0) : 0.0f;
                  float sb = b.score_size() > 0 ? b.score(0) : 0.0f;
                  return sa > sb;
                });
      if (max_faces > 0 && (int)filtered.size() > max_faces) {
        filtered.resize(max_faces);
      }
      if (!filtered.empty()) {
        RenderDetections(output_mat, filtered);
      }
    }

    cv::imshow(kWindowName, output_mat);
    if (cv::waitKey(5) >= 0) running = false;
  }

  fprintf(stderr, "DEBUG: Shutting down...\n");
  MP_RETURN_IF_ERROR(graph.CloseInputStream("input_video"));
  return graph.WaitUntilDone();
}

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  absl::ParseCommandLine(argc, argv);
  absl::Status status = RunMPPGraph();
  if (!status.ok()) {
    fprintf(stderr, "ERROR: %s\n", status.ToString().c_str());
    return 1;
  }
  fprintf(stderr, "SUCCESS!\n");
  return 0;
}
