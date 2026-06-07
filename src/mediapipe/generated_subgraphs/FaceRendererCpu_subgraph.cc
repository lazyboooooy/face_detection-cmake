#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/subgraph.h"
#include "mediapipe/framework/port/parse_text_proto.h"
namespace mediapipe {
static const char* kCfg = R"pb(
# MediaPipe face detection rendering subgraph (detection only, no landmarks).

# CPU image. (ImageFrame)
input_stream: "IMAGE:input_image"
# Detected faces. (std::vector<Detection>)
input_stream: "DETECTIONS:detections"

# CPU image with rendered data. (ImageFrame)
output_stream: "IMAGE:output_image"

node {
  calculator: "ImagePropertiesCalculator"
  input_stream: "IMAGE:input_image"
  output_stream: "SIZE:image_size"
}

# Converts detections to drawing primitives for annotation overlay.
node {
  calculator: "DetectionsToRenderDataCalculator"
  input_stream: "DETECTIONS:detections"
  output_stream: "RENDER_DATA:detections_render_data"
  node_options: {
    [type.googleapis.com/mediapipe.DetectionsToRenderDataCalculatorOptions] {
      thickness: 4.0
      color { r: 0 g: 255 b: 0 }
    }
  }
}

# Draws annotations and overlays them on top of the input images.
node {
  calculator: "AnnotationOverlayCalculator"
  input_stream: "IMAGE:input_image"
  input_stream: "detections_render_data"
  output_stream: "IMAGE:output_image"
}
)pb";
class FaceRendererCpu : public Subgraph {
 public:
  absl::StatusOr<CalculatorGraphConfig> GetConfig(const SubgraphOptions&) override {
    CalculatorGraphConfig config;
    if (!ParseTextProto(kCfg, &config)) return absl::InternalError("Bad subgraph: FaceRendererCpu");
    return config;
  }
};
REGISTER_MEDIAPIPE_GRAPH(FaceRendererCpu);
}  // namespace mediapipe
