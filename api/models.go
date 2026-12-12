package api

import (
	"encoding/json"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

// InitializeRequest matches POST /initialize payload.
type InitializeRequest struct {
	OCR               *bool   `json:"ocr,omitempty"`
	Det               bool    `json:"det"`
	Old               bool    `json:"old"`
	Beta              bool    `json:"beta"`
	Ensemble          bool    `json:"ensemble"`
	EnsembleThreshold float64 `json:"ensemble_threshold,omitempty"`
	UseGPU            bool    `json:"use_gpu"`
	DeviceID          int     `json:"device_id"`
	ImportONNXPath    string  `json:"import_onnx_path"`
	CharsetsPath      string  `json:"charsets_path"`
}

// SwitchModelRequest matches POST /switch-model payload.
type SwitchModelRequest struct {
	ModelType string `json:"model_type"`
	UseGPU    bool   `json:"use_gpu"`
	DeviceID  int    `json:"device_id"`
}

// ToggleFeatureRequest matches POST /toggle-feature payload.
type ToggleFeatureRequest struct {
	Feature string `json:"feature"`
	Enabled bool   `json:"enabled"`
}

// OCRRequest matches POST /ocr payload.
type OCRRequest struct {
	Image                   string          `json:"image"`
	PNGFix                  bool            `json:"png_fix"`
	AutoTrimBorder          bool            `json:"auto_trim_border"`
	HorizontalPad           int             `json:"horizontal_pad,omitempty"`
	BeamWidth               int             `json:"beam_width,omitempty"`
	ExpectedLength          int             `json:"expected_length,omitempty"`
	MinCharConfidence       float64         `json:"min_char_confidence,omitempty"`
	Probability             bool            `json:"probability"`
	ColorFilterColors       []string        `json:"color_filter_colors,omitempty"`
	ColorFilterCustomRanges [][2][3]uint8   `json:"color_filter_custom_ranges,omitempty"`
	CharsetRange            json.RawMessage `json:"charset_range,omitempty"`
}

// DetectionRequest matches POST /detect payload.
type DetectionRequest struct {
	Image string `json:"image"`
}

// SlideMatchRequest matches POST /slide-match payload.
type SlideMatchRequest struct {
	TargetImage     string `json:"target_image"`
	BackgroundImage string `json:"background_image"`
	SimpleTarget    bool   `json:"simple_target"`
}

// SlideComparisonRequest matches POST /slide-comparison payload.
type SlideComparisonRequest struct {
	TargetImage     string `json:"target_image"`
	BackgroundImage string `json:"background_image"`
}

// APIResponse is the standard JSON response wrapper matching the Python server.
type APIResponse struct {
	Success bool   `json:"success"`
	Message string `json:"message"`
	Data    any    `json:"data,omitempty"`
}

// OCRResponse is returned inside APIResponse.Data for POST /ocr.
type OCRResponse struct {
	Text        *string                    `json:"text"`
	Probability *ddddocr.ProbabilityResult `json:"probability"`
}

// DetectionResponse is returned inside APIResponse.Data for POST /detect.
type DetectionResponse struct {
	BBoxes []ddddocr.BBox `json:"bboxes"`
}

// StatusResponse matches GET /status.
type StatusResponse struct {
	ServiceStatus   string   `json:"service_status"`
	LoadedModels    []string `json:"loaded_models"`
	EnabledFeatures []string `json:"enabled_features"`
	Version         string   `json:"version"`
	Uptime          float64  `json:"uptime"`
}

// MCPRequest matches POST /mcp/call.
type MCPRequest struct {
	Method string          `json:"method"`
	Params json.RawMessage `json:"params"`
	ID     any             `json:"id,omitempty"`
}

// MCPError describes an MCP error object.
type MCPError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    any    `json:"data"`
}

// MCPResponse matches POST /mcp/call response.
type MCPResponse struct {
	Result any       `json:"result,omitempty"`
	Error  *MCPError `json:"error,omitempty"`
	ID     any       `json:"id,omitempty"`
}
