package ddddocr

import "errors"

var (
	// ErrNotInitialized is returned when an operation requires an engine that was not enabled or has been closed.
	ErrNotInitialized = errors.New("ddddocr: engine not initialized")
	// ErrInvalidConfig is returned when conflicting or invalid initialization options are supplied.
	ErrInvalidConfig = errors.New("ddddocr: invalid configuration")
	// ErrInvalidImage is returned when an image payload is empty, too large, malformed, or unsupported.
	ErrInvalidImage = errors.New("ddddocr: invalid image")
	// ErrModelLoad is returned when loading an ONNX model or charset fails.
	ErrModelLoad = errors.New("ddddocr: model load failed")
	// ErrInference is returned when ONNX model inference fails.
	ErrInference = errors.New("ddddocr: inference failed")
	// ErrModeMismatch is returned when calling OCR on a detection-only instance or vice versa.
	ErrModeMismatch = errors.New("ddddocr: mode mismatch")
)
