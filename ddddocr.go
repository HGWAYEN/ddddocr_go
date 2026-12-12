package ddddocr

import (
	"fmt"
	"image"
	"sync"

	"github.com/HGWAYEN/ddddocr_go/charset"
)

// Version is the Go port version aligned with ddddocr v1.6.1.
const Version = "1.6.1-go"

// DdddOcr is the unified facade for OCR recognition, object detection, and slide matching.
// It is safe for concurrent inference calls from multiple goroutines.
type DdddOcr struct {
	mu      sync.RWMutex
	cfg     Config
	ocr     *OCREngine
	det     *DetectionEngine
	slide   *SlideEngine
	closed  bool
}

// New initializes a DdddOcr instance with the given functional options.
// By default (with no options), OCR is enabled (preferring common.onnx for higher accuracy & speed,
// falling back to common_old.onnx if absent) and Slide is enabled.
// Remember to call Close() when the instance is no longer needed.
func New(opts ...Option) (*DdddOcr, error) {
	cfg := defaultConfig()
	for _, fn := range opts {
		if fn != nil {
			fn(&cfg)
		}
	}

	if cfg.Old && cfg.Beta {
		return nil, fmt.Errorf("%w: WithOld and WithBeta cannot both be enabled", ErrInvalidConfig)
	}
	if cfg.DeviceID < 0 {
		return nil, fmt.Errorf("%w: device ID must be non-negative, got %d", ErrInvalidConfig, cfg.DeviceID)
	}

	factory := cfg.sessionFactory
	if factory == nil {
		factory = newORTSession
	}

	d := &DdddOcr{
		cfg:   cfg,
		slide: NewSlideEngine(),
	}

	hasCustomOCR := cfg.CustomONNXPath != "" || len(cfg.CustomONNXBytes) > 0
	if cfg.OCR || hasCustomOCR {
		ocrEngine, err := newOCREngine(cfg, factory)
		if err != nil {
			return nil, err
		}
		d.ocr = ocrEngine
	}

	if cfg.Det {
		detEngine, err := newDetectionEngine(cfg, factory)
		if err != nil {
			_ = d.Close()
			return nil, err
		}
		d.det = detEngine
	}

	return d, nil
}

// NewSlide creates a lightweight DdddOcr instance with only SlideEngine enabled.
// It requires neither ONNX Runtime nor any model files.
func NewSlide() *DdddOcr {
	return &DdddOcr{
		cfg:   Config{OCR: false, Det: false},
		slide: NewSlideEngine(),
	}
}

// Classification performs OCR text recognition on raw image bytes (PNG, JPEG, WEBP, BMP, GIF, TIFF).
func (d *DdddOcr) Classification(imgBytes []byte, opts ...ClassifyOption) (string, error) {
	img, err := DecodeImageBytes(imgBytes)
	if err != nil {
		return "", err
	}
	return d.ClassificationImage(img, opts...)
}

// ClassificationFile performs OCR text recognition on an image file at path.
func (d *DdddOcr) ClassificationFile(path string, opts ...ClassifyOption) (string, error) {
	img, err := DecodeImageFile(path)
	if err != nil {
		return "", err
	}
	return d.ClassificationImage(img, opts...)
}

// ClassificationBase64 performs OCR text recognition on a base64-encoded image string.
func (d *DdddOcr) ClassificationBase64(b64 string, opts ...ClassifyOption) (string, error) {
	img, err := Base64ToImage(b64)
	if err != nil {
		return "", err
	}
	return d.ClassificationImage(img, opts...)
}

// ClassificationImage performs OCR text recognition on a decoded image.Image.
func (d *DdddOcr) ClassificationImage(img image.Image, opts ...ClassifyOption) (string, error) {
	d.mu.RLock()
	ocr := d.ocr
	closed := d.closed
	detOnly := d.det != nil && d.ocr == nil
	d.mu.RUnlock()

	if closed {
		return "", ErrNotInitialized
	}
	if detOnly {
		return "", fmt.Errorf("%w: instance is configured for detection only", ErrModeMismatch)
	}
	if ocr == nil {
		return "", fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.Predict(img, opts...)
}

// ClassificationWithProbability performs OCR recognition on raw image bytes and returns probabilities.
func (d *DdddOcr) ClassificationWithProbability(imgBytes []byte, opts ...ClassifyOption) (*ProbabilityResult, error) {
	img, err := DecodeImageBytes(imgBytes)
	if err != nil {
		return nil, err
	}
	return d.ClassificationImageWithProbability(img, opts...)
}

// ClassificationImageWithProbability performs OCR recognition on an image.Image and returns probabilities.
func (d *DdddOcr) ClassificationImageWithProbability(img image.Image, opts ...ClassifyOption) (*ProbabilityResult, error) {
	d.mu.RLock()
	ocr := d.ocr
	closed := d.closed
	detOnly := d.det != nil && d.ocr == nil
	d.mu.RUnlock()

	if closed {
		return nil, ErrNotInitialized
	}
	if detOnly {
		return nil, fmt.Errorf("%w: instance is configured for detection only", ErrModeMismatch)
	}
	if ocr == nil {
		return nil, fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.PredictWithProbability(img, opts...)
}

// Detection performs YOLOX object detection on raw image bytes and returns bounding boxes [xMin, yMin, xMax, yMax].
func (d *DdddOcr) Detection(imgBytes []byte) ([]BBox, error) {
	img, err := DecodeImageBytes(imgBytes)
	if err != nil {
		return nil, err
	}
	return d.DetectionImage(img)
}

// DetectionFile performs YOLOX object detection on an image file at path.
func (d *DdddOcr) DetectionFile(path string) ([]BBox, error) {
	img, err := DecodeImageFile(path)
	if err != nil {
		return nil, err
	}
	return d.DetectionImage(img)
}

// DetectionBase64 performs YOLOX object detection on a base64-encoded image string.
func (d *DdddOcr) DetectionBase64(b64 string) ([]BBox, error) {
	img, err := Base64ToImage(b64)
	if err != nil {
		return nil, err
	}
	return d.DetectionImage(img)
}

// DetectionImage performs YOLOX object detection on a decoded image.Image.
func (d *DdddOcr) DetectionImage(img image.Image) ([]BBox, error) {
	d.mu.RLock()
	det := d.det
	closed := d.closed
	ocrOnly := d.ocr != nil && d.det == nil
	d.mu.RUnlock()

	if closed {
		return nil, ErrNotInitialized
	}
	if ocrOnly {
		return nil, fmt.Errorf("%w: instance is configured for OCR only", ErrModeMismatch)
	}
	if det == nil {
		return nil, fmt.Errorf("%w: detection engine is not enabled", ErrNotInitialized)
	}
	return det.Predict(img)
}

// SlideMatch performs slider template matching on raw image bytes.
func (d *DdddOcr) SlideMatch(targetBytes, backgroundBytes []byte, simpleTarget bool) (*SlideResult, error) {
	tImg, err := DecodeImageBytes(targetBytes)
	if err != nil {
		return nil, err
	}
	bImg, err := DecodeImageBytes(backgroundBytes)
	if err != nil {
		return nil, err
	}
	return d.SlideMatchImage(tImg, bImg, simpleTarget)
}

// SlideMatchImage performs slider template matching on decoded images.
func (d *DdddOcr) SlideMatchImage(target, background image.Image, simpleTarget bool) (*SlideResult, error) {
	if d.slide == nil {
		return nil, ErrNotInitialized
	}
	return d.slide.SlideMatch(target, background, simpleTarget)
}

// SlideComparison performs slider gap comparison on raw image bytes.
func (d *DdddOcr) SlideComparison(targetBytes, backgroundBytes []byte) (*SlideResult, error) {
	tImg, err := DecodeImageBytes(targetBytes)
	if err != nil {
		return nil, err
	}
	bImg, err := DecodeImageBytes(backgroundBytes)
	if err != nil {
		return nil, err
	}
	return d.SlideComparisonImage(tImg, bImg)
}

// SlideComparisonImage performs slider gap comparison on decoded images.
func (d *DdddOcr) SlideComparisonImage(target, background image.Image) (*SlideResult, error) {
	if d.slide == nil {
		return nil, ErrNotInitialized
	}
	return d.slide.SlideComparison(target, background)
}

// SetRangesPreset restricts OCR recognition using a built-in preset (0-7).
func (d *DdddOcr) SetRangesPreset(preset charset.RangePreset) error {
	d.mu.RLock()
	ocr := d.ocr
	d.mu.RUnlock()
	if ocr == nil {
		return fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.SetRangesPreset(preset)
}

// SetRanges restricts OCR recognition to characters in s.
func (d *DdddOcr) SetRanges(s string) error {
	d.mu.RLock()
	ocr := d.ocr
	d.mu.RUnlock()
	if ocr == nil {
		return fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.SetRangesString(s)
}

// SetRangesList restricts OCR recognition to the specified character tokens.
func (d *DdddOcr) SetRangesList(chars []string) error {
	d.mu.RLock()
	ocr := d.ocr
	d.mu.RUnlock()
	if ocr == nil {
		return fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.SetRangesList(chars)
}

// ClearRanges removes any active character set restriction on the OCR engine.
func (d *DdddOcr) ClearRanges() {
	d.mu.RLock()
	ocr := d.ocr
	d.mu.RUnlock()
	if ocr != nil {
		ocr.ClearRanges()
	}
}

// Charset returns a copy of the active OCR character set.
func (d *DdddOcr) Charset() ([]string, error) {
	d.mu.RLock()
	ocr := d.ocr
	d.mu.RUnlock()
	if ocr == nil {
		return nil, fmt.Errorf("%w: OCR engine is not enabled", ErrNotInitialized)
	}
	return ocr.Charset(), nil
}

// ModelInfo summarizes the enabled engines and ONNX session metadata.
type ModelInfo struct {
	OCREnabled     bool       `json:"ocr_enabled"`
	DetEnabled     bool       `json:"det_enabled"`
	UseGPU         bool       `json:"use_gpu"`
	DeviceID       int        `json:"device_id"`
	OCRModel       *ModelMeta `json:"ocr_model,omitempty"`
	DetectionModel *ModelMeta `json:"detection_model,omitempty"`
}

// GetModelInfo returns runtime metadata for all loaded models.
func (d *DdddOcr) GetModelInfo() ModelInfo {
	d.mu.RLock()
	defer d.mu.RUnlock()

	info := ModelInfo{
		OCREnabled: d.ocr != nil,
		DetEnabled: d.det != nil,
		UseGPU:     d.cfg.UseGPU,
		DeviceID:   d.cfg.DeviceID,
	}
	if d.ocr != nil {
		meta := d.ocr.ModelInfo()
		info.OCRModel = &meta
	}
	if d.det != nil {
		meta := d.det.ModelInfo()
		info.DetectionModel = &meta
	}
	return info
}

// Close releases all ONNX sessions owned by this DdddOcr instance.
func (d *DdddOcr) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()

	if d.closed {
		return nil
	}
	d.closed = true

	var firstErr error
	if d.ocr != nil {
		if err := d.ocr.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		d.ocr = nil
	}
	if d.det != nil {
		if err := d.det.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		d.det = nil
	}
	return firstErr
}
