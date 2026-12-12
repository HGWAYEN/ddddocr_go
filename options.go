package ddddocr

import (
	"github.com/HGWAYEN/ddddocr_go/charset"
	"github.com/HGWAYEN/ddddocr_go/preprocessing"
)

// HSVRange is an alias for preprocessing.HSVRange for convenient top-level usage.
type HSVRange = preprocessing.HSVRange

// RangePreset is an alias for charset.RangePreset for convenient top-level usage.
type RangePreset = charset.RangePreset

// Built-in charset range presets re-exported at the top-level package for convenience.
const (
	RangeDigits          = charset.RangeDigits
	RangeLowercase       = charset.RangeLowercase
	RangeUppercase       = charset.RangeUppercase
	RangeLetters         = charset.RangeLetters
	RangeLowercaseDigits = charset.RangeLowercaseDigits
	RangeUppercaseDigits = charset.RangeUppercaseDigits
	RangeAlphanumeric    = charset.RangeAlphanumeric
	RangeNonAlphanumeric = charset.RangeNonAlphanumeric
)

// Config holds initialization settings for DdddOcr.
type Config struct {
	OCR               bool
	Det               bool
	Old               bool
	Beta              bool
	Ensemble          bool
	EnsembleThreshold float64
	UseGPU            bool
	DeviceID          int
	IntraOpThreads    int
	InterOpThreads    int
	SharedLibraryPath string
	ModelDir          string
	OCRModelPath      string
	DetModelPath      string
	OCRModelBytes     []byte
	DetModelBytes     []byte
	CustomONNXPath    string
	CustomCharsetPath string
	CustomONNXBytes   []byte
	CustomCharsetJSON []byte

	// Optional injected session factory (primarily for testing or custom runtimes).
	sessionFactory SessionFactory
}

// Option configures a DdddOcr instance created with New.
type Option func(*Config)

func defaultConfig() Config {
	return Config{
		OCR: true,
	}
}

// WithOCR enables or disables the OCR recognition engine (enabled by default).
func WithOCR(enabled bool) Option {
	return func(c *Config) { c.OCR = enabled }
}

// WithDet enables or disables the YOLOX object detection engine.
// When WithDet(true) is passed without explicitly calling WithOCR(true), OCR is disabled
// unless the caller enables both via WithOCR(true), WithDet(true).
func WithDet(enabled bool) Option {
	return func(c *Config) { c.Det = enabled }
}

// WithDetOnly configures DdddOcr for object detection only (matching Python's DdddOcr(ocr=False, det=True)).
func WithDetOnly() Option {
	return func(c *Config) {
		c.OCR = false
		c.Det = true
	}
}

// WithOld selects the classic/old OCR model (common_old.onnx).
func WithOld() Option {
	return func(c *Config) {
		c.Old = true
		c.Beta = false
	}
}

// WithBeta selects the beta OCR model (common.onnx).
func WithBeta() Option {
	return func(c *Config) {
		c.Beta = true
		c.Old = false
	}
}

// WithEnsemble enables dual-model confidence ensemble mode (common.onnx primary + common_old.onnx
// secondary). When primary per-character confidence drops below threshold (default 0.95), the
// secondary model is automatically consulted and the higher-confidence result is selected.
func WithEnsemble() Option {
	return func(c *Config) {
		c.Ensemble = true
		if c.EnsembleThreshold <= 0 {
			c.EnsembleThreshold = 0.95
		}
	}
}

// WithEnsembleThreshold enables dual-model ensemble mode with a custom minimum per-character
// confidence threshold in (0, 1]. Setting 1.0 always evaluates both models and picks the winner.
func WithEnsembleThreshold(threshold float64) Option {
	return func(c *Config) {
		c.Ensemble = true
		c.EnsembleThreshold = threshold
	}
}

// WithGPU enables GPU execution (CUDA on Linux/Windows, CoreML on macOS) with fallback to CPU.
func WithGPU(deviceID int) Option {
	return func(c *Config) {
		c.UseGPU = true
		c.DeviceID = deviceID
	}
}

// WithThreads sets ONNX Runtime intra-op and inter-op thread counts.
func WithThreads(intraOp, interOp int) Option {
	return func(c *Config) {
		c.IntraOpThreads = intraOp
		c.InterOpThreads = interOp
	}
}

// WithSharedLibraryPath sets the explicit path to libonnxruntime (.dylib / .so / .dll).
func WithSharedLibraryPath(path string) Option {
	return func(c *Config) { c.SharedLibraryPath = path }
}

// WithModelDir sets the directory containing common_old.onnx, common.onnx, and common_det.onnx.
func WithModelDir(dir string) Option {
	return func(c *Config) { c.ModelDir = dir }
}

// WithOCRModelPath sets an explicit file path for the built-in OCR ONNX model.
func WithOCRModelPath(path string) Option {
	return func(c *Config) { c.OCRModelPath = path }
}

// WithDetModelPath sets an explicit file path for the detection ONNX model.
func WithDetModelPath(path string) Option {
	return func(c *Config) { c.DetModelPath = path }
}

// WithOCRModelBytes loads the built-in OCR ONNX model directly from memory (e.g. //go:embed).
func WithOCRModelBytes(data []byte) Option {
	return func(c *Config) { c.OCRModelBytes = data }
}

// WithDetModelBytes loads the detection ONNX model directly from memory (e.g. //go:embed).
func WithDetModelBytes(data []byte) Option {
	return func(c *Config) { c.DetModelBytes = data }
}

// WithCustomModel loads a user-trained ONNX model and its charsets.json file from disk.
func WithCustomModel(onnxPath, charsetPath string) Option {
	return func(c *Config) {
		c.OCR = true
		c.CustomONNXPath = onnxPath
		c.CustomCharsetPath = charsetPath
	}
}

// WithCustomModelBytes loads a user-trained ONNX model and its charsets.json payload from memory.
func WithCustomModelBytes(onnxData, charsetJSON []byte) Option {
	return func(c *Config) {
		c.OCR = true
		c.CustomONNXBytes = onnxData
		c.CustomCharsetJSON = charsetJSON
	}
}

// WithSessionFactory overrides the ONNX session creation backend (useful for unit tests or custom runtimes).
func WithSessionFactory(factory SessionFactory) Option {
	return func(c *Config) { c.sessionFactory = factory }
}

// ClassifyOptions holds per-call options for OCR Classification methods.
type ClassifyOptions struct {
	PNGFix                  bool
	AutoTrimBorder          bool
	HorizontalPad           int
	ColorFilterColors       []string
	ColorFilterCustomRanges []HSVRange
	ContrastFactor          float64
	MedianBlurKernel        int
	BinarizeMethod          preprocessing.BinarizeMethod
	BinarizeThreshold       uint8
	BeamWidth               int
	ExpectedLength          int
	MinCharConfidence       float64
	HasCharsetPreset        bool
	CharsetPreset           RangePreset
	CharsetRangeString      string
	CharsetRangeList        []string
}

// ClassifyOption customizes a single OCR classification call without mutating shared engine state.
type ClassifyOption func(*ClassifyOptions)

// WithPNGFix composites transparent PNG pixels onto a white background before recognition.
func WithPNGFix(enabled bool) ClassifyOption {
	return func(o *ClassifyOptions) { o.PNGFix = enabled }
}

// WithColorFilter retains only the specified preset colors (e.g. "red", "blue", "green").
func WithColorFilter(colors ...string) ClassifyOption {
	return func(o *ClassifyOptions) {
		o.ColorFilterColors = append(o.ColorFilterColors, colors...)
	}
}

// WithCustomColorRanges retains pixels within the specified OpenCV-compatible HSV ranges.
func WithCustomColorRanges(ranges ...HSVRange) ClassifyOption {
	return func(o *ClassifyOptions) {
		o.ColorFilterCustomRanges = append(o.ColorFilterCustomRanges, ranges...)
	}
}

// WithContrast enhances image contrast before OCR (factor > 1 increases contrast, e.g. 1.5).
func WithContrast(factor float64) ClassifyOption {
	return func(o *ClassifyOptions) { o.ContrastFactor = factor }
}

// WithMedianBlur applies a square median filter (odd kernelSize >= 3) to suppress noise lines/dots.
func WithMedianBlur(kernelSize int) ClassifyOption {
	return func(o *ClassifyOptions) { o.MedianBlurKernel = kernelSize }
}

// WithBinarize applies thresholding ("simple", "otsu", or "adaptive") before OCR.
func WithBinarize(method preprocessing.BinarizeMethod, threshold uint8) ClassifyOption {
	return func(o *ClassifyOptions) {
		o.BinarizeMethod = method
		o.BinarizeThreshold = threshold
	}
}

// WithHorizontalPad adds padPx pixels of background-matched margin on left and right sides
// before resizing, helping thin edge characters (such as 'i', 'l', '1') avoid clipping.
func WithHorizontalPad(padPx int) ClassifyOption {
	return func(o *ClassifyOptions) { o.HorizontalPad = padPx }
}

// WithAutoTrimBorder trims uniform outer background margins and thin solid borders before OCR.
func WithAutoTrimBorder(enabled bool) ClassifyOption {
	return func(o *ClassifyOptions) { o.AutoTrimBorder = enabled }
}

// WithBeamWidth enables CTC Prefix Beam Search with the given beam width (e.g. 5 or 8).
// Values <= 1 use fast greedy decoding.
func WithBeamWidth(width int) ClassifyOption {
	return func(o *ClassifyOptions) { o.BeamWidth = width }
}

// WithExpectedLength prefers decoded CTC prefixes with exact length n (enables beam search automatically).
func WithExpectedLength(n int) ClassifyOption {
	return func(o *ClassifyOptions) { o.ExpectedLength = n }
}

// WithMinCharConfidence suppresses emitted characters whose peak frame softmax probability is below thr.
func WithMinCharConfidence(thr float64) ClassifyOption {
	return func(o *ClassifyOptions) { o.MinCharConfidence = thr }
}

// WithCharsetRangePreset restricts recognition for this call using a built-in preset (0-7).
func WithCharsetRangePreset(preset RangePreset) ClassifyOption {
	return func(o *ClassifyOptions) {
		o.HasCharsetPreset = true
		o.CharsetPreset = preset
	}
}

// WithCharsetRange restricts recognition for this call to the characters in s.
func WithCharsetRange(s string) ClassifyOption {
	return func(o *ClassifyOptions) { o.CharsetRangeString = s }
}

// WithCharsetRangeList restricts recognition for this call to the given character tokens.
func WithCharsetRangeList(chars []string) ClassifyOption {
	return func(o *ClassifyOptions) { o.CharsetRangeList = chars }
}
