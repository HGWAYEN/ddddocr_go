package ddddocr

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"strings"
	"sync"

	"github.com/HGWAYEN/ddddocr_go/charset"
	"github.com/HGWAYEN/ddddocr_go/preprocessing"
)

// ProbabilityResult contains the decoded text along with per-timestep softmax probabilities.
type ProbabilityResult struct {
	Text          string      `json:"text"`
	Probabilities [][]float32 `json:"probabilities"`
	Charset       []string    `json:"charset"`
	Confidence    float64     `json:"confidence"`
}

// OCREngine executes text recognition using an ONNX CRNN/CTC model.
// When ensemble mode is enabled, it also holds a secondary model for low-confidence fallback.
type OCREngine struct {
	mu                sync.RWMutex
	session           InferenceSession
	charsets          *charset.Manager
	fallbackSession   InferenceSession
	fallbackCharsets  *charset.Manager
	ensembleThreshold float64
	useCustom         bool
	word              bool
	resize            []int
	channel           int
	closed            bool
}

func newOCREngine(cfg Config, factory SessionFactory) (*OCREngine, error) {
	useCustom := cfg.CustomONNXPath != "" || len(cfg.CustomONNXBytes) > 0
	var (
		session           InferenceSession
		charMgr           *charset.Manager
		fallbackSession   InferenceSession
		fallbackCharsets  *charset.Manager
		ensembleThreshold = cfg.EnsembleThreshold
		word              bool
		resize            = []int{64, 64}
		channel           = 1
		err               error
	)

	sessCfg := SessionConfig{
		UseGPU:            cfg.UseGPU,
		DeviceID:          cfg.DeviceID,
		IntraOpThreads:    cfg.IntraOpThreads,
		InterOpThreads:    cfg.InterOpThreads,
		SharedLibraryPath: cfg.SharedLibraryPath,
	}

	if useCustom {
		var customCfg *charset.CustomCharsetConfig
		if len(cfg.CustomCharsetJSON) > 0 {
			customCfg, err = charset.ParseCustomCharsetConfig(cfg.CustomCharsetJSON)
		} else {
			if cfg.CustomCharsetPath == "" {
				return nil, fmt.Errorf("%w: custom model requires charset file path or JSON bytes", ErrInvalidConfig)
			}
			customCfg, err = charset.LoadCustomCharsetFile(cfg.CustomCharsetPath)
		}
		if err != nil {
			return nil, fmt.Errorf("%w: %v", ErrModelLoad, err)
		}

		if len(cfg.CustomONNXBytes) > 0 {
			sessCfg.ModelBytes = cfg.CustomONNXBytes
		} else {
			sessCfg.ModelPath = cfg.CustomONNXPath
		}

		session, err = factory(sessCfg)
		if err != nil {
			return nil, err
		}

		charMgr = charset.NewManager(customCfg.Charset)
		word = customCfg.Word
		resize = customCfg.Image
		channel = customCfg.Channel
	} else {
		useBeta := cfg.Beta
		if len(cfg.OCRModelBytes) > 0 {
			sessCfg.ModelBytes = cfg.OCRModelBytes
		} else {
			if cfg.Old {
				modelPath, rErr := resolveModelPath("common_old.onnx", cfg.OCRModelPath, cfg.ModelDir)
				if rErr != nil {
					return nil, rErr
				}
				sessCfg.ModelPath = modelPath
				useBeta = false
			} else if cfg.Beta {
				modelPath, rErr := resolveModelPath("common.onnx", cfg.OCRModelPath, cfg.ModelDir)
				if rErr != nil {
					return nil, rErr
				}
				sessCfg.ModelPath = modelPath
				useBeta = true
			} else {
				// Default: prefer common.onnx (beta: higher accuracy),
				// falling back automatically to common_old.onnx if common.onnx is absent.
				if cfg.OCRModelPath != "" {
					modelPath, rErr := resolveModelPath("", cfg.OCRModelPath, cfg.ModelDir)
					if rErr != nil {
						return nil, rErr
					}
					sessCfg.ModelPath = modelPath
					useBeta = !strings.Contains(strings.ToLower(filepath.Base(modelPath)), "old")
				} else if modelPath, rErr := resolveModelPath("common.onnx", "", cfg.ModelDir); rErr == nil {
					sessCfg.ModelPath = modelPath
					useBeta = true
				} else if oldPath, oldErr := resolveModelPath("common_old.onnx", "", cfg.ModelDir); oldErr == nil {
					sessCfg.ModelPath = oldPath
					useBeta = false
				} else {
					return nil, rErr
				}
			}
		}

		session, err = factory(sessCfg)
		if err != nil {
			return nil, err
		}

		charMgr = charset.NewDefaultManager(!useBeta, useBeta)

		// Optional dual-model ensemble: load the complementary built-in model as secondary.
		if cfg.Ensemble && len(cfg.OCRModelBytes) == 0 && cfg.OCRModelPath == "" {
			if ensembleThreshold <= 0 {
				ensembleThreshold = 0.95
			}
			secFile := "common_old.onnx"
			secBeta := false
			if !useBeta {
				secFile = "common.onnx"
				secBeta = true
			}
			if secPath, sErr := resolveModelPath(secFile, "", cfg.ModelDir); sErr == nil {
				secCfg := sessCfg
				secCfg.ModelPath = secPath
				secCfg.ModelBytes = nil
				if secSess, fErr := factory(secCfg); fErr == nil {
					fallbackSession = secSess
					fallbackCharsets = charset.NewDefaultManager(!secBeta, secBeta)
				}
			}
		}
	}

	return &OCREngine{
		session:           session,
		charsets:          charMgr,
		fallbackSession:   fallbackSession,
		fallbackCharsets:  fallbackCharsets,
		ensembleThreshold: ensembleThreshold,
		useCustom:         useCustom,
		word:              word,
		resize:            resize,
		channel:           channel,
	}, nil
}

// Predict performs OCR recognition on an already-decoded image and returns the recognized text.
func (e *OCREngine) Predict(img image.Image, opts ...ClassifyOption) (string, error) {
	if err := validateImageBounds(img); err != nil {
		return "", err
	}
	var co ClassifyOptions
	for _, fn := range opts {
		if fn != nil {
			fn(&co)
		}
	}

	e.mu.RLock()
	if e.closed || e.session == nil {
		e.mu.RUnlock()
		return "", ErrNotInitialized
	}
	session := e.session
	charMgr := e.charsets
	fbSession := e.fallbackSession
	fbCharMgr := e.fallbackCharsets
	ensThr := e.ensembleThreshold
	useCustom := e.useCustom
	word := e.word
	resize := e.resize
	channel := e.channel
	validIndices, err := resolveValidIndicesForManager(charMgr, &co)
	var fbValidIndices []int
	if err == nil && fbCharMgr != nil {
		fbValidIndices, err = resolveValidIndicesForManager(fbCharMgr, &co)
	}
	e.mu.RUnlock()
	if err != nil {
		return "", err
	}

	shape, tensorData, err := e.buildInputTensor(img, &co, useCustom, word, resize, channel)
	if err != nil {
		return "", err
	}

	primary, err := runAndDecodeZeroCopy(session, shape, tensorData, charMgr, validIndices, co.BeamWidth, co.ExpectedLength, co.MinCharConfidence)
	if err != nil {
		return "", err
	}

	// Fast path: no ensemble or primary model is already highly confident and matches expected length.
	if fbSession == nil || fbCharMgr == nil {
		return primary.text, nil
	}
	lenMismatch := co.ExpectedLength > 0 && primary.runeCount != co.ExpectedLength
	if !lenMismatch && primary.runeCount > 0 && primary.minCharConf >= ensThr {
		return primary.text, nil
	}

	// Secondary model fallback on identical preprocessed tensor (no redundant preprocessing).
	secondary, fbErr := runAndDecodeZeroCopy(fbSession, shape, tensorData, fbCharMgr, fbValidIndices, co.BeamWidth, co.ExpectedLength, co.MinCharConfidence)
	if fbErr != nil {
		return primary.text, nil
	}

	chosen := selectBestCandidate(primary, secondary, co.ExpectedLength)
	return chosen.text, nil
}

func runAndDecodeZeroCopy(
	session InferenceSession,
	shape []int64,
	tensorData []float32,
	charMgr *charset.Manager,
	validIndices []int,
	beamWidth int,
	expectedLen int,
	minCharConf float64,
) (decodeMetrics, error) {
	if zc, ok := session.(zeroCopySession); ok {
		var res decodeMetrics
		err := zc.RunWithCallback(shape, tensorData, func(outShape []int64, outData []float32) error {
			var dErr error
			res, dErr = decodeLogits(outShape, outData, charMgr, validIndices, beamWidth, expectedLen, minCharConf)
			return dErr
		})
		return res, err
	}
	out, err := session.Run(shape, tensorData)
	if err != nil {
		return decodeMetrics{}, err
	}
	return decodeLogits(out.Shape, out.Data, charMgr, validIndices, beamWidth, expectedLen, minCharConf)
}

func selectBestCandidate(primary, secondary decodeMetrics, expectedLen int) decodeMetrics {
	if expectedLen > 0 {
		pMatch := primary.runeCount == expectedLen
		sMatch := secondary.runeCount == expectedLen
		if pMatch && !sMatch {
			return primary
		}
		if sMatch && !pMatch {
			return secondary
		}
	}
	if primary.runeCount == 0 && secondary.runeCount > 0 {
		return secondary
	}
	if secondary.runeCount == 0 {
		return primary
	}
	// Primary (common.onnx) is generally stronger on noisy/colored inputs; switch to secondary
	// when secondary has higher minimum per-character confidence.
	if secondary.minCharConf > primary.minCharConf {
		return secondary
	}
	if secondary.minCharConf == primary.minCharConf && secondary.meanCharConf > primary.meanCharConf {
		return secondary
	}
	return primary
}

// PredictWithProbability performs OCR recognition and returns decoded text, per-step softmax probabilities, and confidence.
func (e *OCREngine) PredictWithProbability(img image.Image, opts ...ClassifyOption) (*ProbabilityResult, error) {
	if err := validateImageBounds(img); err != nil {
		return nil, err
	}
	var co ClassifyOptions
	for _, fn := range opts {
		if fn != nil {
			fn(&co)
		}
	}

	e.mu.RLock()
	if e.closed || e.session == nil {
		e.mu.RUnlock()
		return nil, ErrNotInitialized
	}
	session := e.session
	charMgr := e.charsets
	useCustom := e.useCustom
	word := e.word
	resize := e.resize
	channel := e.channel
	validIndices, err := resolveValidIndicesForManager(charMgr, &co)
	e.mu.RUnlock()
	if err != nil {
		return nil, err
	}

	shape, tensorData, err := e.buildInputTensor(img, &co, useCustom, word, resize, channel)
	if err != nil {
		return nil, err
	}

	out, err := session.Run(shape, tensorData)
	if err != nil {
		return nil, err
	}
	return decodeProbabilityOutput(out, charMgr, validIndices, co.BeamWidth, co.ExpectedLength, co.MinCharConfidence)
}

func (e *OCREngine) buildInputTensor(img image.Image, co *ClassifyOptions, useCustom, word bool, resize []int, channel int) ([]int64, []float32, error) {
	processed := img

	// 1. Optional PNG alpha white-background compositing
	if co.PNGFix && preprocessing.HasAlpha(processed) {
		processed = preprocessing.PNGRGBABlackPreprocess(processed)
	}

	// 2. Optional HSV color filtering
	if len(co.ColorFilterColors) > 0 || len(co.ColorFilterCustomRanges) > 0 {
		cf, cfErr := preprocessing.NewColorFilter(co.ColorFilterColors, co.ColorFilterCustomRanges)
		if cfErr != nil {
			return nil, nil, fmt.Errorf("%w: color filter failed: %v", ErrInvalidConfig, cfErr)
		}
		processed = cf.FilterImage(processed)
	}

	// 3. Optional auto-trim outer uniform background / rectangular border
	if co.AutoTrimBorder {
		processed = preprocessing.AutoTrimBorder(processed)
	}

	// 4. Optional contrast enhancement
	if co.ContrastFactor > 0 && co.ContrastFactor != 1.0 {
		processed = preprocessing.EnhanceContrast(processed, co.ContrastFactor)
	}

	// 5. Optional median blur denoising
	if co.MedianBlurKernel > 0 {
		blurred, bErr := preprocessing.MedianBlur(processed, co.MedianBlurKernel)
		if bErr != nil {
			return nil, nil, fmt.Errorf("%w: median blur failed: %v", ErrInvalidConfig, bErr)
		}
		processed = blurred
	}

	// 6. Optional binarization
	if co.BinarizeMethod != "" {
		bin, bErr := preprocessing.Binarize(processed, co.BinarizeThreshold, co.BinarizeMethod)
		if bErr != nil {
			return nil, nil, fmt.Errorf("%w: binarize failed: %v", ErrInvalidConfig, bErr)
		}
		processed = bin
	}

	// 7. Optional horizontal background-matched padding
	if co.HorizontalPad > 0 {
		processed = preprocessing.PadHorizontal(processed, co.HorizontalPad)
	}

	return preprocessForOCR(processed, false, useCustom, word, resize, channel)
}

func resolveValidIndicesForManager(mgr *charset.Manager, co *ClassifyOptions) ([]int, error) {
	if co.HasCharsetPreset {
		return mgr.ComputeValidIndicesForPreset(co.CharsetPreset)
	}
	if co.CharsetRangeString != "" {
		return mgr.ComputeValidIndicesForString(co.CharsetRangeString)
	}
	if len(co.CharsetRangeList) > 0 {
		indices, _ := mgr.ComputeValidIndices(co.CharsetRangeList)
		return indices, nil
	}
	return mgr.ValidIndices(), nil
}

func preprocessForOCR(img image.Image, pngFix, useCustom, word bool, resize []int, channel int) ([]int64, []float32, error) {
	if pngFix && preprocessing.HasAlpha(img) {
		img = preprocessing.PNGRGBABlackPreprocess(img)
	}

	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()
	var targetW, targetH int

	if !useCustom {
		targetH = 64
		targetW = int(float64(origW) * (float64(targetH) / float64(origH)))
	} else {
		if len(resize) < 2 {
			return nil, nil, fmt.Errorf("%w: invalid custom resize config %v", ErrInvalidConfig, resize)
		}
		if resize[0] == -1 {
			if word {
				targetW = resize[1]
				targetH = resize[1]
			} else {
				targetH = resize[1]
				targetW = int(float64(origW) * (float64(targetH) / float64(origH)))
			}
		} else {
			targetW = resize[0]
			targetH = resize[1]
		}
	}
	if targetW < 1 {
		targetW = 1
	}
	if targetH < 1 {
		targetH = 1
	}

	// Fast single-channel grayscale Lanczos3 path (~4x less work and allocation than RGBA Lanczos).
	if !useCustom || channel == 1 {
		gray, err := preprocessing.ResizeLanczosGray(img, targetW, targetH)
		if err != nil {
			return nil, nil, fmt.Errorf("%w: %v", ErrInvalidImage, err)
		}
		data := make([]float32, targetH*targetW)
		idx := 0
		if !useCustom {
			const inv255 = float32(1.0 / 255.0)
			for y := 0; y < targetH; y++ {
				rowOff := y * gray.Stride
				for x := 0; x < targetW; x++ {
					// Built-in ddddocr models (common.onnx / common_old.onnx) expect [-1, 1] normalization.
					data[idx] = (float32(gray.Pix[rowOff+x])*inv255 - 0.5) * 2.0
					idx++
				}
			}
		} else {
			const inv255 = float32(1.0 / 255.0)
			const invStd = float32(1.0 / 0.224)
			for y := 0; y < targetH; y++ {
				rowOff := y * gray.Stride
				for x := 0; x < targetW; x++ {
					// Custom dddd_trainer 1-channel models expect mean=0.456, std=0.224.
					data[idx] = (float32(gray.Pix[rowOff+x])*inv255 - 0.456) * invStd
					idx++
				}
			}
		}
		return []int64{1, 1, int64(targetH), int64(targetW)}, data, nil
	}

	if channel == 3 {
		resized, err := preprocessing.ResizeLanczos(img, targetW, targetH)
		if err != nil {
			return nil, nil, fmt.Errorf("%w: %v", ErrInvalidImage, err)
		}
		plane := targetH * targetW
		data := make([]float32, 3*plane)
		for y := 0; y < targetH; y++ {
			rowOff := y * resized.Stride
			for x := 0; x < targetW; x++ {
				p := rowOff + x*4
				dst := y*targetW + x
				// Custom dddd_trainer 3-channel models expect ImageNet normalization.
				data[dst] = (float32(resized.Pix[p])/255.0 - 0.485) / 0.229
				data[plane+dst] = (float32(resized.Pix[p+1])/255.0 - 0.456) / 0.224
				data[2*plane+dst] = (float32(resized.Pix[p+2])/255.0 - 0.406) / 0.225
			}
		}
		return []int64{1, 3, int64(targetH), int64(targetW)}, data, nil
	}

	return nil, nil, fmt.Errorf("%w: unsupported channel count %d", ErrInvalidConfig, channel)
}

func extractSequenceDims(shape []int64, dataLen int) (seqLen, numClasses int, err error) {
	switch len(shape) {
	case 3:
		if shape[1] == 1 {
			seqLen = int(shape[0])
			numClasses = int(shape[2])
		} else {
			seqLen = int(shape[1])
			numClasses = int(shape[2])
		}
	case 2:
		seqLen = int(shape[0])
		numClasses = int(shape[1])
	case 1:
		seqLen = 1
		numClasses = int(shape[0])
	default:
		return 0, 0, fmt.Errorf("%w: unexpected OCR output shape %v", ErrInference, shape)
	}
	if seqLen <= 0 || numClasses <= 0 || seqLen*numClasses > dataLen {
		return 0, 0, fmt.Errorf("%w: invalid OCR output shape %v for data length %d", ErrInference, shape, dataLen)
	}
	return seqLen, numClasses, nil
}

func ctcDecodeIndices(indices []int) []int {
	if len(indices) == 0 {
		return nil
	}
	decoded := make([]int, 0, len(indices))
	prev := -1
	for _, idx := range indices {
		if idx != prev {
			if idx > 0 {
				decoded = append(decoded, idx)
			}
		}
		prev = idx
	}
	return decoded
}

func decodeProbabilityOutput(
	out *TensorOutput,
	charMgr *charset.Manager,
	validIndices []int,
	beamWidth int,
	expectedLen int,
	minCharConf float64,
) (*ProbabilityResult, error) {
	seqLen, numClasses, err := extractSequenceDims(out.Shape, len(out.Data))
	if err != nil {
		return nil, err
	}

	metrics, err := decodeLogits(out.Shape, out.Data, charMgr, validIndices, beamWidth, expectedLen, minCharConf)
	if err != nil {
		return nil, err
	}

	probs := make([][]float32, seqLen)
	var maxProbSum float64

	for t := 0; t < seqLen; t++ {
		step := out.Data[t*numClasses : (t+1)*numClasses]
		maxLogit := step[0]
		for i := 1; i < numClasses; i++ {
			if step[i] > maxLogit {
				maxLogit = step[i]
			}
		}

		row := make([]float32, numClasses)
		var sumExp float64
		for i := 0; i < numClasses; i++ {
			ev := math.Exp(float64(step[i] - maxLogit))
			row[i] = float32(ev)
			sumExp += ev
		}
		var stepMax float64
		inv := 1.0 / sumExp
		for i := 0; i < numClasses; i++ {
			p := float64(row[i]) * inv
			row[i] = float32(p)
			if p > stepMax {
				stepMax = p
			}
		}
		probs[t] = row
		maxProbSum += stepMax
	}

	confidence := 0.0
	if seqLen > 0 {
		confidence = maxProbSum / float64(seqLen)
	}

	return &ProbabilityResult{
		Text:          metrics.text,
		Probabilities: probs,
		Charset:       charMgr.Charset(),
		Confidence:    confidence,
	}, nil
}

// SetRangesPreset restricts OCR decoding to one of the built-in presets (0-7).
func (e *OCREngine) SetRangesPreset(preset charset.RangePreset) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.charsets.SetRangesPreset(preset); err != nil {
		return err
	}
	if e.fallbackCharsets != nil {
		return e.fallbackCharsets.SetRangesPreset(preset)
	}
	return nil
}

// SetRangesString restricts OCR decoding to characters contained in s.
func (e *OCREngine) SetRangesString(s string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.charsets.SetRangesString(s); err != nil {
		return err
	}
	if e.fallbackCharsets != nil {
		return e.fallbackCharsets.SetRangesString(s)
	}
	return nil
}

// SetRangesList restricts OCR decoding to the given character tokens.
func (e *OCREngine) SetRangesList(chars []string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.charsets.SetRangesList(chars); err != nil {
		return err
	}
	if e.fallbackCharsets != nil {
		return e.fallbackCharsets.SetRangesList(chars)
	}
	return nil
}

// ClearRanges clears any active character set restriction.
func (e *OCREngine) ClearRanges() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.charsets.ClearRanges()
	if e.fallbackCharsets != nil {
		e.fallbackCharsets.ClearRanges()
	}
}

// Charset returns a defensive copy of the active character set.
func (e *OCREngine) Charset() []string {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.charsets.Charset()
}

// ModelInfo returns metadata for the loaded OCR ONNX session.
func (e *OCREngine) ModelInfo() ModelMeta {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.session == nil {
		return ModelMeta{}
	}
	return e.session.Info()
}

// Close releases the underlying ONNX session(s).
func (e *OCREngine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	var firstErr error
	if e.session != nil {
		if err := e.session.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		e.session = nil
	}
	if e.fallbackSession != nil {
		if err := e.fallbackSession.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		e.fallbackSession = nil
	}
	return firstErr
}
