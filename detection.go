package ddddocr

import (
	"fmt"
	"image"
	"math"
	"sort"
	"sync"

	"github.com/HGWAYEN/ddddocr_go/preprocessing"
)

const (
	detInputSize = 416
	detNMSThr    = 0.45
	detScoreThr  = 0.1
)

// BBox represents a detected bounding box as [xMin, yMin, xMax, yMax].
type BBox [4]int

func (b BBox) XMin() int   { return b[0] }
func (b BBox) YMin() int   { return b[1] }
func (b BBox) XMax() int   { return b[2] }
func (b BBox) YMax() int   { return b[3] }
func (b BBox) Width() int  { return b[2] - b[0] }
func (b BBox) Height() int { return b[3] - b[1] }

// DetectionEngine executes YOLOX object detection using common_det.onnx.
type DetectionEngine struct {
	mu      sync.RWMutex
	session InferenceSession
	closed  bool
}

func newDetectionEngine(cfg Config, factory SessionFactory) (*DetectionEngine, error) {
	sessCfg := SessionConfig{
		UseGPU:            cfg.UseGPU,
		DeviceID:          cfg.DeviceID,
		IntraOpThreads:    cfg.IntraOpThreads,
		InterOpThreads:    cfg.InterOpThreads,
		SharedLibraryPath: cfg.SharedLibraryPath,
	}

	if len(cfg.DetModelBytes) > 0 {
		sessCfg.ModelBytes = cfg.DetModelBytes
	} else {
		modelPath, err := resolveModelPath("common_det.onnx", cfg.DetModelPath, cfg.ModelDir)
		if err != nil {
			return nil, err
		}
		sessCfg.ModelPath = modelPath
	}

	session, err := factory(sessCfg)
	if err != nil {
		return nil, err
	}

	return &DetectionEngine{session: session}, nil
}

// Predict detects objects in img and returns bounding boxes in [xMin, yMin, xMax, yMax] format.
func (e *DetectionEngine) Predict(img image.Image) ([]BBox, error) {
	if err := validateImageBounds(img); err != nil {
		return nil, err
	}

	e.mu.RLock()
	if e.closed || e.session == nil {
		e.mu.RUnlock()
		return nil, ErrNotInitialized
	}
	session := e.session
	e.mu.RUnlock()

	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()

	inputData, ratio, err := preprocDetection(img, detInputSize, detInputSize)
	if err != nil {
		return nil, err
	}

	out, err := session.Run([]int64{1, 3, detInputSize, detInputSize}, inputData)
	if err != nil {
		return nil, err
	}

	return postprocDetection(out, detInputSize, detInputSize, ratio, origW, origH, detNMSThr, detScoreThr)
}

// ModelInfo returns metadata for the loaded detection ONNX session.
func (e *DetectionEngine) ModelInfo() ModelMeta {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.session == nil {
		return ModelMeta{}
	}
	return e.session.Info()
}

// Close releases the underlying ONNX session.
func (e *DetectionEngine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	if e.session != nil {
		err := e.session.Close()
		e.session = nil
		return err
	}
	return nil
}

// preprocDetection reproduces YOLOX preprocessing:
// letterbox resize with OpenCV INTER_LINEAR into 416x416 padded with 114, CHW BGR float32 in [0, 255].
func preprocDetection(img image.Image, inputH, inputW int) ([]float32, float64, error) {
	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()

	r := math.Min(float64(inputH)/float64(origH), float64(inputW)/float64(origW))
	newW := max(int(float64(origW)*r), 1)
	newH := max(int(float64(origH)*r), 1)

	resizedBGR, err := preprocessing.ResizeBilinearBGR(img, newW, newH)
	if err != nil {
		return nil, 0, fmt.Errorf("%w: %v", ErrInvalidImage, err)
	}

	plane := inputH * inputW
	out := make([]float32, 3*plane)
	for i := range out {
		out[i] = 114.0
	}

	// Copy HWC BGR into CHW BGR
	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			srcOff := (y*newW + x) * 3
			dst := y*inputW + x
			out[dst] = float32(resizedBGR[srcOff])
			out[plane+dst] = float32(resizedBGR[srcOff+1])
			out[2*plane+dst] = float32(resizedBGR[srcOff+2])
		}
	}
	return out, r, nil
}

type detCandidate struct {
	x1, y1, x2, y2 float64
	score          float64
	cls            int
}

func postprocDetection(out *TensorOutput, inputH, inputW int, ratio float64, origW, origH int, nmsThr, scoreThr float64) ([]BBox, error) {
	var numAnchors, attrs int
	switch len(out.Shape) {
	case 3:
		numAnchors = int(out.Shape[1])
		attrs = int(out.Shape[2])
	case 2:
		numAnchors = int(out.Shape[0])
		attrs = int(out.Shape[1])
	default:
		return nil, fmt.Errorf("%w: unexpected detection output shape %v", ErrInference, out.Shape)
	}
	if attrs < 6 || numAnchors*attrs > len(out.Data) {
		return nil, fmt.Errorf("%w: invalid detection output shape %v (len=%d)", ErrInference, out.Shape, len(out.Data))
	}

	strides := []int{8, 16, 32}
	candidates := make([]detCandidate, 0, 64)
	anchorIdx := 0

	for _, stride := range strides {
		hsize := inputH / stride
		wsize := inputW / stride
		sf := float64(stride)

		for gy := 0; gy < hsize; gy++ {
			for gx := 0; gx < wsize; gx++ {
				if anchorIdx >= numAnchors {
					break
				}
				base := anchorIdx * attrs
				anchorIdx++

				objConf := float64(out.Data[base+4])
				bestCls := 0
				bestScore := objConf * float64(out.Data[base+5])
				for c := 1; c < attrs-5; c++ {
					sc := objConf * float64(out.Data[base+5+c])
					if sc > bestScore {
						bestScore = sc
						bestCls = c
					}
				}
				if bestScore <= scoreThr {
					continue
				}

				cx := (float64(out.Data[base+0]) + float64(gx)) * sf
				cy := (float64(out.Data[base+1]) + float64(gy)) * sf
				w := math.Exp(float64(out.Data[base+2])) * sf
				h := math.Exp(float64(out.Data[base+3])) * sf

				candidates = append(candidates, detCandidate{
					x1:    (cx - w/2.0) / ratio,
					y1:    (cy - h/2.0) / ratio,
					x2:    (cx + w/2.0) / ratio,
					y2:    (cy + h/2.0) / ratio,
					score: bestScore,
					cls:   bestCls,
				})
			}
		}
	}

	if len(candidates) == 0 {
		return []BBox{}, nil
	}

	kept := nmsClassAgnostic(candidates, nmsThr)
	result := make([]BBox, 0, len(kept))
	for _, c := range kept {
		xMin := int(c.x1)
		if xMin < 0 {
			xMin = 0
		}
		yMin := int(c.y1)
		if yMin < 0 {
			yMin = 0
		}
		xMax := int(c.x2)
		if xMax > origW {
			xMax = origW
		}
		yMax := int(c.y2)
		if yMax > origH {
			yMax = origH
		}
		result = append(result, BBox{xMin, yMin, xMax, yMax})
	}
	return result, nil
}

func nmsClassAgnostic(cands []detCandidate, nmsThr float64) []detCandidate {
	sort.SliceStable(cands, func(i, j int) bool {
		return cands[i].score > cands[j].score
	})

	areas := make([]float64, len(cands))
	for i, c := range cands {
		areas[i] = (c.x2 - c.x1 + 1.0) * (c.y2 - c.y1 + 1.0)
	}

	suppressed := make([]bool, len(cands))
	kept := make([]detCandidate, 0, len(cands))

	for i := 0; i < len(cands); i++ {
		if suppressed[i] {
			continue
		}
		ci := cands[i]
		kept = append(kept, ci)

		for j := i + 1; j < len(cands); j++ {
			if suppressed[j] {
				continue
			}
			cj := cands[j]
			xx1 := math.Max(ci.x1, cj.x1)
			yy1 := math.Max(ci.y1, cj.y1)
			xx2 := math.Min(ci.x2, cj.x2)
			yy2 := math.Min(ci.y2, cj.y2)

			w := math.Max(0.0, xx2-xx1+1.0)
			h := math.Max(0.0, yy2-yy1+1.0)
			inter := w * h
			denom := areas[i] + areas[j] - inter
			if denom > 0 && inter/denom > nmsThr {
				suppressed[j] = true
			}
		}
	}
	return kept
}
