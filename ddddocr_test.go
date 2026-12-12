package ddddocr

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/HGWAYEN/ddddocr_go/charset"
)

type mockSession struct {
	runFn func(inputShape []int64, inputData []float32) (*TensorOutput, error)
	meta  ModelMeta
}

func (m *mockSession) Run(inputShape []int64, inputData []float32) (*TensorOutput, error) {
	return m.runFn(inputShape, inputData)
}
func (m *mockSession) Info() ModelMeta { return m.meta }
func (m *mockSession) Close() error    { return nil }

func encodePNG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode failed: %v", err)
	}
	return buf.Bytes()
}

func TestCTCDecodeIndices(t *testing.T) {
	// Duplicate removal + blank (0) separation
	got := ctcDecodeIndices([]int{0, 5, 5, 0, 5, 7, 7, 0, 9})
	want := []int{5, 5, 7, 9}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("at %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

func TestOCREngineMockAndConstrainedRange(t *testing.T) {
	mgr := charset.NewDefaultManager(false, false)
	idx3 := mgr.CharToIndex("3")
	idxA := mgr.CharToIndex("a")
	idx7 := mgr.CharToIndex("7")
	numClasses := mgr.Size()

	// Build a 4-timestep logit matrix: [3, 3, a (with 7 close second), 0(blank)]
	factory := func(cfg SessionConfig) (InferenceSession, error) {
		return &mockSession{
			runFn: func(inputShape []int64, inputData []float32) (*TensorOutput, error) {
				if len(inputShape) != 4 || inputShape[0] != 1 || inputShape[1] != 1 || inputShape[2] != 64 {
					t.Errorf("unexpected OCR input shape: %v", inputShape)
				}
				seqLen := 4
				data := make([]float32, seqLen*numClasses)
				for i := range data {
					data[i] = -10.0
				}
				data[0*numClasses+idx3] = 5.0
				data[1*numClasses+idx3] = 5.0
				data[2*numClasses+idxA] = 5.0
				data[2*numClasses+idx7] = 4.5
				data[3*numClasses+0] = 5.0
				return &TensorOutput{
					Shape: []int64{int64(seqLen), 1, int64(numClasses)},
					Data:  data,
				}, nil
			},
		}, nil
	}

	ocr, err := New(WithSessionFactory(factory), WithOCRModelBytes([]byte("dummy")))
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	defer ocr.Close()

	img := image.NewRGBA(image.Rect(0, 0, 128, 64))
	imgBytes := encodePNG(t, img)

	// Unrestricted decoding should yield "3a"
	got, err := ocr.Classification(imgBytes)
	if err != nil {
		t.Fatalf("Classification failed: %v", err)
	}
	if got != "3a" {
		t.Fatalf("got %q, want %q", got, "3a")
	}

	// Per-call digit restriction should pick "7" over "a" -> "37"
	gotDigits, err := ocr.Classification(imgBytes, WithCharsetRangePreset(RangeDigits))
	if err != nil {
		t.Fatalf("Classification with digit preset failed: %v", err)
	}
	if gotDigits != "37" {
		t.Fatalf("got %q, want %q", gotDigits, "37")
	}

	// Verify per-call option did not mutate shared engine range
	gotAgain, err := ocr.Classification(imgBytes)
	if err != nil {
		t.Fatalf("second Classification failed: %v", err)
	}
	if gotAgain != "3a" {
		t.Fatalf("shared range was unexpectedly mutated: got %q", gotAgain)
	}

	// Probability output
	prob, err := ocr.ClassificationWithProbability(imgBytes)
	if err != nil {
		t.Fatalf("ClassificationWithProbability failed: %v", err)
	}
	if prob.Text != "3a" || len(prob.Probabilities) != 4 || prob.Confidence <= 0.5 {
		t.Fatalf("unexpected probability result: text=%q steps=%d conf=%.4f", prob.Text, len(prob.Probabilities), prob.Confidence)
	}

	// Calling Detection on OCR-only instance returns ErrModeMismatch
	if _, err := ocr.Detection(imgBytes); !errors.Is(err, ErrModeMismatch) {
		t.Fatalf("expected ErrModeMismatch, got %v", err)
	}
}

func TestCTCBeamSearchExpectedLenAndMinConf(t *testing.T) {
	mgr := charset.NewDefaultManager(false, false)
	idxA := mgr.CharToIndex("a")
	idxB := mgr.CharToIndex("b")
	idxX := mgr.CharToIndex("x")
	numClasses := mgr.Size()

	// 4 timesteps:
	// t=0: weak phantom 'x' (logit 0.2) vs blank (logit 0.0)
	// t=1: strong 'a' (logit 8.0)
	// t=2: blank (logit 8.0)
	// t=3: strong 'b' (logit 8.0)
	seqLen := 4
	data := make([]float32, seqLen*numClasses)
	for i := range data {
		data[i] = -20.0
	}
	data[0*numClasses+0] = 0.0
	data[0*numClasses+idxX] = 0.2
	data[1*numClasses+idxA] = 8.0
	data[2*numClasses+0] = 8.0
	data[3*numClasses+idxB] = 8.0
	shape := []int64{int64(seqLen), 1, int64(numClasses)}

	// Greedy unrestricted emits "xab"
	mGreedy, err := decodeLogits(shape, data, mgr, nil, 0, 0, 0)
	if err != nil {
		t.Fatalf("greedy decode failed: %v", err)
	}
	if mGreedy.text != "xab" {
		t.Fatalf("greedy got %q, want %q", mGreedy.text, "xab")
	}

	// MinCharConfidence(0.65) drops weak phantom 'x' (~0.55) -> "ab"
	mMinConf, err := decodeLogits(shape, data, mgr, nil, 0, 0, 0.65)
	if err != nil {
		t.Fatalf("minConf decode failed: %v", err)
	}
	if mMinConf.text != "ab" {
		t.Fatalf("minConf got %q, want %q", mMinConf.text, "ab")
	}

	// ExpectedLength(2) via CTC Prefix Beam Search selects "ab"
	mLen, err := decodeLogits(shape, data, mgr, nil, 5, 2, 0)
	if err != nil {
		t.Fatalf("beam expectedLen decode failed: %v", err)
	}
	if mLen.text != "ab" {
		t.Fatalf("beam expectedLen got %q, want %q", mLen.text, "ab")
	}
}

func TestEnsembleSelectBestCandidate(t *testing.T) {
	low := decodeMetrics{text: "dugzb", runeCount: 5, minCharConf: 0.52, meanCharConf: 0.88}
	high := decodeMetrics{text: "ugzb", runeCount: 4, minCharConf: 0.98, meanCharConf: 0.99}

	if got := selectBestCandidate(low, high, 0); got.text != "ugzb" {
		t.Fatalf("expected higher minCharConf winner 'ugzb', got %q", got.text)
	}
	if got := selectBestCandidate(high, low, 4); got.text != "ugzb" {
		t.Fatalf("expected length-matched 'ugzb', got %q", got.text)
	}
}

func TestDetectionPostprocAndNMS(t *testing.T) {
	// Construct synthetic YOLOX output with 2 overlapping boxes and 1 separate box
	numAnchors := (416/8)*(416/8) + (416/16)*(416/16) + (416/32)*(416/32)
	attrs := 6
	data := make([]float32, numAnchors*attrs)

	// Anchor at stride=8, gy=10, gx=10 -> cx=80, cy=80, w=exp(2)*8~59, h=exp(2)*8~59
	a1 := 10*52 + 10
	data[a1*attrs+0] = 0
	data[a1*attrs+1] = 0
	data[a1*attrs+2] = 2.0
	data[a1*attrs+3] = 2.0
	data[a1*attrs+4] = 0.9
	data[a1*attrs+5] = 0.9

	// Nearby overlapping anchor (lower score, should be suppressed by NMS)
	a2 := 10*52 + 11
	data[a2*attrs+0] = 0
	data[a2*attrs+1] = 0
	data[a2*attrs+2] = 2.0
	data[a2*attrs+3] = 2.0
	data[a2*attrs+4] = 0.7
	data[a2*attrs+5] = 0.8

	// Distant anchor at gy=40, gx=40
	a3 := 40*52 + 40
	data[a3*attrs+0] = 0
	data[a3*attrs+1] = 0
	data[a3*attrs+2] = 1.5
	data[a3*attrs+3] = 1.5
	data[a3*attrs+4] = 0.85
	data[a3*attrs+5] = 0.9

	out := &TensorOutput{
		Shape: []int64{1, int64(numAnchors), int64(attrs)},
		Data:  data,
	}
	bboxes, err := postprocDetection(out, 416, 416, 1.0, 416, 416, detNMSThr, detScoreThr)
	if err != nil {
		t.Fatalf("postprocDetection failed: %v", err)
	}
	if len(bboxes) != 2 {
		t.Fatalf("expected 2 boxes after NMS, got %d: %v", len(bboxes), bboxes)
	}
}

func TestSlideMatchAndComparison(t *testing.T) {
	// Build a patterned 200x120 background image
	bg := image.NewRGBA(image.Rect(0, 0, 200, 120))
	for y := 0; y < 120; y++ {
		for x := 0; x < 200; x++ {
			r := uint8((x*7 + y*13) % 256)
			g := uint8((x*3 + y*11 + 50) % 256)
			b := uint8((x*5 + y*17 + 100) % 256)
			bg.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
		}
	}
	// Draw a distinctive bright rectangle with dark border at (110, 40) size 32x32
	patchX, patchY, patchW, patchH := 110, 40, 32, 32
	for y := patchY; y < patchY+patchH; y++ {
		for x := patchX; x < patchX+patchW; x++ {
			isBorder := x == patchX || x == patchX+patchW-1 || y == patchY || y == patchY+patchH-1 ||
				x == patchX+1 || x == patchX+patchW-2 || y == patchY+1 || y == patchY+patchH-2
			if isBorder {
				bg.SetRGBA(x, y, color.RGBA{R: 10, G: 10, B: 10, A: 255})
			} else {
				bg.SetRGBA(x, y, color.RGBA{R: 240, G: 240, B: 240, A: 255})
			}
		}
	}

	// Extract exact patch as target
	target := image.NewRGBA(image.Rect(0, 0, patchW, patchH))
	for y := 0; y < patchH; y++ {
		for x := 0; x < patchW; x++ {
			target.SetRGBA(x, y, bg.RGBAAt(patchX+x, patchY+y))
		}
	}

	slide := NewSlide()
	wantCX := patchX + patchW/2
	wantCY := patchY + patchH/2

	// 1. Simple template match
	resSimple, err := slide.SlideMatchImage(target, bg, true)
	if err != nil {
		t.Fatalf("SlideMatch(simple=true) failed: %v", err)
	}
	if math.Abs(float64(resSimple.TargetX-wantCX)) > 2 || math.Abs(float64(resSimple.TargetY-wantCY)) > 2 {
		t.Fatalf("simple match got (%d,%d), want ~(%d,%d)", resSimple.TargetX, resSimple.TargetY, wantCX, wantCY)
	}

	// 2. Edge-based (Canny) template match
	resEdge, err := slide.SlideMatchImage(target, bg, false)
	if err != nil {
		t.Fatalf("SlideMatch(simple=false) failed: %v", err)
	}
	if math.Abs(float64(resEdge.TargetX-wantCX)) > 3 || math.Abs(float64(resEdge.TargetY-wantCY)) > 3 {
		t.Fatalf("edge match got (%d,%d), want ~(%d,%d)", resEdge.TargetX, resEdge.TargetY, wantCX, wantCY)
	}

	// 3. SlideComparison (create a copy of bg with a dark gap at (70, 50) size 30x30)
	notched := image.NewRGBA(bg.Bounds())
	copy(notched.Pix, bg.Pix)
	gapX, gapY, gapW, gapH := 70, 50, 30, 30
	for y := gapY; y < gapY+gapH; y++ {
		for x := gapX; x < gapX+gapW; x++ {
			notched.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 0, A: 255})
		}
	}
	resComp, err := slide.SlideComparisonImage(notched, bg)
	if err != nil {
		t.Fatalf("SlideComparison failed: %v", err)
	}
	wantGapCX := gapX + gapW/2
	wantGapCY := gapY + gapH/2
	if math.Abs(float64(resComp.TargetX-wantGapCX)) > 3 || math.Abs(float64(resComp.TargetY-wantGapCY)) > 3 {
		t.Fatalf("comparison got (%d,%d), want ~(%d,%d)", resComp.TargetX, resComp.TargetY, wantGapCX, wantGapCY)
	}
}

func TestIntegrationRealModels(t *testing.T) {
	libPath := os.Getenv("ONNXRUNTIME_LIB_PATH")
	if libPath == "" {
		libPath = discoverSharedLibraryPath()
	}
	if libPath == "" {
		t.Skip("skipping real ONNX model test: ONNXRUNTIME_LIB_PATH not set and libonnxruntime not found")
	}

	modelDir := filepath.Join("..", "ddddocr")
	sample1 := filepath.Join("..", "samples", "yzm1.png")
	sample2 := filepath.Join("..", "samples", "yzm2.jpeg")
	if !fileExists(filepath.Join(modelDir, "common_old.onnx")) || !fileExists(sample1) {
		t.Skip("skipping real ONNX model test: model or sample files not present")
	}

	// 1. Classic OCR model (common_old.onnx) on yzm1.png ("3n3D")
	ocrOld, err := New(WithModelDir(modelDir), WithSharedLibraryPath(libPath), WithOld())
	if err != nil {
		t.Fatalf("init old OCR failed: %v", err)
	}
	defer ocrOld.Close()

	textOld, err := ocrOld.ClassificationFile(sample1)
	if err != nil {
		t.Fatalf("old OCR classification failed: %v", err)
	}
	t.Logf("common_old.onnx on yzm1.png -> %q", textOld)
	if !strings.EqualFold(textOld, "3n3d") {
		t.Errorf("expected ~'3n3D' from common_old.onnx, got %q", textOld)
	}

	// Color filter (green) on yzm1.png
	textGreen, err := ocrOld.ClassificationFile(sample1, WithColorFilter("green"))
	if err != nil {
		t.Fatalf("OCR with green color filter failed: %v", err)
	}
	t.Logf("common_old.onnx + green filter on yzm1.png -> %q", textGreen)
	if !strings.EqualFold(textGreen, "3n3d") {
		t.Errorf("expected ~'3n3D' with green color filter, got %q", textGreen)
	}

	// Probability output
	imgBytes1, _ := os.ReadFile(sample1)
	probRes, err := ocrOld.ClassificationWithProbability(imgBytes1)
	if err != nil {
		t.Fatalf("OCR probability failed: %v", err)
	}
	t.Logf("probability result: text=%q confidence=%.4f steps=%d", probRes.Text, probRes.Confidence, len(probRes.Probabilities))
	if probRes.Text != textOld || probRes.Confidence <= 0.5 {
		t.Errorf("unexpected probability output: text=%q conf=%.4f", probRes.Text, probRes.Confidence)
	}

	// Concurrent inference safety test
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, gErr := ocrOld.Classification(imgBytes1)
			if gErr != nil || got != textOld {
				t.Errorf("concurrent OCR mismatch: got=%q err=%v", got, gErr)
			}
		}()
	}
	wg.Wait()

	// 2. Beta OCR model (common.onnx) on yzm1.png
	if fileExists(filepath.Join(modelDir, "common.onnx")) {
		ocrBeta, err := New(WithModelDir(modelDir), WithSharedLibraryPath(libPath), WithBeta())
		if err != nil {
			t.Fatalf("init beta OCR failed: %v", err)
		}
		defer ocrBeta.Close()

		textBeta, err := ocrBeta.ClassificationFile(sample1)
		if err != nil {
			t.Fatalf("beta OCR failed: %v", err)
		}
		t.Logf("common.onnx (beta) on yzm1.png -> %q", textBeta)
		if !strings.EqualFold(textBeta, "3n3d") {
			t.Errorf("expected ~'3n3D' from common.onnx, got %q", textBeta)
		}

		// Default (no WithOld/WithBeta) should prefer common.onnx automatically
		ocrDefault, err := New(WithModelDir(modelDir), WithSharedLibraryPath(libPath))
		if err != nil {
			t.Fatalf("init default OCR failed: %v", err)
		}
		defer ocrDefault.Close()
		textDef, err := ocrDefault.ClassificationFile(sample1)
		if err != nil {
			t.Fatalf("default OCR failed: %v", err)
		}
		t.Logf("default (auto-beta) on yzm1.png -> %q", textDef)
		if !strings.EqualFold(textDef, "3n3d") {
			t.Errorf("expected ~'3n3D' from default OCR, got %q", textDef)
		}
	}

	// 3. Detection model (common_det.onnx) on yzm2.jpeg
	if fileExists(filepath.Join(modelDir, "common_det.onnx")) && fileExists(sample2) {
		det, err := New(WithDetOnly(), WithModelDir(modelDir), WithSharedLibraryPath(libPath))
		if err != nil {
			t.Fatalf("init detection failed: %v", err)
		}
		defer det.Close()

		bboxes, err := det.DetectionFile(sample2)
		if err != nil {
			t.Fatalf("detection failed: %v", err)
		}
		t.Logf("common_det.onnx on yzm2.jpeg -> %d boxes: %v", len(bboxes), bboxes)
		if len(bboxes) < 3 {
			t.Errorf("expected at least 3 detected boxes on yzm2.jpeg, got %d: %v", len(bboxes), bboxes)
		}
	}
}
