package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
	"github.com/HGWAYEN/ddddocr_go/api"
	"github.com/HGWAYEN/ddddocr_go/preprocessing"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	switch os.Args[1] {
	case "ocr":
		runOCR(os.Args[2:])
	case "det":
		runDet(os.Args[2:])
	case "slide-match":
		runSlideMatch(os.Args[2:])
	case "slide-comparison":
		runSlideComparison(os.Args[2:])
	case "api":
		runAPI(os.Args[2:])
	case "-h", "--help", "help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", os.Args[1])
		printUsage()
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`ddddocr Go CLI (` + ddddocr.Version + `)

Usage:
  ddddocr ocr [flags] <image_path>
  ddddocr det [flags] <image_path>
  ddddocr slide-match [flags] <target_image> <background_image>
  ddddocr slide-comparison <target_image> <background_image>
  ddddocr api [flags]`)
}

func runOCR(args []string) {
	fs := flag.NewFlagSet("ocr", flag.ExitOnError)
	beta := fs.Bool("beta", false, "use beta OCR model (common.onnx)")
	old := fs.Bool("old", false, "use classic OCR model (common_old.onnx)")
	ensemble := fs.Bool("ensemble", false, "enable dual-model confidence ensemble (common.onnx + common_old.onnx)")
	ensembleThr := fs.Float64("ensemble-threshold", 0.95, "min per-char confidence threshold to trigger secondary model")
	pngFix := fs.Bool("png-fix", false, "composite transparent PNG pixels onto white")
	autoTrim := fs.Bool("auto-trim", false, "trim uniform outer borders before OCR")
	hPad := fs.Int("h-pad", 0, "add horizontal background padding (px) on left/right")
	beamWidth := fs.Int("beam-width", 0, "CTC prefix beam search width (e.g. 5; <=1 uses greedy)")
	expectedLen := fs.Int("expected-len", 0, "expected character length for constrained CTC beam search")
	minCharConf := fs.Float64("min-char-conf", 0, "drop emitted characters below this peak probability (0-1)")
	prob := fs.Bool("probability", false, "output JSON with confidence and probabilities")
	colors := fs.String("colors", "", "comma-separated preset colors to retain (e.g. red,green)")
	charsetRange := fs.String("range", "", "restrict output characters to string (e.g. 0123456789)")
	rangePreset := fs.Int("range-preset", -1, "built-in charset range preset 0-7 (6=alphanumeric, 3=letters, 0=digits)")
	contrast := fs.Float64("contrast", 1.0, "contrast enhancement factor (e.g. 1.5)")
	medianBlur := fs.Int("median-blur", 0, "median blur kernel size (odd >= 3, e.g. 3)")
	binarize := fs.String("binarize", "", "binarization method: simple, otsu, or adaptive")
	binThreshold := fs.Int("bin-threshold", 128, "threshold for simple binarization (0-255)")
	modelDir := fs.String("model-dir", "", "directory containing ONNX models")
	ortLib := fs.String("ort-lib", "", "path to ONNX Runtime shared library")
	gpu := fs.Bool("gpu", false, "enable GPU acceleration")
	deviceID := fs.Int("device-id", 0, "GPU device ID")
	_ = fs.Parse(args)

	if fs.NArg() < 1 {
		log.Fatal("missing <image_path>")
	}

	var opts []ddddocr.Option
	if *beta {
		opts = append(opts, ddddocr.WithBeta())
	} else if *old {
		opts = append(opts, ddddocr.WithOld())
	}
	if *ensemble {
		opts = append(opts, ddddocr.WithEnsembleThreshold(*ensembleThr))
	}
	if *modelDir != "" {
		opts = append(opts, ddddocr.WithModelDir(*modelDir))
	}
	if *ortLib != "" {
		opts = append(opts, ddddocr.WithSharedLibraryPath(*ortLib))
	}
	if *gpu {
		opts = append(opts, ddddocr.WithGPU(*deviceID))
	}

	engine, err := ddddocr.New(opts...)
	if err != nil {
		log.Fatalf("init OCR failed: %v", err)
	}
	defer engine.Close()

	var cOpts []ddddocr.ClassifyOption
	if *pngFix {
		cOpts = append(cOpts, ddddocr.WithPNGFix(true))
	}
	if *autoTrim {
		cOpts = append(cOpts, ddddocr.WithAutoTrimBorder(true))
	}
	if *hPad > 0 {
		cOpts = append(cOpts, ddddocr.WithHorizontalPad(*hPad))
	}
	if *beamWidth > 1 {
		cOpts = append(cOpts, ddddocr.WithBeamWidth(*beamWidth))
	}
	if *expectedLen > 0 {
		cOpts = append(cOpts, ddddocr.WithExpectedLength(*expectedLen))
	}
	if *minCharConf > 0 {
		cOpts = append(cOpts, ddddocr.WithMinCharConfidence(*minCharConf))
	}
	if *colors != "" {
		parts := strings.Split(*colors, ",")
		for i := range parts {
			parts[i] = strings.TrimSpace(parts[i])
		}
		cOpts = append(cOpts, ddddocr.WithColorFilter(parts...))
	}
	if *charsetRange != "" {
		cOpts = append(cOpts, ddddocr.WithCharsetRange(*charsetRange))
	} else if *rangePreset >= 0 {
		cOpts = append(cOpts, ddddocr.WithCharsetRangePreset(ddddocr.RangePreset(*rangePreset)))
	}
	if *contrast != 1.0 && *contrast > 0 {
		cOpts = append(cOpts, ddddocr.WithContrast(*contrast))
	}
	if *medianBlur > 0 {
		cOpts = append(cOpts, ddddocr.WithMedianBlur(*medianBlur))
	}
	if *binarize != "" {
		cOpts = append(cOpts, ddddocr.WithBinarize(preprocessing.BinarizeMethod(*binarize), uint8(*binThreshold)))
	}

	imgBytes, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		log.Fatalf("read image failed: %v", err)
	}

	if *prob {
		res, err := engine.ClassificationWithProbability(imgBytes, cOpts...)
		if err != nil {
			log.Fatalf("classification failed: %v", err)
		}
		fmt.Printf("Text: %s\nConfidence: %.4f\nTimesteps: %d\n", res.Text, res.Confidence, len(res.Probabilities))
		return
	}

	text, err := engine.Classification(imgBytes, cOpts...)
	if err != nil {
		log.Fatalf("classification failed: %v", err)
	}
	fmt.Println(text)
}

func runDet(args []string) {
	fs := flag.NewFlagSet("det", flag.ExitOnError)
	modelDir := fs.String("model-dir", "", "directory containing ONNX models")
	ortLib := fs.String("ort-lib", "", "path to ONNX Runtime shared library")
	gpu := fs.Bool("gpu", false, "enable GPU acceleration")
	deviceID := fs.Int("device-id", 0, "GPU device ID")
	_ = fs.Parse(args)

	if fs.NArg() < 1 {
		log.Fatal("missing <image_path>")
	}

	opts := []ddddocr.Option{ddddocr.WithDetOnly()}
	if *modelDir != "" {
		opts = append(opts, ddddocr.WithModelDir(*modelDir))
	}
	if *ortLib != "" {
		opts = append(opts, ddddocr.WithSharedLibraryPath(*ortLib))
	}
	if *gpu {
		opts = append(opts, ddddocr.WithGPU(*deviceID))
	}

	engine, err := ddddocr.New(opts...)
	if err != nil {
		log.Fatalf("init detection failed: %v", err)
	}
	defer engine.Close()

	bboxes, err := engine.DetectionFile(fs.Arg(0))
	if err != nil {
		log.Fatalf("detection failed: %v", err)
	}
	enc, _ := json.MarshalIndent(bboxes, "", "  ")
	fmt.Println(string(enc))
}

func runSlideMatch(args []string) {
	fs := flag.NewFlagSet("slide-match", flag.ExitOnError)
	simple := fs.Bool("simple", false, "use simple template matching without Canny edges")
	_ = fs.Parse(args)
	if fs.NArg() < 2 {
		log.Fatal("usage: ddddocr slide-match [--simple] <target_image> <background_image>")
	}

	tBytes, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		log.Fatalf("read target failed: %v", err)
	}
	bBytes, err := os.ReadFile(fs.Arg(1))
	if err != nil {
		log.Fatalf("read background failed: %v", err)
	}

	res, err := ddddocr.NewSlide().SlideMatch(tBytes, bBytes, *simple)
	if err != nil {
		log.Fatalf("slide match failed: %v", err)
	}
	enc, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(enc))
}

func runSlideComparison(args []string) {
	fs := flag.NewFlagSet("slide-comparison", flag.ExitOnError)
	_ = fs.Parse(args)
	if fs.NArg() < 2 {
		log.Fatal("usage: ddddocr slide-comparison <target_image> <background_image>")
	}

	tBytes, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		log.Fatalf("read target failed: %v", err)
	}
	bBytes, err := os.ReadFile(fs.Arg(1))
	if err != nil {
		log.Fatalf("read background failed: %v", err)
	}

	res, err := ddddocr.NewSlide().SlideComparison(tBytes, bBytes)
	if err != nil {
		log.Fatalf("slide comparison failed: %v", err)
	}
	enc, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(enc))
}

func runAPI(args []string) {
	fs := flag.NewFlagSet("api", flag.ExitOnError)
	host := fs.String("host", "0.0.0.0", "listen host")
	port := fs.Int("port", 8000, "listen port")
	enableOCR := fs.Bool("ocr", true, "preload OCR engine")
	enableDet := fs.Bool("det", false, "preload detection engine")
	old := fs.Bool("old", false, "use classic OCR model")
	beta := fs.Bool("beta", false, "use beta OCR model")
	gpu := fs.Bool("gpu", false, "enable GPU")
	deviceID := fs.Int("device-id", 0, "GPU device ID")
	modelDir := fs.String("model-dir", "", "directory containing ONNX models")
	ortLib := fs.String("ort-lib", "", "path to ONNX Runtime shared library")
	customONNX := fs.String("import-onnx-path", "", "custom ONNX model path")
	customCharset := fs.String("charsets-path", "", "custom charsets JSON path")
	_ = fs.Parse(args)

	svc := api.NewService(api.ServerOptions{
		ModelDir:          *modelDir,
		SharedLibraryPath: *ortLib,
	})
	defer svc.Close()

	if *enableOCR || *enableDet || *customONNX != "" {
		ocrFlag := *enableOCR
		if _, err := svc.Initialize(api.InitializeRequest{
			OCR:            &ocrFlag,
			Det:            *enableDet,
			Old:            *old,
			Beta:           *beta,
			UseGPU:         *gpu,
			DeviceID:       *deviceID,
			ImportONNXPath: *customONNX,
			CharsetsPath:   *customCharset,
		}); err != nil {
			log.Fatalf("failed to initialize service: %v", err)
		}
	}

	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("DDDDOCR Go API server listening on http://%s", addr)
	if err := http.ListenAndServe(addr, svc.Handler()); err != nil {
		log.Fatalf("server error: %v", err)
	}
}
