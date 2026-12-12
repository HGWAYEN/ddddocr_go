package ddddocr

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

// TensorMeta describes an ONNX model input or output tensor.
type TensorMeta struct {
	Name  string  `json:"name"`
	Shape []int64 `json:"shape"`
	Type  string  `json:"type"`
}

// ModelMeta holds metadata about a loaded ONNX model session.
type ModelMeta struct {
	Inputs    []TensorMeta `json:"inputs"`
	Outputs   []TensorMeta `json:"outputs"`
	Providers []string     `json:"providers"`
}

// TensorOutput contains the shape and flattened float32 data of an ONNX inference output.
type TensorOutput struct {
	Shape []int64
	Data  []float32
}

// InferenceSession abstracts ONNX inference execution for clean decoupling and testability.
type InferenceSession interface {
	Run(inputShape []int64, inputData []float32) (*TensorOutput, error)
	Info() ModelMeta
	Close() error
}

// zeroCopySession is an optional extension implemented by ortSession to decode output tensors
// directly inside the ORT value lifetime without allocating and copying the full output buffer.
type zeroCopySession interface {
	RunWithCallback(inputShape []int64, inputData []float32, fn func(shape []int64, data []float32) error) error
}

// SessionConfig holds parameters needed to create an InferenceSession.
type SessionConfig struct {
	ModelPath         string
	ModelBytes        []byte
	UseGPU            bool
	DeviceID          int
	IntraOpThreads    int
	InterOpThreads    int
	SharedLibraryPath string
}

// SessionFactory creates an InferenceSession from SessionConfig.
type SessionFactory func(cfg SessionConfig) (InferenceSession, error)

var (
	ortEnvMu          sync.Mutex
	ortCustomLibPath  string
	ortResolvedLib    string
)

// SetSharedLibraryPath configures the global path to the ONNX Runtime shared library
// (e.g. libonnxruntime.dylib, libonnxruntime.so, or onnxruntime.dll) before initializing engines.
func SetSharedLibraryPath(path string) {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()
	ortCustomLibPath = path
}

// ShutdownRuntime destroys the global ONNX Runtime environment.
// Call this only when all DdddOcr instances have been closed and no further inference will occur.
func ShutdownRuntime() error {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()
	if !ort.IsInitialized() {
		return nil
	}
	return ort.DestroyEnvironment()
}

func ensureORTInitialized(explicitPath string) error {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()

	if ort.IsInitialized() {
		return nil
	}

	libPath := explicitPath
	if libPath == "" {
		libPath = ortCustomLibPath
	}
	if libPath == "" {
		libPath = discoverSharedLibraryPath()
	}
	if libPath != "" {
		ort.SetSharedLibraryPath(libPath)
		ortResolvedLib = libPath
	}

	if err := ort.InitializeEnvironment(ort.WithLogLevelError()); err != nil {
		return fmt.Errorf("%w: failed to initialize ONNX Runtime (lib=%q): %v. "+
			"Set ONNXRUNTIME_LIB_PATH or pass WithSharedLibraryPath(...)", ErrModelLoad, libPath, err)
	}
	return nil
}

func discoverSharedLibraryPath() string {
	for _, env := range []string{"ONNXRUNTIME_LIB_PATH", "DDDDOCR_ONNXRUNTIME_LIB"} {
		if p := os.Getenv(env); p != "" {
			if fileExists(p) {
				return p
			}
		}
	}

	var names []string
	var dirs []string

	switch runtime.GOOS {
	case "darwin":
		names = []string{
			"libonnxruntime.dylib",
			"onnxruntime_arm64.dylib",
			"onnxruntime.dylib",
		}
		dirs = []string{
			".",
			"./lib",
			"/opt/homebrew/lib",
			"/usr/local/lib",
		}
	case "linux":
		names = []string{
			"libonnxruntime.so",
			"onnxruntime.so",
			"onnxruntime_arm64.so",
		}
		dirs = []string{
			".",
			"./lib",
			"/usr/local/lib",
			"/usr/lib",
			"/usr/lib/x86_64-linux-gnu",
			"/usr/lib/aarch64-linux-gnu",
		}
	case "windows":
		names = []string{"onnxruntime.dll"}
		dirs = []string{".", "./lib"}
	}

	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		dirs = append([]string{exeDir, filepath.Join(exeDir, "lib")}, dirs...)
	}

	for _, dir := range dirs {
		for _, name := range names {
			p := filepath.Join(dir, name)
			if fileExists(p) {
				return p
			}
		}
	}
	return ""
}

func resolveModelPath(filename, explicitPath, modelDir string) (string, error) {
	if explicitPath != "" {
		if !fileExists(explicitPath) {
			return "", fmt.Errorf("%w: model file does not exist: %s", ErrModelLoad, explicitPath)
		}
		return explicitPath, nil
	}

	searchDirs := make([]string, 0, 10)
	if modelDir != "" {
		searchDirs = append(searchDirs, modelDir)
	}
	if envDir := os.Getenv("DDDDOCR_MODEL_DIR"); envDir != "" {
		searchDirs = append(searchDirs, envDir)
	}
	searchDirs = append(searchDirs,
		".",
		"./models",
		"./ddddocr",
		"../ddddocr",
		"../../ddddocr",
	)
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		searchDirs = append(searchDirs, exeDir, filepath.Join(exeDir, "models"), filepath.Join(exeDir, "ddddocr"))
	}

	for _, dir := range searchDirs {
		candidate := filepath.Join(dir, filename)
		if fileExists(candidate) {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("%w: could not locate model file %q (checked ModelDir=%q, DDDDOCR_MODEL_DIR, and default paths)", ErrModelLoad, filename, modelDir)
}

func fileExists(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

type ortSession struct {
	mu         sync.RWMutex
	session    *ort.DynamicAdvancedSession
	inputName  string
	outputName string
	meta       ModelMeta
	closed     bool
}

func newORTSession(cfg SessionConfig) (InferenceSession, error) {
	if err := ensureORTInitialized(cfg.SharedLibraryPath); err != nil {
		return nil, err
	}

	var (
		inInfos  []ort.InputOutputInfo
		outInfos []ort.InputOutputInfo
		err      error
	)
	if len(cfg.ModelBytes) > 0 {
		inInfos, outInfos, err = ort.GetInputOutputInfoWithONNXData(cfg.ModelBytes)
	} else {
		if !fileExists(cfg.ModelPath) {
			return nil, fmt.Errorf("%w: model file not found: %s", ErrModelLoad, cfg.ModelPath)
		}
		inInfos, outInfos, err = ort.GetInputOutputInfo(cfg.ModelPath)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: failed to inspect ONNX model IO metadata: %v", ErrModelLoad, err)
	}
	if len(inInfos) == 0 || len(outInfos) == 0 {
		return nil, fmt.Errorf("%w: ONNX model has empty inputs (%d) or outputs (%d)", ErrModelLoad, len(inInfos), len(outInfos))
	}

	inputName := inInfos[0].Name
	outputName := outInfos[0].Name

	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("%w: failed to create ORT session options: %v", ErrModelLoad, err)
	}
	defer opts.Destroy()

	_ = opts.SetLogSeverityLevel(ort.LoggingLevelError)
	if cfg.IntraOpThreads > 0 {
		_ = opts.SetIntraOpNumThreads(cfg.IntraOpThreads)
	}
	if cfg.InterOpThreads > 0 {
		_ = opts.SetInterOpNumThreads(cfg.InterOpThreads)
	}

	providers := []string{"CPUExecutionProvider"}
	if cfg.UseGPU {
		if runtime.GOOS == "darwin" {
			if err := opts.AppendExecutionProviderCoreML(0); err == nil {
				providers = []string{"CoreMLExecutionProvider", "CPUExecutionProvider"}
			}
		} else {
			cudaOpts, cErr := ort.NewCUDAProviderOptions()
			if cErr == nil {
				defer cudaOpts.Destroy()
				_ = cudaOpts.Update(map[string]string{
					"device_id": fmt.Sprintf("%d", cfg.DeviceID),
				})
				if err := opts.AppendExecutionProviderCUDA(cudaOpts); err == nil {
					providers = []string{"CUDAExecutionProvider", "CPUExecutionProvider"}
				}
			}
		}
	}

	var dynSess *ort.DynamicAdvancedSession
	if len(cfg.ModelBytes) > 0 {
		dynSess, err = ort.NewDynamicAdvancedSessionWithONNXData(
			cfg.ModelBytes,
			[]string{inputName},
			[]string{outputName},
			opts,
		)
	} else {
		dynSess, err = ort.NewDynamicAdvancedSession(
			cfg.ModelPath,
			[]string{inputName},
			[]string{outputName},
			opts,
		)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: failed to create ONNX session: %v", ErrModelLoad, err)
	}

	meta := ModelMeta{
		Inputs:    make([]TensorMeta, len(inInfos)),
		Outputs:   make([]TensorMeta, len(outInfos)),
		Providers: providers,
	}
	for i, info := range inInfos {
		meta.Inputs[i] = TensorMeta{
			Name:  info.Name,
			Shape: append([]int64(nil), info.Dimensions...),
			Type:  info.DataType.String(),
		}
	}
	for i, info := range outInfos {
		meta.Outputs[i] = TensorMeta{
			Name:  info.Name,
			Shape: append([]int64(nil), info.Dimensions...),
			Type:  info.DataType.String(),
		}
	}

	return &ortSession{
		session:    dynSess,
		inputName:  inputName,
		outputName: outputName,
		meta:       meta,
	}, nil
}

func (s *ortSession) Run(inputShape []int64, inputData []float32) (*TensorOutput, error) {
	var out *TensorOutput
	err := s.RunWithCallback(inputShape, inputData, func(shape []int64, data []float32) error {
		cp := make([]float32, len(data))
		copy(cp, data)
		out = &TensorOutput{
			Shape: append([]int64(nil), shape...),
			Data:  cp,
		}
		return nil
	})
	return out, err
}

func (s *ortSession) RunWithCallback(inputShape []int64, inputData []float32, fn func(shape []int64, data []float32) error) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.closed || s.session == nil {
		return ErrNotInitialized
	}

	inTensor, err := ort.NewTensor(ort.NewShape(inputShape...), inputData)
	if err != nil {
		return fmt.Errorf("%w: failed to create input tensor: %v", ErrInference, err)
	}
	defer inTensor.Destroy()

	// Passing nil tells ONNX Runtime to allocate output tensors dynamically for the output shape.
	outputs := []ort.Value{nil}
	if err := s.session.Run([]ort.Value{inTensor}, outputs); err != nil {
		return fmt.Errorf("%w: ONNX session run failed: %v", ErrInference, err)
	}
	if len(outputs) == 0 || outputs[0] == nil {
		return fmt.Errorf("%w: ONNX session returned empty output", ErrInference)
	}
	defer outputs[0].Destroy()

	switch t := outputs[0].(type) {
	case *ort.Tensor[float32]:
		return fn(t.GetShape(), t.GetData())
	case *ort.Tensor[float64]:
		src := t.GetData()
		cp := make([]float32, len(src))
		for i, v := range src {
			cp[i] = float32(v)
		}
		return fn(t.GetShape(), cp)
	default:
		return fmt.Errorf("%w: unsupported output tensor type %T", ErrInference, outputs[0])
	}
}

func (s *ortSession) Info() ModelMeta {
	return s.meta
}

func (s *ortSession) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if s.session != nil {
		err := s.session.Destroy()
		s.session = nil
		return err
	}
	return nil
}
