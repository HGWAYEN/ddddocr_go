package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"sync"
	"time"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

// ServerOptions configures default paths/options used when the API initializes models.
type ServerOptions struct {
	ModelDir          string
	SharedLibraryPath string
	SessionFactory    ddddocr.SessionFactory
}

// Service manages DdddOcr engine instances and exposes an HTTP + MCP handler.
type Service struct {
	mu              sync.RWMutex
	opts            ServerOptions
	ocrInstance     *ddddocr.DdddOcr
	detInstance     *ddddocr.DdddOcr
	slideInstance   *ddddocr.DdddOcr
	enabledFeatures map[string]bool
	startTime       time.Time
}

// NewService creates a new API Service with slide matching immediately available.
func NewService(opts ServerOptions) *Service {
	return &Service{
		opts:          opts,
		slideInstance: ddddocr.NewSlide(),
		enabledFeatures: map[string]bool{
			"slide": true,
		},
		startTime: time.Now(),
	}
}

func (s *Service) baseOptions(useGPU bool, deviceID int) []ddddocr.Option {
	var opts []ddddocr.Option
	if s.opts.ModelDir != "" {
		opts = append(opts, ddddocr.WithModelDir(s.opts.ModelDir))
	}
	if s.opts.SharedLibraryPath != "" {
		opts = append(opts, ddddocr.WithSharedLibraryPath(s.opts.SharedLibraryPath))
	}
	if s.opts.SessionFactory != nil {
		opts = append(opts, ddddocr.WithSessionFactory(s.opts.SessionFactory))
	}
	if useGPU {
		opts = append(opts, ddddocr.WithGPU(deviceID))
	}
	return opts
}

// Initialize initializes or re-initializes the configured engines.
func (s *Service) Initialize(req InitializeRequest) (map[string]any, error) {
	enableOCR := true
	if req.OCR != nil {
		enableOCR = *req.OCR
	}

	var newOCR, newDet *ddddocr.DdddOcr
	var err error

	if enableOCR || req.ImportONNXPath != "" {
		opts := s.baseOptions(req.UseGPU, req.DeviceID)
		opts = append(opts, ddddocr.WithOCR(true), ddddocr.WithDet(false))
		if req.Old {
			opts = append(opts, ddddocr.WithOld())
		}
		if req.Beta {
			opts = append(opts, ddddocr.WithBeta())
		}
		if req.Ensemble {
			if req.EnsembleThreshold > 0 {
				opts = append(opts, ddddocr.WithEnsembleThreshold(req.EnsembleThreshold))
			} else {
				opts = append(opts, ddddocr.WithEnsemble())
			}
		}
		if req.ImportONNXPath != "" {
			opts = append(opts, ddddocr.WithCustomModel(req.ImportONNXPath, req.CharsetsPath))
		}
		newOCR, err = ddddocr.New(opts...)
		if err != nil {
			return nil, err
		}
	}

	if req.Det {
		opts := s.baseOptions(req.UseGPU, req.DeviceID)
		opts = append(opts, ddddocr.WithDetOnly())
		newDet, err = ddddocr.New(opts...)
		if err != nil {
			if newOCR != nil {
				_ = newOCR.Close()
			}
			return nil, err
		}
	}

	s.mu.Lock()
	oldOCR := s.ocrInstance
	oldDet := s.detInstance
	s.ocrInstance = newOCR
	s.detInstance = newDet
	s.enabledFeatures = map[string]bool{"slide": true}
	if newOCR != nil {
		s.enabledFeatures["ocr"] = true
	}
	if newDet != nil {
		s.enabledFeatures["detection"] = true
	}
	loaded := s.enabledFeaturesListLocked()
	s.mu.Unlock()

	if oldOCR != nil {
		_ = oldOCR.Close()
	}
	if oldDet != nil {
		_ = oldDet.Close()
	}

	return map[string]any{
		"loaded_models": loaded,
		"message":       "service initialized successfully",
	}, nil
}

// SwitchModel switches one of the active models ("ocr", "ocr_old", "ocr_beta", "det").
func (s *Service) SwitchModel(req SwitchModelRequest) (map[string]any, error) {
	opts := s.baseOptions(req.UseGPU, req.DeviceID)
	switch req.ModelType {
	case "ocr":
		opts = append(opts, ddddocr.WithOCR(true), ddddocr.WithDet(false))
	case "ocr_old":
		opts = append(opts, ddddocr.WithOCR(true), ddddocr.WithDet(false), ddddocr.WithOld())
	case "ocr_beta":
		opts = append(opts, ddddocr.WithOCR(true), ddddocr.WithDet(false), ddddocr.WithBeta())
	case "det":
		opts = append(opts, ddddocr.WithDetOnly())
	default:
		return nil, fmt.Errorf("unsupported model_type %q (expected ocr, ocr_old, ocr_beta, det)", req.ModelType)
	}

	inst, err := ddddocr.New(opts...)
	if err != nil {
		return nil, err
	}

	var old *ddddocr.DdddOcr
	s.mu.Lock()
	if req.ModelType == "det" {
		old = s.detInstance
		s.detInstance = inst
		s.enabledFeatures["detection"] = true
	} else {
		old = s.ocrInstance
		s.ocrInstance = inst
		s.enabledFeatures["ocr"] = true
	}
	s.mu.Unlock()

	if old != nil {
		_ = old.Close()
	}

	return map[string]any{
		"model_type": req.ModelType,
		"message":    fmt.Sprintf("model %s switched successfully", req.ModelType),
	}, nil
}

// ToggleFeature enables or disables a feature flag.
func (s *Service) ToggleFeature(req ToggleFeatureRequest) map[string]any {
	s.mu.Lock()
	if req.Enabled {
		s.enabledFeatures[req.Feature] = true
	} else {
		delete(s.enabledFeatures, req.Feature)
	}
	s.mu.Unlock()

	status := "disabled"
	if req.Enabled {
		status = "enabled"
	}
	return map[string]any{
		"feature": req.Feature,
		"enabled": req.Enabled,
		"message": fmt.Sprintf("feature %s %s", req.Feature, status),
	}
}

// Status returns the current runtime status snapshot.
func (s *Service) Status() StatusResponse {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var loaded []string
	if s.ocrInstance != nil {
		loaded = append(loaded, "ocr")
	}
	if s.detInstance != nil {
		loaded = append(loaded, "detection")
	}
	if s.slideInstance != nil {
		loaded = append(loaded, "slide")
	}

	return StatusResponse{
		ServiceStatus:   "running",
		LoadedModels:    loaded,
		EnabledFeatures: s.enabledFeaturesListLocked(),
		Version:         ddddocr.Version,
		Uptime:          time.Since(s.startTime).Seconds(),
	}
}

func (s *Service) enabledFeaturesListLocked() []string {
	out := make([]string, 0, len(s.enabledFeatures))
	for k, v := range s.enabledFeatures {
		if v {
			out = append(out, k)
		}
	}
	slices.Sort(out)
	return out
}

// Close releases all loaded engines.
func (s *Service) Close() error {
	s.mu.Lock()
	ocrInst := s.ocrInstance
	detInst := s.detInstance
	s.ocrInstance = nil
	s.detInstance = nil
	s.mu.Unlock()

	var firstErr error
	if ocrInst != nil {
		if err := ocrInst.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if detInst != nil {
		if err := detInst.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Handler returns an http.Handler serving all REST API and MCP routes with CORS enabled.
func (s *Service) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /", s.handleRoot)
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /status", s.handleStatus)
	mux.HandleFunc("POST /initialize", s.handleInitialize)
	mux.HandleFunc("POST /switch-model", s.handleSwitchModel)
	mux.HandleFunc("POST /toggle-feature", s.handleToggleFeature)
	mux.HandleFunc("POST /ocr", s.handleOCR)
	mux.HandleFunc("POST /detect", s.handleDetect)
	mux.HandleFunc("POST /slide-match", s.handleSlideMatch)
	mux.HandleFunc("POST /slide-comparison", s.handleSlideComparison)
	mux.HandleFunc("GET /mcp", s.handleMCPInfo)
	mux.HandleFunc("GET /mcp/", s.handleMCPInfo)
	mux.HandleFunc("GET /mcp/capabilities", s.handleMCPCapabilities)
	mux.HandleFunc("POST /mcp/call", s.handleMCPCall)

	return corsMiddleware(mux)
}

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "*")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func (s *Service) handleRoot(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = w.Write([]byte(`<!DOCTYPE html><html><head><title>DDDDOCR Go API</title></head><body><h1>DDDDOCR Go API Service</h1><p>Endpoints: <a href="/status">/status</a> | <a href="/health">/health</a> | <a href="/mcp/capabilities">/mcp/capabilities</a></p></body></html>`))
}

func (s *Service) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":    "healthy",
		"timestamp": float64(time.Now().UnixNano()) / 1e9,
	})
}

func (s *Service) handleStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.Status())
}

func (s *Service) handleInitialize(w http.ResponseWriter, r *http.Request) {
	var req InitializeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	data, err := s.Initialize(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: "service initialized successfully", Data: data})
}

func (s *Service) handleSwitchModel(w http.ResponseWriter, r *http.Request) {
	var req SwitchModelRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	data, err := s.SwitchModel(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: data["message"].(string), Data: data})
}

func (s *Service) handleToggleFeature(w http.ResponseWriter, r *http.Request) {
	var req ToggleFeatureRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	data := s.ToggleFeature(req)
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: data["message"].(string), Data: data})
}

func (s *Service) runOCR(req OCRRequest) (*OCRResponse, error) {
	s.mu.RLock()
	inst := s.ocrInstance
	enabled := s.enabledFeatures["ocr"]
	s.mu.RUnlock()

	if inst == nil {
		return nil, fmt.Errorf("OCR engine not initialized; call /initialize first")
	}
	if !enabled {
		return nil, fmt.Errorf("OCR feature is disabled")
	}

	imgBytes, err := ddddocr.DecodeBase64Bytes(req.Image)
	if err != nil {
		return nil, err
	}

	var opts []ddddocr.ClassifyOption
	if req.PNGFix {
		opts = append(opts, ddddocr.WithPNGFix(true))
	}
	if req.AutoTrimBorder {
		opts = append(opts, ddddocr.WithAutoTrimBorder(true))
	}
	if req.HorizontalPad > 0 {
		opts = append(opts, ddddocr.WithHorizontalPad(req.HorizontalPad))
	}
	if req.BeamWidth > 1 {
		opts = append(opts, ddddocr.WithBeamWidth(req.BeamWidth))
	}
	if req.ExpectedLength > 0 {
		opts = append(opts, ddddocr.WithExpectedLength(req.ExpectedLength))
	}
	if req.MinCharConfidence > 0 {
		opts = append(opts, ddddocr.WithMinCharConfidence(req.MinCharConfidence))
	}
	if len(req.ColorFilterColors) > 0 {
		opts = append(opts, ddddocr.WithColorFilter(req.ColorFilterColors...))
	}
	if len(req.ColorFilterCustomRanges) > 0 {
		ranges := make([]ddddocr.HSVRange, len(req.ColorFilterCustomRanges))
		for i, r := range req.ColorFilterCustomRanges {
			ranges[i] = ddddocr.HSVRange{Lower: r[0], Upper: r[1]}
		}
		opts = append(opts, ddddocr.WithCustomColorRanges(ranges...))
	}
	if len(req.CharsetRange) > 0 && string(req.CharsetRange) != "null" {
		var preset int
		var strRange string
		if err := json.Unmarshal(req.CharsetRange, &preset); err == nil {
			opts = append(opts, ddddocr.WithCharsetRangePreset(ddddocr.RangePreset(preset)))
		} else if err := json.Unmarshal(req.CharsetRange, &strRange); err == nil && strRange != "" {
			opts = append(opts, ddddocr.WithCharsetRange(strRange))
		}
	}

	if req.Probability {
		prob, err := inst.ClassificationWithProbability(imgBytes, opts...)
		if err != nil {
			return nil, err
		}
		return &OCRResponse{Probability: prob}, nil
	}

	text, err := inst.Classification(imgBytes, opts...)
	if err != nil {
		return nil, err
	}
	return &OCRResponse{Text: &text}, nil
}

func (s *Service) handleOCR(w http.ResponseWriter, r *http.Request) {
	var req OCRRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	res, err := s.runOCR(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: "OCR succeeded", Data: res})
}

func (s *Service) runDetect(req DetectionRequest) ([]ddddocr.BBox, error) {
	s.mu.RLock()
	inst := s.detInstance
	enabled := s.enabledFeatures["detection"]
	s.mu.RUnlock()

	if inst == nil {
		return nil, fmt.Errorf("detection engine not initialized; call /initialize first")
	}
	if !enabled {
		return nil, fmt.Errorf("detection feature is disabled")
	}

	imgBytes, err := ddddocr.DecodeBase64Bytes(req.Image)
	if err != nil {
		return nil, err
	}
	return inst.Detection(imgBytes)
}

func (s *Service) handleDetect(w http.ResponseWriter, r *http.Request) {
	var req DetectionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	bboxes, err := s.runDetect(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: "detection succeeded", Data: DetectionResponse{BBoxes: bboxes}})
}

func (s *Service) runSlideMatch(req SlideMatchRequest) (*ddddocr.SlideResult, error) {
	tBytes, err := ddddocr.DecodeBase64Bytes(req.TargetImage)
	if err != nil {
		return nil, err
	}
	bBytes, err := ddddocr.DecodeBase64Bytes(req.BackgroundImage)
	if err != nil {
		return nil, err
	}
	return s.slideInstance.SlideMatch(tBytes, bBytes, req.SimpleTarget)
}

func (s *Service) handleSlideMatch(w http.ResponseWriter, r *http.Request) {
	var req SlideMatchRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	res, err := s.runSlideMatch(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: "slide match succeeded", Data: res})
}

func (s *Service) runSlideComparison(req SlideComparisonRequest) (*ddddocr.SlideResult, error) {
	tBytes, err := ddddocr.DecodeBase64Bytes(req.TargetImage)
	if err != nil {
		return nil, err
	}
	bBytes, err := ddddocr.DecodeBase64Bytes(req.BackgroundImage)
	if err != nil {
		return nil, err
	}
	return s.slideInstance.SlideComparison(tBytes, bBytes)
}

func (s *Service) handleSlideComparison(w http.ResponseWriter, r *http.Request) {
	var req SlideComparisonRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, APIResponse{Success: false, Message: "invalid JSON: " + err.Error()})
		return
	}
	res, err := s.runSlideComparison(req)
	if err != nil {
		writeJSON(w, http.StatusOK, APIResponse{Success: false, Message: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, APIResponse{Success: true, Message: "slide comparison succeeded", Data: res})
}

func (s *Service) handleMCPInfo(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"protocol":    "MCP",
		"version":     ddddocr.Version,
		"description": "DDDDOCR Go MCP endpoint",
		"endpoints": map[string]string{
			"capabilities": "/mcp/capabilities",
			"call":         "/mcp/call",
		},
	})
}

func (s *Service) handleMCPCapabilities(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"tools": []map[string]any{
			{"name": "ddddocr_initialize", "description": "Initialize DDDDOCR service models"},
			{"name": "ddddocr_ocr", "description": "Run OCR text recognition on base64 image"},
			{"name": "ddddocr_detection", "description": "Run object detection on base64 image"},
			{"name": "ddddocr_slide_match", "description": "Run slide template matching"},
			{"name": "ddddocr_slide_comparison", "description": "Run slide gap comparison"},
			{"name": "ddddocr_status", "description": "Get service runtime status"},
		},
		"resources": []any{},
		"prompts":   []any{},
	})
}

func (s *Service) handleMCPCall(w http.ResponseWriter, r *http.Request) {
	var req MCPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, MCPResponse{
			Error: &MCPError{Code: -1, Message: "invalid JSON: " + err.Error()},
		})
		return
	}

	var (
		result any
		err    error
	)

	switch req.Method {
	case "ddddocr_initialize":
		var p InitializeRequest
		if len(req.Params) > 0 {
			err = json.Unmarshal(req.Params, &p)
		}
		if err == nil {
			result, err = s.Initialize(p)
		}
	case "ddddocr_ocr":
		var p OCRRequest
		if err = json.Unmarshal(req.Params, &p); err == nil {
			var res *OCRResponse
			res, err = s.runOCR(p)
			if err == nil {
				if p.Probability {
					result = res.Probability
				} else if res.Text != nil {
					result = *res.Text
				}
			}
		}
	case "ddddocr_detection":
		var p DetectionRequest
		if err = json.Unmarshal(req.Params, &p); err == nil {
			result, err = s.runDetect(p)
		}
	case "ddddocr_slide_match":
		var p SlideMatchRequest
		if err = json.Unmarshal(req.Params, &p); err == nil {
			result, err = s.runSlideMatch(p)
		}
	case "ddddocr_slide_comparison":
		var p SlideComparisonRequest
		if err = json.Unmarshal(req.Params, &p); err == nil {
			result, err = s.runSlideComparison(p)
		}
	case "ddddocr_status":
		result = s.Status()
	default:
		err = fmt.Errorf("unsupported MCP method %q", req.Method)
	}

	if err != nil {
		writeJSON(w, http.StatusOK, MCPResponse{
			Error: &MCPError{Code: -1, Message: err.Error()},
			ID:    req.ID,
		})
		return
	}
	writeJSON(w, http.StatusOK, MCPResponse{Result: result, ID: req.ID})
}
