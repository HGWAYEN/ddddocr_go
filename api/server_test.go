package api

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"testing"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

func makeTestPNGBase64(t *testing.T, w, h int, c color.RGBA) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestAPIHealthStatusAndSlide(t *testing.T) {
	svc := NewService(ServerOptions{})
	defer svc.Close()

	srv := httptest.NewServer(svc.Handler())
	defer srv.Close()

	// GET /health
	resp, err := http.Get(srv.URL + "/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// GET /status
	resp, err = http.Get(srv.URL + "/status")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /status failed: resp=%v err=%v", resp, err)
	}
	var status StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		t.Fatalf("decode status: %v", err)
	}
	resp.Body.Close()
	if status.ServiceStatus != "running" || status.Version != ddddocr.Version {
		t.Fatalf("unexpected status: %+v", status)
	}

	// POST /slide-comparison
	bgB64 := makeTestPNGBase64(t, 64, 64, color.RGBA{R: 200, G: 200, B: 200, A: 255})
	notched := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			if x >= 20 && x < 40 && y >= 20 && y < 40 {
				notched.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 0, A: 255})
			} else {
				notched.SetRGBA(x, y, color.RGBA{R: 200, G: 200, B: 200, A: 255})
			}
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, notched)
	targetB64 := base64.StdEncoding.EncodeToString(buf.Bytes())

	body, _ := json.Marshal(SlideComparisonRequest{
		TargetImage:     targetB64,
		BackgroundImage: bgB64,
	})
	resp, err = http.Post(srv.URL+"/slide-comparison", "application/json", bytes.NewReader(body))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /slide-comparison failed: resp=%v err=%v", resp, err)
	}
	var apiResp APIResponse
	if err := json.NewDecoder(resp.Body).Decode(&apiResp); err != nil {
		t.Fatalf("decode slide-comparison resp: %v", err)
	}
	resp.Body.Close()
	if !apiResp.Success {
		t.Fatalf("expected success=true, got %+v", apiResp)
	}

	// GET /mcp/capabilities
	resp, err = http.Get(srv.URL + "/mcp/capabilities")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /mcp/capabilities failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// POST /mcp/call (ddddocr_status)
	mcpBody := []byte(`{"method":"ddddocr_status","params":{},"id":1}`)
	resp, err = http.Post(srv.URL+"/mcp/call", "application/json", bytes.NewReader(mcpBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /mcp/call failed: resp=%v err=%v", resp, err)
	}
	var mcpResp MCPResponse
	if err := json.NewDecoder(resp.Body).Decode(&mcpResp); err != nil {
		t.Fatalf("decode mcp resp: %v", err)
	}
	resp.Body.Close()
	if mcpResp.Error != nil || mcpResp.Result == nil {
		t.Fatalf("unexpected mcp resp: %+v", mcpResp)
	}
}
