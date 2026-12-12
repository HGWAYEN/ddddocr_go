package preprocessing

import (
	"image"
	"image/color"
	"testing"
)

func TestRGBToOpenCVHSV(t *testing.T) {
	cases := []struct {
		name      string
		r, g, b   uint8
		h, s, v   uint8
		tolerance uint8
	}{
		{"red", 255, 0, 0, 0, 255, 255, 1},
		{"green", 0, 255, 0, 60, 255, 255, 1},
		{"blue", 0, 0, 255, 120, 255, 255, 1},
		{"yellow", 255, 255, 0, 30, 255, 255, 1},
		{"white", 255, 255, 255, 0, 0, 255, 1},
		{"black", 0, 0, 0, 0, 0, 0, 0},
	}

	for _, tc := range cases {
		h, s, v := RGBToOpenCVHSV(tc.r, tc.g, tc.b)
		diff := func(a, b uint8) uint8 {
			if a > b {
				return a - b
			}
			return b - a
		}
		if diff(h, tc.h) > tc.tolerance || diff(s, tc.s) > tc.tolerance || diff(v, tc.v) > tc.tolerance {
			t.Errorf("%s: got HSV(%d,%d,%d), want (%d,%d,%d)", tc.name, h, s, v, tc.h, tc.s, tc.v)
		}
	}
}

func TestColorFilter(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 3, 1))
	img.SetRGBA(0, 0, color.RGBA{R: 255, G: 0, B: 0, A: 255})   // red
	img.SetRGBA(1, 0, color.RGBA{R: 0, G: 200, B: 0, A: 255})   // green
	img.SetRGBA(2, 0, color.RGBA{R: 0, G: 0, B: 255, A: 255})   // blue

	cf, err := NewColorFilter([]string{"green"}, nil)
	if err != nil {
		t.Fatalf("NewColorFilter failed: %v", err)
	}
	filtered := cf.FilterImage(img)

	// Red pixel should become white
	if c := filtered.RGBAAt(0, 0); c.R != 255 || c.G != 255 || c.B != 255 {
		t.Fatalf("expected red pixel filtered to white, got %+v", c)
	}
	// Green pixel should be retained
	if c := filtered.RGBAAt(1, 0); c.R != 0 || c.G != 200 || c.B != 0 {
		t.Fatalf("expected green pixel retained, got %+v", c)
	}
	// Blue pixel should become white
	if c := filtered.RGBAAt(2, 0); c.R != 255 || c.G != 255 || c.B != 255 {
		t.Fatalf("expected blue pixel filtered to white, got %+v", c)
	}
}

func TestImageProcessor(t *testing.T) {
	// Transparent pixel composited onto white
	rgba := image.NewNRGBA(image.Rect(0, 0, 2, 2))
	rgba.SetNRGBA(0, 0, color.NRGBA{R: 0, G: 0, B: 0, A: 0})
	rgba.SetNRGBA(1, 0, color.NRGBA{R: 0, G: 0, B: 0, A: 255})
	rgba.SetNRGBA(0, 1, color.NRGBA{R: 255, G: 0, B: 0, A: 255})
	rgba.SetNRGBA(1, 1, color.NRGBA{R: 255, G: 255, B: 255, A: 255})

	comp := PNGRGBABlackPreprocess(rgba)
	if c := comp.RGBAAt(0, 0); c.R != 255 || c.G != 255 || c.B != 255 {
		t.Fatalf("expected transparent pixel to become white, got %+v", c)
	}
	if c := comp.RGBAAt(1, 0); c.R != 0 || c.G != 0 || c.B != 0 {
		t.Fatalf("expected opaque black pixel to remain black, got %+v", c)
	}

	// Lanczos resize
	resized, err := ResizeLanczos(comp, 8, 8)
	if err != nil {
		t.Fatalf("ResizeLanczos failed: %v", err)
	}
	if resized.Bounds().Dx() != 8 || resized.Bounds().Dy() != 8 {
		t.Fatalf("unexpected resized bounds: %v", resized.Bounds())
	}

	// Bilinear BGR resize
	bgr, err := ResizeBilinearBGR(comp, 4, 4)
	if err != nil {
		t.Fatalf("ResizeBilinearBGR failed: %v", err)
	}
	if len(bgr) != 4*4*3 {
		t.Fatalf("expected 48 BGR bytes, got %d", len(bgr))
	}

	// Grayscale + Otsu binarize
	bin, err := Binarize(comp, 128, BinarizeOtsu)
	if err != nil {
		t.Fatalf("Binarize Otsu failed: %v", err)
	}
	if bin.Bounds().Dx() != 2 || bin.Bounds().Dy() != 2 {
		t.Fatalf("unexpected binarized bounds: %v", bin.Bounds())
	}

	// Single-channel LanczosGray resize
	grayResized, err := ResizeLanczosGray(comp, 8, 8)
	if err != nil {
		t.Fatalf("ResizeLanczosGray failed: %v", err)
	}
	if grayResized.Bounds().Dx() != 8 || grayResized.Bounds().Dy() != 8 {
		t.Fatalf("unexpected gray resized bounds: %v", grayResized.Bounds())
	}

	// Horizontal padding
	padded := PadHorizontal(comp, 4)
	if padded.Bounds().Dx() != 10 || padded.Bounds().Dy() != 2 {
		t.Fatalf("unexpected padded bounds: %v", padded.Bounds())
	}

	// AutoTrimBorder on a bordered 40x20 image
	bordered := image.NewRGBA(image.Rect(0, 0, 40, 20))
	for y := 0; y < 20; y++ {
		for x := 0; x < 40; x++ {
			if x >= 4 && x < 36 && y >= 3 && y < 17 && (x+y)%2 == 0 {
				bordered.SetRGBA(x, y, color.RGBA{R: 10, G: 10, B: 10, A: 255})
			} else {
				bordered.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
			}
		}
	}
	trimmed := AutoTrimBorder(bordered)
	if trimmed.Bounds().Dx() >= 40 || trimmed.Bounds().Dy() >= 20 {
		t.Fatalf("expected border to be trimmed, got %v", trimmed.Bounds())
	}
}
