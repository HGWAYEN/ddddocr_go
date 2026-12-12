package preprocessing

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"slices"
	"strings"
)

// HSVRange defines an inclusive OpenCV-compatible HSV color range.
// H is in [0, 180], S and V are in [0, 255].
type HSVRange struct {
	Lower [3]uint8
	Upper [3]uint8
}

// Validate checks that H is in [0, 180] and Lower <= Upper for all channels.
func (r HSVRange) Validate() error {
	if r.Lower[0] > 180 || r.Upper[0] > 180 {
		return fmt.Errorf("HSV H channel must be in [0, 180], got [%d, %d]", r.Lower[0], r.Upper[0])
	}
	for i := 0; i < 3; i++ {
		if r.Lower[i] > r.Upper[i] {
			return fmt.Errorf("HSV lower bound cannot exceed upper bound at channel %d: %d > %d", i, r.Lower[i], r.Upper[i])
		}
	}
	return nil
}

// ColorPresets maps preset color names to their OpenCV-compatible HSV ranges.
var ColorPresets = map[string][]HSVRange{
	"red": {
		{Lower: [3]uint8{0, 50, 50}, Upper: [3]uint8{10, 255, 255}},
		{Lower: [3]uint8{170, 50, 50}, Upper: [3]uint8{180, 255, 255}},
	},
	"blue":   {{Lower: [3]uint8{100, 50, 50}, Upper: [3]uint8{130, 255, 255}}},
	"green":  {{Lower: [3]uint8{40, 50, 50}, Upper: [3]uint8{80, 255, 255}}},
	"yellow": {{Lower: [3]uint8{20, 50, 50}, Upper: [3]uint8{40, 255, 255}}},
	"orange": {{Lower: [3]uint8{10, 50, 50}, Upper: [3]uint8{20, 255, 255}}},
	"purple": {{Lower: [3]uint8{130, 50, 50}, Upper: [3]uint8{170, 255, 255}}},
	"cyan":   {{Lower: [3]uint8{80, 50, 50}, Upper: [3]uint8{100, 255, 255}}},
	"black":  {{Lower: [3]uint8{0, 0, 0}, Upper: [3]uint8{180, 255, 50}}},
	"white":  {{Lower: [3]uint8{0, 0, 200}, Upper: [3]uint8{180, 30, 255}}},
	"gray":   {{Lower: [3]uint8{0, 0, 50}, Upper: [3]uint8{180, 30, 200}}},
}

// ColorFilter filters image pixels using OpenCV-compatible HSV ranges.
type ColorFilter struct {
	ranges []HSVRange
}

// NewColorFilter builds a ColorFilter from preset color names and/or custom HSV ranges.
func NewColorFilter(colors []string, customRanges []HSVRange) (*ColorFilter, error) {
	if len(colors) == 0 && len(customRanges) == 0 {
		return nil, fmt.Errorf("must specify at least one preset color or custom HSV range")
	}

	cf := &ColorFilter{}
	for _, c := range colors {
		if err := cf.AddPresetColor(c); err != nil {
			return nil, err
		}
	}
	for _, r := range customRanges {
		if err := cf.AddColorRange(r); err != nil {
			return nil, err
		}
	}
	return cf, nil
}

// AvailableColors returns a sorted list of built-in preset color names.
func AvailableColors() []string {
	keys := make([]string, 0, len(ColorPresets))
	for k := range ColorPresets {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// PresetColorRange returns the HSV ranges for a built-in preset color name.
func PresetColorRange(name string) ([]HSVRange, error) {
	key := strings.ToLower(strings.TrimSpace(name))
	ranges, ok := ColorPresets[key]
	if !ok {
		return nil, fmt.Errorf("unsupported color preset %q; available: %s", name, strings.Join(AvailableColors(), ", "))
	}
	return slices.Clone(ranges), nil
}

// AddPresetColor appends the HSV ranges of a preset color.
func (cf *ColorFilter) AddPresetColor(name string) error {
	ranges, err := PresetColorRange(name)
	if err != nil {
		return err
	}
	cf.ranges = append(cf.ranges, ranges...)
	return nil
}

// AddColorRange validates and appends a custom HSV range.
func (cf *ColorFilter) AddColorRange(r HSVRange) error {
	if err := r.Validate(); err != nil {
		return err
	}
	cf.ranges = append(cf.ranges, r)
	return nil
}

// Ranges returns a copy of the configured HSV ranges.
func (cf *ColorFilter) Ranges() []HSVRange {
	return slices.Clone(cf.ranges)
}

// RGBToOpenCVHSV converts 8-bit RGB to OpenCV 8-bit HSV (H in [0, 180], S and V in [0, 255]).
func RGBToOpenCVHSV(r, g, b uint8) (h, s, v uint8) {
	rf := float64(r)
	gf := float64(g)
	bf := float64(b)

	cmax := math.Max(rf, math.Max(gf, bf))
	cmin := math.Min(rf, math.Min(gf, bf))
	diff := cmax - cmin

	v = uint8(math.Round(cmax))
	if cmax == 0 {
		return 0, 0, 0
	}
	s = uint8(math.Round((diff / cmax) * 255.0))
	if diff == 0 {
		return 0, s, v
	}

	var hue float64
	switch cmax {
	case rf:
		hue = 60.0 * ((gf - bf) / diff)
	case gf:
		hue = 120.0 + 60.0*((bf-rf)/diff)
	default:
		hue = 240.0 + 60.0*((rf-gf)/diff)
	}
	if hue < 0 {
		hue += 360.0
	}
	// OpenCV maps [0, 360) degrees to [0, 180] via H/2.
	hVal := math.Round(hue / 2.0)
	if hVal >= 180.0 {
		hVal = 0.0
	}
	h = uint8(hVal)
	return h, s, v
}

func (cf *ColorFilter) matches(h, s, v uint8) bool {
	for _, rng := range cf.ranges {
		if h >= rng.Lower[0] && h <= rng.Upper[0] &&
			s >= rng.Lower[1] && s <= rng.Upper[1] &&
			v >= rng.Lower[2] && v <= rng.Upper[2] {
			return true
		}
	}
	return false
}

// FilterImage retains pixels matching any configured HSV range and sets all other pixels to white.
func (cf *ColorFilter) FilterImage(img image.Image) *image.RGBA {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			hv, sv, vv := RGBToOpenCVHSV(r, g, b)
			if cf.matches(hv, sv, vv) {
				out.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
			} else {
				out.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
			}
		}
	}
	return out
}

// Mask returns a binary grayscale mask (255 where pixel matches any HSV range, 0 otherwise).
func (cf *ColorFilter) Mask(img image.Image) *image.Gray {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	mask := image.NewGray(image.Rect(0, 0, w, h))

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			hv, sv, vv := RGBToOpenCVHSV(r, g, b)
			if cf.matches(hv, sv, vv) {
				mask.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	return mask
}

// pixelRGB8 extracts non-premultiplied 8-bit RGB values matching PIL's convert('RGB') behavior.
func pixelRGB8(c color.Color) (uint8, uint8, uint8) {
	switch v := c.(type) {
	case color.NRGBA:
		return v.R, v.G, v.B
	case color.RGBA:
		if v.A == 255 || v.A == 0 {
			return v.R, v.G, v.B
		}
		// Un-premultiply
		r := min(uint32(v.R)*255/uint32(v.A), 255)
		g := min(uint32(v.G)*255/uint32(v.A), 255)
		b := min(uint32(v.B)*255/uint32(v.A), 255)
		return uint8(r), uint8(g), uint8(b)
	case color.YCbCr:
		r, g, b := color.YCbCrToRGB(v.Y, v.Cb, v.Cr)
		return r, g, b
	case color.Gray:
		return v.Y, v.Y, v.Y
	default:
		n := color.NRGBAModel.Convert(c).(color.NRGBA)
		return n.R, n.G, n.B
	}
}
