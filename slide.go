package ddddocr

import (
	"fmt"
	"image"
	"math"

	"github.com/HGWAYEN/ddddocr_go/preprocessing"
)

// SlideResult holds the matched coordinates and optional correlation confidence for slide operations.
type SlideResult struct {
	Target     [2]int   `json:"target"`
	TargetX    int      `json:"target_x"`
	TargetY    int      `json:"target_y"`
	Confidence *float64 `json:"confidence,omitempty"`
}

// SlideEngine provides pure-Go slider matching and gap comparison without requiring ONNX Runtime or OpenCV.
type SlideEngine struct{}

// NewSlideEngine creates a new pure-Go SlideEngine.
func NewSlideEngine() *SlideEngine {
	return &SlideEngine{}
}

// SlideMatch locates target within background using normalized cross-correlation (TM_CCOEFF_NORMED).
// When simpleTarget is false, Canny edge detection (thresholds 50, 150) is applied to both images first.
func (s *SlideEngine) SlideMatch(target, background image.Image, simpleTarget bool) (*SlideResult, error) {
	if err := validateImageBounds(target); err != nil {
		return nil, fmt.Errorf("target image invalid: %w", err)
	}
	if err := validateImageBounds(background); err != nil {
		return nil, fmt.Errorf("background image invalid: %w", err)
	}

	tGray := preprocessing.ToGrayscale(target)
	bGray := preprocessing.ToGrayscale(background)

	tw, th := tGray.Bounds().Dx(), tGray.Bounds().Dy()
	bw, bh := bGray.Bounds().Dx(), bGray.Bounds().Dy()
	if tw > bw || th > bh {
		return nil, fmt.Errorf("%w: target (%dx%d) is larger than background (%dx%d)", ErrInvalidImage, tw, th, bw, bh)
	}

	var tData, bData []uint8
	if simpleTarget {
		tData = extractGrayBytes(tGray)
		bData = extractGrayBytes(bGray)
	} else {
		tData = cannyEdges(extractGrayBytes(tGray), tw, th, 50, 150)
		bData = cannyEdges(extractGrayBytes(bGray), bw, bh, 50, 150)
	}

	bestX, bestY, maxVal := matchTemplateCCoeffNormed(bData, bw, bh, tData, tw, th)
	centerX := bestX + tw/2
	centerY := bestY + th/2
	conf := maxVal

	return &SlideResult{
		Target:     [2]int{centerX, centerY},
		TargetX:    centerX,
		TargetY:    centerY,
		Confidence: &conf,
	}, nil
}

// SlideComparison finds the gap region by comparing a notched target image against the full background image.
func (s *SlideEngine) SlideComparison(target, background image.Image) (*SlideResult, error) {
	if err := validateImageBounds(target); err != nil {
		return nil, fmt.Errorf("target image invalid: %w", err)
	}
	if err := validateImageBounds(background); err != nil {
		return nil, fmt.Errorf("background image invalid: %w", err)
	}

	tRGBA := preprocessing.ToNRGBA(target)
	bRGBA := preprocessing.ToNRGBA(background)
	w, h := tRGBA.Bounds().Dx(), tRGBA.Bounds().Dy()
	if bRGBA.Bounds().Dx() != w || bRGBA.Bounds().Dy() != h {
		return nil, fmt.Errorf("%w: target (%dx%d) and background (%dx%d) dimensions must match",
			ErrInvalidImage, w, h, bRGBA.Bounds().Dx(), bRGBA.Bounds().Dy())
	}

	// Absdiff -> grayscale -> binary threshold (> 30)
	binary := make([]uint8, w*h)
	for y := 0; y < h; y++ {
		tRow := y * tRGBA.Stride
		bRow := y * bRGBA.Stride
		for x := 0; x < w; x++ {
			tp := tRow + x*4
			bp := bRow + x*4
			dr := absDiffU8(tRGBA.Pix[tp], bRGBA.Pix[bp])
			dg := absDiffU8(tRGBA.Pix[tp+1], bRGBA.Pix[bp+1])
			db := absDiffU8(tRGBA.Pix[tp+2], bRGBA.Pix[bp+2])
			gray := (uint32(dr)*299 + uint32(dg)*587 + uint32(db)*114 + 500) / 1000
			if gray > 30 {
				binary[y*w+x] = 255
			}
		}
	}

	// Morphological CLOSE (dilate -> erode), then OPEN (erode -> dilate) with 3x3 ones kernel.
	closed := morphErode3x3(morphDilate3x3(binary, w, h), w, h)
	opened := morphDilate3x3(morphErode3x3(closed, w, h), w, h)

	// Find largest 8-connected foreground component and return its bounding box center.
	minX, minY, maxX, maxY, found := largestComponentBBox(opened, w, h)
	if !found {
		return &SlideResult{
			Target:  [2]int{0, 0},
			TargetX: 0,
			TargetY: 0,
		}, nil
	}

	boxW := maxX - minX + 1
	boxH := maxY - minY + 1
	centerX := minX + boxW/2
	centerY := minY + boxH/2

	return &SlideResult{
		Target:  [2]int{centerX, centerY},
		TargetX: centerX,
		TargetY: centerY,
	}, nil
}

func extractGrayBytes(g *image.Gray) []uint8 {
	w, h := g.Bounds().Dx(), g.Bounds().Dy()
	out := make([]uint8, w*h)
	for y := 0; y < h; y++ {
		copy(out[y*w:(y+1)*w], g.Pix[y*g.Stride:y*g.Stride+w])
	}
	return out
}

func absDiffU8(a, b uint8) uint8 {
	if a >= b {
		return a - b
	}
	return b - a
}

// matchTemplateCCoeffNormed computes OpenCV-equivalent TM_CCOEFF_NORMED template matching
// using 2D integral images for O(1) window mean and variance.
func matchTemplateCCoeffNormed(bg []uint8, bw, bh int, tpl []uint8, tw, th int) (bestX, bestY int, bestScore float64) {
	n := float64(tw * th)
	var tplSum float64
	for _, v := range tpl {
		tplSum += float64(v)
	}
	tplMean := tplSum / n

	tplZero := make([]float64, len(tpl))
	var tplSqSum float64
	for i, v := range tpl {
		d := float64(v) - tplMean
		tplZero[i] = d
		tplSqSum += d * d
	}
	if tplSqSum == 0 {
		return 0, 0, 0
	}

	// Build integral images of bg and bg^2 (dimensions (bh+1) x (bw+1))
	iw := bw + 1
	sumI := make([]float64, (bh+1)*iw)
	sumI2 := make([]float64, (bh+1)*iw)
	for y := 0; y < bh; y++ {
		var rowS, rowS2 float64
		for x := 0; x < bw; x++ {
			v := float64(bg[y*bw+x])
			rowS += v
			rowS2 += v * v
			idx := (y+1)*iw + (x + 1)
			prev := y*iw + (x + 1)
			sumI[idx] = sumI[prev] + rowS
			sumI2[idx] = sumI2[prev] + rowS2
		}
	}

	resW := bw - tw + 1
	resH := bh - th + 1
	bestScore = -2.0

	for y := 0; y < resH; y++ {
		y2 := y + th
		for x := 0; x < resW; x++ {
			x2 := x + tw
			winSum := sumI[y2*iw+x2] - sumI[y*iw+x2] - sumI[y2*iw+x] + sumI[y*iw+x]
			winSqSum := sumI2[y2*iw+x2] - sumI2[y*iw+x2] - sumI2[y2*iw+x] + sumI2[y*iw+x]
			winVar := winSqSum - (winSum*winSum)/n
			if winVar <= 1e-12 {
				continue
			}

			// Because sum(tplZero) == 0, sum((I - meanI) * tplZero) == sum(I * tplZero).
			var cross float64
			for ty := 0; ty < th; ty++ {
				bgRow := (y+ty)*bw + x
				tRow := ty * tw
				for tx := 0; tx < tw; tx++ {
					cross += float64(bg[bgRow+tx]) * tplZero[tRow+tx]
				}
			}

			score := cross / math.Sqrt(winVar*tplSqSum)
			if score > bestScore {
				bestScore = score
				bestX = x
				bestY = y
			}
		}
	}

	if bestScore < -1.0 {
		bestScore = 0
	}
	return bestX, bestY, bestScore
}

// cannyEdges implements OpenCV-compatible Canny edge detection (5x5 Gaussian blur, 3x3 Sobel L1 gradient,
// non-maximum suppression, and hysteresis thresholding).
func cannyEdges(src []uint8, w, h int, lowThr, highThr float64) []uint8 {
	if w < 3 || h < 3 {
		return make([]uint8, w*h)
	}

	// 1. Separable 5x5 Gaussian blur [1, 4, 6, 4, 1] / 16
	tmp := make([]float64, w*h)
	blurred := make([]float64, w*h)
	k := [5]float64{1, 4, 6, 4, 1}

	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			var acc float64
			for i := -2; i <= 2; i++ {
				sx := min(max(x+i, 0), w-1)
				acc += float64(src[row+sx]) * k[i+2]
			}
			tmp[row+x] = acc / 16.0
		}
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var acc float64
			for i := -2; i <= 2; i++ {
				sy := min(max(y+i, 0), h-1)
				acc += tmp[sy*w+x] * k[i+2]
			}
			blurred[y*w+x] = acc / 16.0
		}
	}

	// 2. 3x3 Sobel gradients & L1 magnitude (matching OpenCV Canny default L2gradient=false)
	gx := make([]float64, w*h)
	gy := make([]float64, w*h)
	mag := make([]float64, w*h)
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			tl := blurred[(y-1)*w+(x-1)]
			tc := blurred[(y-1)*w+x]
			tr := blurred[(y-1)*w+(x+1)]
			ml := blurred[y*w+(x-1)]
			mr := blurred[y*w+(x+1)]
			bl := blurred[(y+1)*w+(x-1)]
			bc := blurred[(y+1)*w+x]
			br := blurred[(y+1)*w+(x+1)]

			dx := -tl + tr - 2*ml + 2*mr - bl + br
			dy := -tl - 2*tc - tr + bl + 2*bc + br
			idx := y*w + x
			gx[idx] = dx
			gy[idx] = dy
			mag[idx] = math.Abs(dx) + math.Abs(dy)
		}
	}

	// 3. Non-maximum suppression & double threshold classification
	const (
		edgeNone   uint8 = 0
		edgeWeak   uint8 = 1
		edgeStrong uint8 = 2
	)
	state := make([]uint8, w*h)
	queue := make([]int, 0, w*h/8)

	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			idx := y*w + x
			m := mag[idx]
			if m < lowThr {
				continue
			}

			angle := math.Atan2(gy[idx], gx[idx]) * 180.0 / math.Pi
			if angle < 0 {
				angle += 180.0
			}

			var m1, m2 float64
			switch {
			case angle < 22.5 || angle >= 157.5:
				m1 = mag[y*w+(x-1)]
				m2 = mag[y*w+(x+1)]
			case angle < 67.5:
				m1 = mag[(y-1)*w+(x+1)]
				m2 = mag[(y+1)*w+(x-1)]
			case angle < 112.5:
				m1 = mag[(y-1)*w+x]
				m2 = mag[(y+1)*w+x]
			default:
				m1 = mag[(y-1)*w+(x-1)]
				m2 = mag[(y+1)*w+(x+1)]
			}

			if m >= m1 && m >= m2 {
				if m >= highThr {
					state[idx] = edgeStrong
					queue = append(queue, idx)
				} else {
					state[idx] = edgeWeak
				}
			}
		}
	}

	// 4. Hysteresis tracking via BFS from strong edges
	out := make([]uint8, w*h)
	for head := 0; head < len(queue); head++ {
		idx := queue[head]
		out[idx] = 255
		y := idx / w
		x := idx % w
		for dy := -1; dy <= 1; dy++ {
			ny := y + dy
			if ny < 0 || ny >= h {
				continue
			}
			for dx := -1; dx <= 1; dx++ {
				if dx == 0 && dy == 0 {
					continue
				}
				nx := x + dx
				if nx < 0 || nx >= w {
					continue
				}
				nIdx := ny*w + nx
				if state[nIdx] == edgeWeak {
					state[nIdx] = edgeStrong
					queue = append(queue, nIdx)
				}
			}
		}
	}
	return out
}

func morphDilate3x3(src []uint8, w, h int) []uint8 {
	dst := make([]uint8, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var maxV uint8
			for dy := -1; dy <= 1; dy++ {
				ny := min(max(y+dy, 0), h-1)
				for dx := -1; dx <= 1; dx++ {
					nx := min(max(x+dx, 0), w-1)
					if v := src[ny*w+nx]; v > maxV {
						maxV = v
					}
				}
			}
			dst[y*w+x] = maxV
		}
	}
	return dst
}

func morphErode3x3(src []uint8, w, h int) []uint8 {
	dst := make([]uint8, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			minV := uint8(255)
			for dy := -1; dy <= 1; dy++ {
				ny := min(max(y+dy, 0), h-1)
				for dx := -1; dx <= 1; dx++ {
					nx := min(max(x+dx, 0), w-1)
					if v := src[ny*w+nx]; v < minV {
						minV = v
					}
				}
			}
			dst[y*w+x] = minV
		}
	}
	return dst
}

func largestComponentBBox(binary []uint8, w, h int) (bestMinX, bestMinY, bestMaxX, bestMaxY int, found bool) {
	visited := make([]bool, w*h)
	queue := make([]int, 0, 256)
	bestArea := 0

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			start := y*w + x
			if binary[start] == 0 || visited[start] {
				continue
			}

			visited[start] = true
			queue = queue[:0]
			queue = append(queue, start)
			minX, maxX := x, x
			minY, maxY := y, y
			area := 0

			for head := 0; head < len(queue); head++ {
				idx := queue[head]
				area++
				cy := idx / w
				cx := idx % w
				if cx < minX {
					minX = cx
				}
				if cx > maxX {
					maxX = cx
				}
				if cy < minY {
					minY = cy
				}
				if cy > maxY {
					maxY = cy
				}

				for dy := -1; dy <= 1; dy++ {
					ny := cy + dy
					if ny < 0 || ny >= h {
						continue
					}
					for dx := -1; dx <= 1; dx++ {
						if dx == 0 && dy == 0 {
							continue
						}
						nx := cx + dx
						if nx < 0 || nx >= w {
							continue
						}
						nIdx := ny*w + nx
						if binary[nIdx] != 0 && !visited[nIdx] {
							visited[nIdx] = true
							queue = append(queue, nIdx)
						}
					}
				}
			}

			if area > bestArea {
				bestArea = area
				bestMinX, bestMinY, bestMaxX, bestMaxY = minX, minY, maxX, maxY
				found = true
			}
		}
	}
	return bestMinX, bestMinY, bestMaxX, bestMaxY, found
}
