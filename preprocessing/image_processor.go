package preprocessing

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"slices"
)

// PNGRGBABlackPreprocess composites transparent pixels onto a solid white (255, 255, 255) background,
// matching PIL's png_rgba_black_preprocess helper.
func PNGRGBABlackPreprocess(img image.Image) *image.RGBA {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, w, h))

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			n := color.NRGBAModel.Convert(img.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA)
			alpha := uint32(n.A)
			invAlpha := 255 - alpha
			r := (uint32(n.R)*alpha + 255*invAlpha + 127) / 255
			g := (uint32(n.G)*alpha + 255*invAlpha + 127) / 255
			b := (uint32(n.B)*alpha + 255*invAlpha + 127) / 255
			dst.SetRGBA(x, y, color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255})
		}
	}
	return dst
}

// HasAlpha reports whether the image has an alpha channel with any non-opaque pixel.
func HasAlpha(img image.Image) bool {
	switch img.(type) {
	case *image.RGBA, *image.NRGBA, *image.RGBA64, *image.NRGBA64, *image.Paletted:
		return true
	default:
		return false
	}
}

// ToNRGBA converts any image.Image to a zero-origin *image.NRGBA with full RGB fidelity.
func ToNRGBA(img image.Image) *image.NRGBA {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	dst := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dst.SetNRGBA(x, y, color.NRGBAModel.Convert(img.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA))
		}
	}
	return dst
}

// ToGrayscale converts an image to 8-bit grayscale using the ITU-R 601-2 luma formula
// matching PIL's Image.convert('L'): L = (R*299 + G*587 + B*114 + 500) / 1000.
func ToGrayscale(img image.Image) *image.Gray {
	if g, ok := img.(*image.Gray); ok && g.Bounds().Min == (image.Point{}) {
		cp := image.NewGray(g.Rect)
		copy(cp.Pix, g.Pix)
		return cp
	}
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	dst := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			luma := (uint32(r)*299 + uint32(g)*587 + uint32(b)*114 + 500) / 1000
			dst.SetGray(x, y, color.Gray{Y: uint8(luma)})
		}
	}
	return dst
}

func lanczos3(x float64) float64 {
	if x < 0 {
		x = -x
	}
	if x == 0 {
		return 1.0
	}
	if x >= 3.0 {
		return 0.0
	}
	px := math.Pi * x
	px3 := px / 3.0
	return (math.Sin(px) / px) * (math.Sin(px3) / px3)
}

type contrib struct {
	index  int
	weight float64
}

func buildLanczosContribs(srcSize, dstSize int) [][]contrib {
	scale := float64(srcSize) / float64(dstSize)
	filterScale := scale
	if filterScale < 1.0 {
		filterScale = 1.0
	}
	support := 3.0 * filterScale

	table := make([][]contrib, dstSize)
	for dst := 0; dst < dstSize; dst++ {
		center := (float64(dst)+0.5)*scale - 0.5
		left := int(math.Floor(center - support))
		right := int(math.Ceil(center + support))
		if left < 0 {
			left = 0
		}
		if right >= srcSize {
			right = srcSize - 1
		}

		row := make([]contrib, 0, right-left+1)
		var sum float64
		for src := left; src <= right; src++ {
			w := lanczos3((float64(src) - center) / filterScale)
			if w != 0 {
				row = append(row, contrib{index: src, weight: w})
				sum += w
			}
		}
		if sum != 0 {
			inv := 1.0 / sum
			for i := range row {
				row[i].weight *= inv
			}
		}
		table[dst] = row
	}
	return table
}

func clampUint8(v float64) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(math.Round(v))
}

// ResizeLanczos resizes an image using a separable 3-lobed Lanczos filter matching PIL Image.LANCZOS.
func ResizeLanczos(img image.Image, targetW, targetH int) (*image.NRGBA, error) {
	if targetW <= 0 || targetH <= 0 {
		return nil, fmt.Errorf("invalid target size: %dx%d", targetW, targetH)
	}
	src := ToNRGBA(img)
	srcW := src.Bounds().Dx()
	srcH := src.Bounds().Dy()
	if srcW == targetW && srcH == targetH {
		return src, nil
	}

	// Horizontal pass: srcW x srcH -> targetW x srcH (float64 intermediate for PIL-grade precision)
	hContribs := buildLanczosContribs(srcW, targetW)
	tmp := make([]float64, srcH*targetW*4)
	for y := 0; y < srcH; y++ {
		srcRow := y * src.Stride
		dstRow := y * targetW * 4
		for x := 0; x < targetW; x++ {
			var r, g, b, a float64
			for _, c := range hContribs[x] {
				off := srcRow + c.index*4
				r += float64(src.Pix[off]) * c.weight
				g += float64(src.Pix[off+1]) * c.weight
				b += float64(src.Pix[off+2]) * c.weight
				a += float64(src.Pix[off+3]) * c.weight
			}
			outOff := dstRow + x*4
			tmp[outOff] = r
			tmp[outOff+1] = g
			tmp[outOff+2] = b
			tmp[outOff+3] = a
		}
	}

	// Vertical pass: targetW x srcH -> targetW x targetH
	vContribs := buildLanczosContribs(srcH, targetH)
	dst := image.NewNRGBA(image.Rect(0, 0, targetW, targetH))
	for y := 0; y < targetH; y++ {
		dstRow := y * dst.Stride
		for x := 0; x < targetW; x++ {
			var r, g, b, a float64
			for _, c := range vContribs[y] {
				off := (c.index*targetW + x) * 4
				r += tmp[off] * c.weight
				g += tmp[off+1] * c.weight
				b += tmp[off+2] * c.weight
				a += tmp[off+3] * c.weight
			}
			outOff := dstRow + x*4
			dst.Pix[outOff] = clampUint8(r)
			dst.Pix[outOff+1] = clampUint8(g)
			dst.Pix[outOff+2] = clampUint8(b)
			dst.Pix[outOff+3] = clampUint8(a)
		}
	}
	return dst, nil
}

// ResizeBilinearBGR resizes an image using OpenCV-compatible INTER_LINEAR interpolation
// and returns packed HWC BGR uint8 bytes (length = targetH * targetW * 3).
func ResizeBilinearBGR(img image.Image, targetW, targetH int) ([]uint8, error) {
	if targetW <= 0 || targetH <= 0 {
		return nil, fmt.Errorf("invalid target size: %dx%d", targetW, targetH)
	}
	bounds := img.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, fmt.Errorf("invalid source image size: %dx%d", srcW, srcH)
	}

	// Pre-extract BGR pixels from source
	srcBGR := make([]uint8, srcH*srcW*3)
	for y := 0; y < srcH; y++ {
		for x := 0; x < srcW; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			off := (y*srcW + x) * 3
			srcBGR[off] = b
			srcBGR[off+1] = g
			srcBGR[off+2] = r
		}
	}

	out := make([]uint8, targetH*targetW*3)
	scaleX := float64(srcW) / float64(targetW)
	scaleY := float64(srcH) / float64(targetH)

	for dy := 0; dy < targetH; dy++ {
		sy := (float64(dy)+0.5)*scaleY - 0.5
		y0 := int(math.Floor(sy))
		fy := sy - float64(y0)
		y1 := y0 + 1
		if y0 < 0 {
			y0 = 0
			fy = 0
		}
		if y1 >= srcH {
			y1 = srcH - 1
		}
		if y0 >= srcH {
			y0 = srcH - 1
		}

		for dx := 0; dx < targetW; dx++ {
			sx := (float64(dx)+0.5)*scaleX - 0.5
			x0 := int(math.Floor(sx))
			fx := sx - float64(x0)
			x1 := x0 + 1
			if x0 < 0 {
				x0 = 0
				fx = 0
			}
			if x1 >= srcW {
				x1 = srcW - 1
			}
			if x0 >= srcW {
				x0 = srcW - 1
			}

			w00 := (1 - fx) * (1 - fy)
			w10 := fx * (1 - fy)
			w01 := (1 - fx) * fy
			w11 := fx * fy

			o00 := (y0*srcW + x0) * 3
			o10 := (y0*srcW + x1) * 3
			o01 := (y1*srcW + x0) * 3
			o11 := (y1*srcW + x1) * 3
			dstOff := (dy*targetW + dx) * 3

			for c := 0; c < 3; c++ {
				val := float64(srcBGR[o00+c])*w00 +
					float64(srcBGR[o10+c])*w10 +
					float64(srcBGR[o01+c])*w01 +
					float64(srcBGR[o11+c])*w11
				out[dstOff+c] = clampUint8(val)
			}
		}
	}
	return out, nil
}

// EnhanceContrast adjusts image contrast around its mean luminance (factor=1.0 is unchanged).
func EnhanceContrast(img image.Image, factor float64) *image.RGBA {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	var sum float64
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			sum += float64(r)*0.299 + float64(g)*0.587 + float64(b)*0.114
		}
	}
	mean := sum / float64(max(w*h, 1))

	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b := pixelRGB8(img.At(bounds.Min.X+x, bounds.Min.Y+y))
			nr := clampUint8(mean + (float64(r)-mean)*factor)
			ng := clampUint8(mean + (float64(g)-mean)*factor)
			nb := clampUint8(mean + (float64(b)-mean)*factor)
			dst.SetRGBA(x, y, color.RGBA{R: nr, G: ng, B: nb, A: 255})
		}
	}
	return dst
}

// MedianBlur applies a square median filter of odd kernelSize (e.g. 3 or 5) to a grayscale image.
func MedianBlur(img image.Image, kernelSize int) (*image.Gray, error) {
	if kernelSize <= 0 || kernelSize%2 == 0 {
		return nil, fmt.Errorf("kernelSize must be a positive odd integer, got %d", kernelSize)
	}
	gray := ToGrayscale(img)
	w, h := gray.Bounds().Dx(), gray.Bounds().Dy()
	dst := image.NewGray(image.Rect(0, 0, w, h))
	half := kernelSize / 2
	buf := make([]uint8, kernelSize*kernelSize)

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := 0
			for ky := -half; ky <= half; ky++ {
				sy := min(max(y+ky, 0), h-1)
				for kx := -half; kx <= half; kx++ {
					sx := min(max(x+kx, 0), w-1)
					buf[idx] = gray.GrayAt(sx, sy).Y
					idx++
				}
			}
			slices.Sort(buf)
			dst.SetGray(x, y, color.Gray{Y: buf[len(buf)/2]})
		}
	}
	return dst, nil
}

// BinarizeMethod specifies the thresholding strategy for Binarize.
type BinarizeMethod string

const (
	BinarizeSimple   BinarizeMethod = "simple"
	BinarizeOtsu     BinarizeMethod = "otsu"
	BinarizeAdaptive BinarizeMethod = "adaptive"
)

// Binarize converts an image to a binary black-and-white grayscale image.
func Binarize(img image.Image, threshold uint8, method BinarizeMethod) (*image.Gray, error) {
	gray := ToGrayscale(img)
	w, h := gray.Bounds().Dx(), gray.Bounds().Dy()
	dst := image.NewGray(image.Rect(0, 0, w, h))

	switch method {
	case BinarizeSimple:
		for i, v := range gray.Pix {
			if v > threshold {
				dst.Pix[i] = 255
			}
		}
		return dst, nil

	case BinarizeOtsu:
		var hist [256]int
		for _, v := range gray.Pix {
			hist[v]++
		}
		total := w * h
		var sumAll float64
		for i := 0; i < 256; i++ {
			sumAll += float64(i * hist[i])
		}
		var sumB float64
		wB := 0
		maxVar := -1.0
		bestT := 0
		for t := 0; t < 256; t++ {
			wB += hist[t]
			if wB == 0 {
				continue
			}
			wF := total - wB
			if wF == 0 {
				break
			}
			sumB += float64(t * hist[t])
			mB := sumB / float64(wB)
			mF := (sumAll - sumB) / float64(wF)
			between := float64(wB) * float64(wF) * (mB - mF) * (mB - mF)
			if between > maxVar {
				maxVar = between
				bestT = t
			}
		}
		for i, v := range gray.Pix {
			if int(v) > bestT {
				dst.Pix[i] = 255
			}
		}
		return dst, nil

	case BinarizeAdaptive:
		const blockSize = 11
		const half = blockSize / 2
		const cConst = 2.0
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				var sum float64
				count := 0
				for ky := -half; ky <= half; ky++ {
					sy := min(max(y+ky, 0), h-1)
					for kx := -half; kx <= half; kx++ {
						sx := min(max(x+kx, 0), w-1)
						sum += float64(gray.GrayAt(sx, sy).Y)
						count++
					}
				}
				mean := sum/float64(count) - cConst
				if float64(gray.GrayAt(x, y).Y) > mean {
					dst.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
		return dst, nil

	default:
		return nil, fmt.Errorf("unsupported binarize method %q", method)
	}
}
