package ddddocr

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"strings"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

const (
	// MaxImageBytes is the maximum allowed raw image size (8 MiB), matching the Python library.
	MaxImageBytes = 8 * 1024 * 1024
	// MaxImageSide is the maximum allowed image width or height (4096 px), matching the Python library.
	MaxImageSide = 4096
)

// AllowedImageFormats lists the image formats supported by DecodeImageBytes.
var AllowedImageFormats = []string{"png", "jpeg", "jpg", "webp", "bmp", "gif", "tiff"}

// DecodeImageBytes decodes raw image bytes (PNG, JPEG, WEBP, BMP, GIF, TIFF) and validates size limits.
func DecodeImageBytes(data []byte) (image.Image, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: empty image data", ErrInvalidImage)
	}
	if len(data) > MaxImageBytes {
		return nil, fmt.Errorf("%w: image size %d exceeds limit %d", ErrInvalidImage, len(data), MaxImageBytes)
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%w: failed to decode image: %v", ErrInvalidImage, err)
	}
	if err := validateImageBounds(img); err != nil {
		return nil, err
	}
	return img, nil
}

// DecodeImageFile reads and decodes an image file from disk.
func DecodeImageFile(path string) (image.Image, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("%w: failed to read image file %q: %v", ErrInvalidImage, path, err)
	}
	return DecodeImageBytes(data)
}

// Base64ToImage decodes a base64-encoded image string (with or without a data URI prefix).
func Base64ToImage(b64 string) (image.Image, error) {
	data, err := DecodeBase64Bytes(b64)
	if err != nil {
		return nil, err
	}
	return DecodeImageBytes(data)
}

// DecodeBase64Bytes decodes a base64 string (optionally stripping a data:image/...;base64, prefix).
func DecodeBase64Bytes(b64 string) ([]byte, error) {
	s := strings.TrimSpace(b64)
	if idx := strings.Index(s, ","); idx != -1 && strings.HasPrefix(strings.ToLower(s[:idx]), "data:") {
		s = s[idx+1:]
	}
	if s == "" {
		return nil, fmt.Errorf("%w: empty base64 string", ErrInvalidImage)
	}
	data, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		// Fallback to RawStdEncoding in case padding '=' was omitted.
		data, err = base64.RawStdEncoding.DecodeString(s)
		if err != nil {
			return nil, fmt.Errorf("%w: invalid base64 data: %v", ErrInvalidImage, err)
		}
	}
	return data, nil
}

// GetImageBase64 reads an image file from disk and returns its base64-encoded string.
func GetImageBase64(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("%w: failed to read %q: %v", ErrInvalidImage, path, err)
	}
	return base64.StdEncoding.EncodeToString(data), nil
}

func validateImageBounds(img image.Image) error {
	if img == nil {
		return fmt.Errorf("%w: nil image", ErrInvalidImage)
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return fmt.Errorf("%w: invalid image dimensions %dx%d", ErrInvalidImage, w, h)
	}
	if w > MaxImageSide || h > MaxImageSide {
		return fmt.Errorf("%w: image dimensions %dx%d exceed max side %d", ErrInvalidImage, w, h, MaxImageSide)
	}
	return nil
}
