package charset

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
)

// RangePreset represents the built-in character set range presets compatible with ddddocr.
type RangePreset int

const (
	// RangeDigits restricts recognition to digits 0-9.
	RangeDigits RangePreset = 0
	// RangeLowercase restricts recognition to lowercase English letters a-z.
	RangeLowercase RangePreset = 1
	// RangeUppercase restricts recognition to uppercase English letters A-Z.
	RangeUppercase RangePreset = 2
	// RangeLetters restricts recognition to English letters a-z and A-Z.
	RangeLetters RangePreset = 3
	// RangeLowercaseDigits restricts recognition to lowercase letters a-z and digits 0-9.
	RangeLowercaseDigits RangePreset = 4
	// RangeUppercaseDigits restricts recognition to uppercase letters A-Z and digits 0-9.
	RangeUppercaseDigits RangePreset = 5
	// RangeAlphanumeric restricts recognition to a-z, A-Z, and 0-9.
	RangeAlphanumeric RangePreset = 6
	// RangeNonAlphanumeric restricts recognition to default charset excluding a-z, A-Z, and 0-9.
	RangeNonAlphanumeric RangePreset = 7
)

const (
	digitsChars    = "0123456789"
	lowercaseChars = "abcdefghijklmnopqrstuvwxyz"
	uppercaseChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)

// CustomCharsetConfig represents the JSON schema used by custom ddddocr ONNX models.
type CustomCharsetConfig struct {
	Charset []string `json:"charset"`
	Word    bool     `json:"word"`
	Image   []int    `json:"image"`
	Channel int      `json:"channel"`
}

// ParseCustomCharsetConfig parses and validates a custom charset JSON payload.
func ParseCustomCharsetConfig(data []byte) (*CustomCharsetConfig, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("invalid charset JSON: %w", err)
	}
	for _, key := range []string{"charset", "word", "image", "channel"} {
		if _, ok := raw[key]; !ok {
			return nil, fmt.Errorf("charset config missing required field %q", key)
		}
	}

	var cfg CustomCharsetConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to decode charset config: %w", err)
	}
	if len(cfg.Charset) == 0 {
		return nil, fmt.Errorf("charset config has empty charset")
	}
	if len(cfg.Image) < 2 {
		return nil, fmt.Errorf("charset config image field must contain [width, height]")
	}
	if cfg.Channel <= 0 {
		return nil, fmt.Errorf("charset config channel must be positive, got %d", cfg.Channel)
	}
	return &cfg, nil
}

// LoadCustomCharsetFile loads and validates a custom charset JSON file from disk.
func LoadCustomCharsetFile(path string) (*CustomCharsetConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read charset file %q: %w", path, err)
	}
	return ParseCustomCharsetConfig(data)
}

// Manager manages the active character set and optional character range restriction.
type Manager struct {
	charset      []string
	charToIndex  map[string]int
	charsetRange []string
	validIndices []int
	hasRange     bool
}

// NewManager creates a Manager initialized with the given charset slice (copied defensively).
func NewManager(chars []string) *Manager {
	m := &Manager{}
	m.SetCharset(chars)
	return m
}

// NewDefaultManager creates a Manager loaded with either the old/default or beta charset.
func NewDefaultManager(old, beta bool) *Manager {
	m := &Manager{}
	m.LoadDefault(old, beta)
	return m
}

// LoadDefault loads the built-in old/default or beta character set.
func (m *Manager) LoadDefault(old, beta bool) {
	if beta && !old {
		m.SetCharset(BetaCharset)
	} else {
		m.SetCharset(OldCharset)
	}
}

// SetCharset replaces the underlying charset and clears any active range filter.
func (m *Manager) SetCharset(chars []string) {
	m.charset = slices.Clone(chars)
	m.charToIndex = make(map[string]int, len(chars))
	for i, ch := range chars {
		if _, exists := m.charToIndex[ch]; !exists {
			m.charToIndex[ch] = i
		}
	}
	m.ClearRanges()
}

// SetRangesPreset restricts recognition using one of the built-in presets (0-7).
func (m *Manager) SetRangesPreset(preset RangePreset) error {
	chars, err := m.charsForPreset(preset)
	if err != nil {
		return err
	}
	return m.SetRangesList(chars)
}

// SetRangesString restricts recognition to the Unicode characters in s.
func (m *Manager) SetRangesString(s string) error {
	if s == "" {
		return fmt.Errorf("charset range string cannot be empty")
	}
	chars := make([]string, 0, len(s))
	for _, r := range s {
		chars = append(chars, string(r))
	}
	return m.SetRangesList(chars)
}

// SetRangesList restricts recognition to the given character tokens.
func (m *Manager) SetRangesList(chars []string) error {
	if len(chars) == 0 {
		return fmt.Errorf("charset range list cannot be empty")
	}
	validIndices, rangeList := m.ComputeValidIndices(chars)
	m.charsetRange = rangeList
	m.validIndices = validIndices
	m.hasRange = true
	return nil
}

// ComputeValidIndicesForPreset computes valid indices without mutating manager state.
func (m *Manager) ComputeValidIndicesForPreset(preset RangePreset) ([]int, error) {
	chars, err := m.charsForPreset(preset)
	if err != nil {
		return nil, err
	}
	indices, _ := m.ComputeValidIndices(chars)
	return indices, nil
}

// ComputeValidIndicesForString computes valid indices for s without mutating manager state.
func (m *Manager) ComputeValidIndicesForString(s string) ([]int, error) {
	if s == "" {
		return nil, fmt.Errorf("charset range string cannot be empty")
	}
	chars := make([]string, 0, len(s))
	for _, r := range s {
		chars = append(chars, string(r))
	}
	indices, _ := m.ComputeValidIndices(chars)
	return indices, nil
}

// ComputeValidIndices resolves a list of allowed character strings into sorted unique charset indices,
// always including the CTC blank token ("", index 0) if present.
func (m *Manager) ComputeValidIndices(chars []string) ([]int, []string) {
	seen := make(map[string]struct{}, len(chars)+1)
	rangeList := make([]string, 0, len(chars)+1)
	indices := make([]int, 0, len(chars)+1)

	addToken := func(tok string) {
		if _, ok := seen[tok]; ok {
			return
		}
		seen[tok] = struct{}{}
		rangeList = append(rangeList, tok)
		if idx, ok := m.charToIndex[tok]; ok {
			indices = append(indices, idx)
		}
	}

	// Always include CTC blank token so constrained decoding can emit blanks between repeated characters.
	addToken("")
	for _, ch := range chars {
		addToken(ch)
	}
	slices.Sort(indices)
	return indices, rangeList
}

func (m *Manager) charsForPreset(preset RangePreset) ([]string, error) {
	switch preset {
	case RangeDigits:
		return splitRunes(digitsChars), nil
	case RangeLowercase:
		return splitRunes(lowercaseChars), nil
	case RangeUppercase:
		return splitRunes(uppercaseChars), nil
	case RangeLetters:
		return splitRunes(lowercaseChars + uppercaseChars), nil
	case RangeLowercaseDigits:
		return splitRunes(lowercaseChars + digitsChars), nil
	case RangeUppercaseDigits:
		return splitRunes(uppercaseChars + digitsChars), nil
	case RangeAlphanumeric:
		return splitRunes(lowercaseChars + uppercaseChars + digitsChars), nil
	case RangeNonAlphanumeric:
		excluded := digitsChars + lowercaseChars + uppercaseChars
		out := make([]string, 0, len(m.charset))
		for _, ch := range m.charset {
			if ch == "" {
				continue
			}
			if !strings.Contains(excluded, ch) {
				out = append(out, ch)
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported charset range preset %d (expected 0-7)", int(preset))
	}
}

func splitRunes(s string) []string {
	out := make([]string, 0, len(s))
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

// ClearRanges removes any active character set restriction.
func (m *Manager) ClearRanges() {
	m.charsetRange = nil
	m.validIndices = nil
	m.hasRange = false
}

// HasRange reports whether a range restriction is currently active.
func (m *Manager) HasRange() bool {
	return m.hasRange
}

// ValidIndices returns a copy of the active valid indices, or nil if no range restriction is set.
func (m *Manager) ValidIndices() []int {
	if !m.hasRange {
		return nil
	}
	return slices.Clone(m.validIndices)
}

// Charset returns a defensive copy of the full character set.
func (m *Manager) Charset() []string {
	return slices.Clone(m.charset)
}

// CharsetRange returns a defensive copy of the active charset range list.
func (m *Manager) CharsetRange() []string {
	return slices.Clone(m.charsetRange)
}

// CharToIndex returns the index of ch in the charset, or -1 if absent.
func (m *Manager) CharToIndex(ch string) int {
	if idx, ok := m.charToIndex[ch]; ok {
		return idx
	}
	return -1
}

// IndexToChar returns the character at index, or "" if out of bounds.
func (m *Manager) IndexToChar(index int) string {
	if index >= 0 && index < len(m.charset) {
		return m.charset[index]
	}
	return ""
}

// Size returns the number of tokens in the full charset.
func (m *Manager) Size() int {
	return len(m.charset)
}
