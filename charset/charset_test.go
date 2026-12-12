package charset

import (
	"slices"
	"testing"
)

func TestDefaultCharsets(t *testing.T) {
	if len(OldCharset) != 8210 {
		t.Fatalf("expected OldCharset len 8210, got %d", len(OldCharset))
	}
	if len(BetaCharset) != 8210 {
		t.Fatalf("expected BetaCharset len 8210, got %d", len(BetaCharset))
	}
	if OldCharset[0] != "" || BetaCharset[0] != "" {
		t.Fatalf("expected blank token at index 0")
	}

	m := NewDefaultManager(false, false)
	if m.Size() != 8210 {
		t.Fatalf("expected manager size 8210, got %d", m.Size())
	}
	if m.CharToIndex("3") < 0 {
		t.Fatalf("expected '3' in OldCharset")
	}

	mb := NewDefaultManager(false, true)
	if mb.IndexToChar(1) != BetaCharset[1] {
		t.Fatalf("expected beta charset token %q, got %q", BetaCharset[1], mb.IndexToChar(1))
	}
}

func TestCharsetRangePresets(t *testing.T) {
	m := NewDefaultManager(false, false)

	if err := m.SetRangesPreset(RangeDigits); err != nil {
		t.Fatalf("SetRangesPreset(RangeDigits) failed: %v", err)
	}
	if !m.HasRange() {
		t.Fatalf("expected HasRange to be true")
	}
	indices := m.ValidIndices()
	// Blank + 10 digits
	if len(indices) != 11 {
		t.Fatalf("expected 11 valid indices for digits+blank, got %d", len(indices))
	}
	if !slices.Contains(indices, 0) {
		t.Fatalf("expected blank index 0 to be included")
	}
	for d := '0'; d <= '9'; d++ {
		idx := m.CharToIndex(string(d))
		if !slices.Contains(indices, idx) {
			t.Fatalf("expected digit %q (idx %d) in valid indices", string(d), idx)
		}
	}

	if err := m.SetRangesString("abc123"); err != nil {
		t.Fatalf("SetRangesString failed: %v", err)
	}
	if len(m.ValidIndices()) != 7 {
		t.Fatalf("expected 7 valid indices (blank + 6 chars), got %d", len(m.ValidIndices()))
	}

	m.ClearRanges()
	if m.HasRange() || m.ValidIndices() != nil {
		t.Fatalf("expected cleared ranges")
	}
}

func TestParseCustomCharsetConfig(t *testing.T) {
	raw := []byte(`{"charset":["","0","1","a"],"word":false,"image":[-1,64],"channel":1}`)
	cfg, err := ParseCustomCharsetConfig(raw)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(cfg.Charset) != 4 || cfg.Channel != 1 || cfg.Image[0] != -1 || cfg.Image[1] != 64 {
		t.Fatalf("unexpected parsed config: %+v", cfg)
	}

	if _, err := ParseCustomCharsetConfig([]byte(`{"charset":["a"]}`)); err == nil {
		t.Fatalf("expected error for missing required fields")
	}
}
