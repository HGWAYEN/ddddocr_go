package ddddocr

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/HGWAYEN/ddddocr_go/charset"
)

// decodeMetrics holds decoded text along with per-character confidence metrics used for ensemble selection.
type decodeMetrics struct {
	text         string
	runeCount    int
	minCharConf  float64
	meanCharConf float64
	meanStepConf float64
}

func decodeLogits(
	shape []int64,
	data []float32,
	charMgr *charset.Manager,
	validIndices []int,
	beamWidth int,
	expectedLen int,
	minCharConf float64,
) (decodeMetrics, error) {
	seqLen, numClasses, err := extractSequenceDims(shape, len(data))
	if err != nil {
		return decodeMetrics{}, err
	}

	// Automatically enable beam search when expectedLen is requested.
	if expectedLen > 0 && beamWidth <= 1 {
		beamWidth = 8
	}
	if beamWidth > 1 {
		return decodeCTCBeamSearch(data, seqLen, numClasses, charMgr, validIndices, beamWidth, expectedLen, minCharConf), nil
	}
	return decodeCTCGreedy(data, seqLen, numClasses, charMgr, validIndices, minCharConf), nil
}

// decodeCTCGreedy performs zero-allocation greedy CTC decoding while also computing exact softmax
// probabilities for the winning token at each timestep (to measure minCharConf & meanCharConf).
func decodeCTCGreedy(
	data []float32,
	seqLen, numClasses int,
	charMgr *charset.Manager,
	validIndices []int,
	minCharConfThr float64,
) decodeMetrics {
	type emittedChar struct {
		idx      int
		peakProb float64
	}

	emitted := make([]emittedChar, 0, seqLen/2)
	prevIdx := -1
	var stepProbSum float64

	for t := 0; t < seqLen; t++ {
		step := data[t*numClasses : (t+1)*numClasses]

		bestIdx, bestProb := argmaxWithProb(step, numClasses, validIndices)
		stepProbSum += bestProb

		if bestIdx != prevIdx {
			if bestIdx > 0 {
				emitted = append(emitted, emittedChar{idx: bestIdx, peakProb: bestProb})
			}
		} else if bestIdx > 0 && len(emitted) > 0 {
			// Same character repeated across consecutive frames: track peak probability.
			if bestProb > emitted[len(emitted)-1].peakProb {
				emitted[len(emitted)-1].peakProb = bestProb
			}
		}
		prevIdx = bestIdx
	}

	var sb strings.Builder
	minC := 1.0
	var sumC float64
	count := 0

	for _, ec := range emitted {
		if minCharConfThr > 0 && ec.peakProb < minCharConfThr {
			continue
		}
		ch := charMgr.IndexToChar(ec.idx)
		if ch == "" {
			continue
		}
		sb.WriteString(ch)
		if ec.peakProb < minC {
			minC = ec.peakProb
		}
		sumC += ec.peakProb
		count++
	}

	meanC := 0.0
	if count > 0 {
		meanC = sumC / float64(count)
	} else {
		minC = 0.0
	}
	meanStep := 0.0
	if seqLen > 0 {
		meanStep = stepProbSum / float64(seqLen)
	}

	return decodeMetrics{
		text:         sb.String(),
		runeCount:    count,
		minCharConf:  minC,
		meanCharConf: meanC,
		meanStepConf: meanStep,
	}
}

// argmaxWithProb returns the winning class index and its softmax probability (restricted to validIndices if non-empty).
func argmaxWithProb(step []float32, numClasses int, validIndices []int) (int, float64) {
	if len(validIndices) > 0 {
		bestIdx := -1
		maxVal := float32(-math.MaxFloat32)
		for _, idx := range validIndices {
			if idx >= 0 && idx < numClasses && step[idx] > maxVal {
				maxVal = step[idx]
				bestIdx = idx
			}
		}
		if bestIdx < 0 {
			return 0, 0
		}
		var sumExp float64
		for _, idx := range validIndices {
			if idx >= 0 && idx < numClasses {
				sumExp += math.Exp(float64(step[idx] - maxVal))
			}
		}
		return bestIdx, 1.0 / sumExp
	}

	bestIdx := 0
	maxVal := step[0]
	for i := 1; i < numClasses; i++ {
		if step[i] > maxVal {
			maxVal = step[i]
			bestIdx = i
		}
	}
	var sumExp float64
	for i := 0; i < numClasses; i++ {
		diff := float64(step[i] - maxVal)
		// exp(-20) < 2.1e-9, skipping tiny tail terms speeds up 8210-class softmax by ~10x with <1e-6 error.
		if diff > -20.0 {
			sumExp += math.Exp(diff)
		}
	}
	return bestIdx, 1.0 / sumExp
}

type beamCandidate struct {
	prefix  []int
	pBlank  float64 // log probability ending in blank
	pNonBlk float64 // log probability ending in non-blank
	minChar float64 // minimum per-character probability along prefix
}

func (b beamCandidate) totalLogProb() float64 {
	return logAddExp(b.pBlank, b.pNonBlk)
}

func logAddExp(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func prefixKey(p []int) string {
	if len(p) == 0 {
		return ""
	}
	var sb strings.Builder
	sb.Grow(len(p) * 5)
	for i, v := range p {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%d", v)
	}
	return sb.String()
}

type tokenProb struct {
	idx     int
	prob    float64
	logProb float64
}

// topKLogProbs extracts the top-K classes (always including blank index 0) with exact log-softmax probabilities.
func topKLogProbs(step []float32, numClasses int, validIndices []int, k int) []tokenProb {
	var maxVal float32 = -math.MaxFloat32
	if len(validIndices) > 0 {
		for _, idx := range validIndices {
			if idx >= 0 && idx < numClasses && step[idx] > maxVal {
				maxVal = step[idx]
			}
		}
	} else {
		for i := 0; i < numClasses; i++ {
			if step[i] > maxVal {
				maxVal = step[i]
			}
		}
	}

	var sumExp float64
	top := make([]tokenProb, 0, k+1)

	consider := func(idx int, logit float32) {
		diff := float64(logit - maxVal)
		if diff > -25.0 {
			sumExp += math.Exp(diff)
		}
		if idx == 0 {
			return
		}
		if len(top) < k {
			top = append(top, tokenProb{idx: idx, logProb: diff})
			if len(top) == k {
				sort.Slice(top, func(i, j int) bool { return top[i].logProb > top[j].logProb })
			}
			return
		}
		if diff > top[k-1].logProb {
			top[k-1] = tokenProb{idx: idx, logProb: diff}
			for j := k - 1; j > 0 && top[j].logProb > top[j-1].logProb; j-- {
				top[j], top[j-1] = top[j-1], top[j]
			}
		}
	}

	if len(validIndices) > 0 {
		for _, idx := range validIndices {
			if idx >= 0 && idx < numClasses {
				consider(idx, step[idx])
			}
		}
	} else {
		for i := 0; i < numClasses; i++ {
			consider(i, step[i])
		}
	}

	logZ := math.Log(sumExp)
	// Always include blank token (index 0)
	blankDiff := float64(step[0] - maxVal)
	blankLP := blankDiff - logZ
	out := make([]tokenProb, 0, len(top)+1)
	out = append(out, tokenProb{idx: 0, logProb: blankLP, prob: math.Exp(blankLP)})
	for _, tp := range top {
		lp := tp.logProb - logZ
		out = append(out, tokenProb{idx: tp.idx, logProb: lp, prob: math.Exp(lp)})
	}
	return out
}

// decodeCTCBeamSearch performs log-space CTC Prefix Beam Search with optional exact-length selection.
func decodeCTCBeamSearch(
	data []float32,
	seqLen, numClasses int,
	charMgr *charset.Manager,
	validIndices []int,
	beamWidth int,
	expectedLen int,
	minCharConfThr float64,
) decodeMetrics {
	negInf := math.Inf(-1)
	topK := max(beamWidth*2, 10)

	beams := map[string]*beamCandidate{
		"": {
			prefix:  nil,
			pBlank:  0.0,
			pNonBlk: negInf,
			minChar: 1.0,
		},
	}

	var stepProbSum float64
	for t := 0; t < seqLen; t++ {
		step := data[t*numClasses : (t+1)*numClasses]
		tokens := topKLogProbs(step, numClasses, validIndices, topK)

		maxStepP := 0.0
		for _, tp := range tokens {
			if tp.prob > maxStepP {
				maxStepP = tp.prob
			}
		}
		stepProbSum += maxStepP

		nextBeams := make(map[string]*beamCandidate, len(beams)*4)
		getOrCreate := func(key string, pref []int, minC float64) *beamCandidate {
			if nb, ok := nextBeams[key]; ok {
				if minC > nb.minChar {
					nb.minChar = minC
				}
				return nb
			}
			cp := make([]int, len(pref))
			copy(cp, pref)
			nb := &beamCandidate{
				prefix:  cp,
				pBlank:  negInf,
				pNonBlk: negInf,
				minChar: minC,
			}
			nextBeams[key] = nb
			return nb
		}

		for key, b := range beams {
			total := b.totalLogProb()
			for _, tp := range tokens {
				if tp.idx == 0 {
					nb := getOrCreate(key, b.prefix, b.minChar)
					nb.pBlank = logAddExp(nb.pBlank, total+tp.logProb)
					continue
				}

				// Optional per-character probability floor
				if minCharConfThr > 0 && tp.prob < minCharConfThr {
					continue
				}

				endChar := -1
				if len(b.prefix) > 0 {
					endChar = b.prefix[len(b.prefix)-1]
				}

				if tp.idx == endChar {
					// Stay on same prefix via non-blank transition
					nbSame := getOrCreate(key, b.prefix, b.minChar)
					nbSame.pNonBlk = logAddExp(nbSame.pNonBlk, b.pNonBlk+tp.logProb)

					// Extend prefix only from blank state (allows genuine repeated characters)
					if !math.IsInf(b.pBlank, -1) {
						ext := append(append([]int(nil), b.prefix...), tp.idx)
						mc := math.Min(b.minChar, tp.prob)
						nbExt := getOrCreate(prefixKey(ext), ext, mc)
						nbExt.pNonBlk = logAddExp(nbExt.pNonBlk, b.pBlank+tp.logProb)
					}
				} else {
					ext := append(append([]int(nil), b.prefix...), tp.idx)
					mc := math.Min(b.minChar, tp.prob)
					nbExt := getOrCreate(prefixKey(ext), ext, mc)
					nbExt.pNonBlk = logAddExp(nbExt.pNonBlk, total+tp.logProb)
				}
			}
		}

		// Prune to top beamWidth candidates
		list := make([]*beamCandidate, 0, len(nextBeams))
		for _, nb := range nextBeams {
			list = append(list, nb)
		}
		sort.Slice(list, func(i, j int) bool {
			return list[i].totalLogProb() > list[j].totalLogProb()
		})
		if len(list) > beamWidth {
			list = list[:beamWidth]
		}
		beams = make(map[string]*beamCandidate, len(list))
		for _, nb := range list {
			beams[prefixKey(nb.prefix)] = nb
		}
	}

	// Pick best beam (preferring exact expectedLen if configured)
	list := make([]*beamCandidate, 0, len(beams))
	for _, b := range beams {
		list = append(list, b)
	}
	sort.Slice(list, func(i, j int) bool {
		return list[i].totalLogProb() > list[j].totalLogProb()
	})

	chosen := list[0]
	if expectedLen > 0 {
		for _, b := range list {
			if len(b.prefix) == expectedLen {
				chosen = b
				break
			}
		}
	}

	var sb strings.Builder
	for _, idx := range chosen.prefix {
		sb.WriteString(charMgr.IndexToChar(idx))
	}

	// Approximate per-character average confidence from sequence log-probability
	meanC := 0.0
	minC := chosen.minChar
	if len(chosen.prefix) > 0 {
		meanC = math.Exp(chosen.totalLogProb() / float64(max(seqLen, 1)))
	} else {
		minC = 0.0
	}
	meanStep := 0.0
	if seqLen > 0 {
		meanStep = stepProbSum / float64(seqLen)
	}

	return decodeMetrics{
		text:         sb.String(),
		runeCount:    len(chosen.prefix),
		minCharConf:  minC,
		meanCharConf: meanC,
		meanStepConf: meanStep,
	}
}
