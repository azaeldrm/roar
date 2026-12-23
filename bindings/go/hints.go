package roar

import (
	"regexp"
	"strings"
	"unicode/utf16"
)

// HintBudget is the default maximum token budget for BuildHints.
// Whisper's prompt holds 223 tokens; hints stay well under by a conservative count.
const HintBudget = 200

// HintSources provides domain context for BuildHints.
type HintSources struct {
	// Priority holds highest-priority terms (e.g. hostnames, key entities),
	// placed last in the prompt where Whisper keeps them.
	Priority []string `json:"priority,omitempty"`
	// Machines is an alias for Priority (e.g. machine names in multi-host apps).
	Machines []string `json:"machines,omitempty"`
	// Folder is an optional active folder path whose leaf segment is kept near the end.
	Folder string `json:"folder,omitempty"`
	// Names holds secondary named entities (projects, containers, contacts, vocabulary).
	Names []string `json:"names,omitempty"`
	// Terms holds additional explicit domain terms (same tier as Names).
	Terms []string `json:"terms,omitempty"`
	// Recent holds recent texts scanned for technical identifiers (filenames, flags, symbols, acronyms).
	Recent []string `json:"recent,omitempty"`
	// Budget is the maximum token budget. Nil defaults to HintBudget (200).
	Budget *int `json:"budget,omitempty"`
}

var (
	hintControlRe = regexp.MustCompile(`<\|?|\|?>`)
	techWordRe    = regexp.MustCompile(`[~./0-9A-Za-z_@:+\-]*[0-9A-Za-z_][0-9A-Za-z_./@:+\-]*`)
	allDigitsRe   = regexp.MustCompile(`^[0-9]+$`)
	httpPrefixRe  = regexp.MustCompile(`^https?:`)
	camelCaseRe   = regexp.MustCompile(`[a-z][A-Z]`)
	allCapsRe     = regexp.MustCompile(`^[A-Z]{2,}$`)
)

var hintStopWords = func() map[string]struct{} {
	words := strings.Fields(
		"the and for that this with from have will your you are was were what when where which while would could should there their them then than into about after before because just like only also some more most other been being does done here make made over such very want need sure okay yes not can its it's",
	)
	m := make(map[string]struct{}, len(words))
	for _, w := range words {
		m[w] = struct{}{}
	}
	return m
}()

func isJSWhitespaceUnit(u uint16) bool {
	switch {
	case u == 0x0020 || (u >= 0x0009 && u <= 0x000D):
		return true
	case u == 0x00A0 || u == 0x1680 || u == 0x2028 || u == 0x2029 || u == 0x202F || u == 0x205F || u == 0x3000 || u == 0xFEFF:
		return true
	case u >= 0x2000 && u <= 0x200A:
		return true
	default:
		return false
	}
}

func isJSWhitespaceRune(r rune) bool {
	if r < 0 || r > 0xFFFF {
		return false
	}
	return isJSWhitespaceUnit(uint16(r))
}

func isASCIILower(u uint16) bool { return u >= 'a' && u <= 'z' }
func isASCIIUpper(u uint16) bool { return u >= 'A' && u <= 'Z' }
func isASCIIDigit(u uint16) bool { return u >= '0' && u <= '9' }

// tokensIn mirrors Roar's conservative token count for Whisper's BPE tokenizer
// using JavaScript UTF-16 code-unit semantics: each run of ASCII letters counts
// as ceil(len/3) (a capital starts a new run so camelCase splits), each digit
// and each non-whitespace UTF-16 code unit counts as 1.
func tokensIn(text string) int {
	u16 := utf16.Encode([]rune(text))
	n := 0
	for i := 0; i < len(u16); {
		u := u16[i]
		if isASCIILower(u) {
			j := i + 1
			for j < len(u16) && isASCIILower(u16[j]) {
				j++
			}
			n += (j - i + 2) / 3
			i = j
			continue
		}
		if isASCIIUpper(u) {
			if i+1 < len(u16) && isASCIILower(u16[i+1]) {
				j := i + 2
				for j < len(u16) && isASCIILower(u16[j]) {
					j++
				}
				n += (j - i + 2) / 3
				i = j
				continue
			}
			j := i + 1
			for j < len(u16) && isASCIIUpper(u16[j]) {
				j++
			}
			if j < len(u16) && isASCIILower(u16[j]) {
				j--
			}
			n += (j - i + 2) / 3
			i = j
			continue
		}
		if isASCIIDigit(u) {
			n++
			i++
			continue
		}
		if !isJSWhitespaceUnit(u) {
			n++
		}
		i++
	}
	return n
}

func hasTechChar(w string) bool {
	if strings.ContainsAny(w, "./_@-") {
		return true
	}
	if camelCaseRe.MatchString(w) {
		return true
	}
	hasDigit := false
	hasLetter := false
	for i := 0; i < len(w); i++ {
		c := w[i]
		if c >= '0' && c <= '9' {
			hasDigit = true
		} else if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') {
			hasLetter = true
		}
	}
	if hasDigit && hasLetter {
		return true
	}
	return allCapsRe.MatchString(w)
}

func trimWordEdges(w string) string {
	start := 0
	for start < len(w) && (w[start] == '.' || w[start] == '/' || w[start] == ':') {
		start++
	}
	end := len(w)
	for end > start && (w[end-1] == '.' || w[end-1] == ':') {
		end--
	}
	return w[start:end]
}

func lastNonEmptySegment(s string) string {
	parts := strings.Split(s, "/")
	for i := len(parts) - 1; i >= 0; i-- {
		if parts[i] != "" {
			return parts[i]
		}
	}
	return ""
}

// techWords extracts domain-specific identifiers (filenames, commands, flags,
// camelCase/snake_case symbols, acronyms, mixed alphanumeric tokens) from
// recent text, newest first.
func techWords(texts []string) []string {
	seen := make(map[string]struct{})
	out := make([]string, 0)
	for ti := len(texts) - 1; ti >= 0; ti-- {
		words := techWordRe.FindAllString(texts[ti], -1)
		for wi := len(words) - 1; wi >= 0; wi-- {
			w := trimWordEdges(words[wi])
			if len(w) < 3 || len(w) > 40 || allDigitsRe.MatchString(w) || httpPrefixRe.MatchString(w) {
				continue
			}
			if !hasTechChar(w) {
				continue
			}
			if _, stop := hintStopWords[strings.ToLower(w)]; stop {
				continue
			}
			leaf := w
			if strings.Contains(w, "/") {
				if seg := lastNonEmptySegment(w); seg != "" {
					leaf = seg
				}
			}
			if len(leaf) < 3 {
				continue
			}
			key := strings.ToLower(leaf)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			out = append(out, leaf)
		}
	}
	return out
}

func cleanHint(s string) string {
	s = hintControlRe.ReplaceAllString(s, "")
	return strings.TrimFunc(s, isJSWhitespaceRune)
}

// BuildHints builds a ", "-separated prompt or vocabulary hint string for one
// dictation, ordered most important last (over its token budget the engine
// keeps the tail of the prompt):
// recent technical words -> Names / Terms -> Folder leaf -> Priority / Machines.
//
// Hints are trimmed to Budget tokens (default HintBudget = 200), least important
// dropped first, and control-token syntax (<|...|>) is stripped.
// Returns "" when there is nothing to hint.
func BuildHints(src HintSources) string {
	budget := HintBudget
	if src.Budget != nil {
		budget = *src.Budget
	}

	var leaf string
	if src.Folder != "" {
		folder := strings.TrimRight(cleanHint(src.Folder), "/")
		leaf = lastNonEmptySegment(folder)
	}

	recent := techWords(src.Recent)
	ranked := make([]string, 0, len(src.Priority)+len(src.Machines)+1+len(src.Names)+len(src.Terms)+len(recent))
	appendClean := func(items []string) {
		for _, item := range items {
			if c := cleanHint(item); c != "" {
				ranked = append(ranked, c)
			}
		}
	}
	appendClean(src.Priority)
	appendClean(src.Machines)
	if c := cleanHint(leaf); c != "" {
		ranked = append(ranked, c)
	}
	appendClean(src.Names)
	appendClean(src.Terms)
	appendClean(recent)

	seen := make(map[string]struct{}, len(ranked))
	kept := make([]string, 0, len(ranked))
	used := 0
	for _, word := range ranked {
		key := strings.ToLower(word)
		if _, ok := seen[key]; ok {
			continue
		}
		cost := tokensIn(word) + 1 // +1 for comma separator
		if used+cost > budget {
			continue
		}
		seen[key] = struct{}{}
		kept = append(kept, word)
		used += cost
	}

	for i, j := 0, len(kept)-1; i < j; i, j = i+1, j-1 {
		kept[i], kept[j] = kept[j], kept[i]
	}
	return strings.Join(kept, ", ")
}
