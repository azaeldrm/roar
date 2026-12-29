package roar

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

type hintsGoldenFile struct {
	HintBudget int `json:"hintBudget"`
	BuildHints []struct {
		Input HintSources `json:"input"`
		Want  string      `json:"want"`
	} `json:"buildHints"`
	TokensIn []struct {
		Input string `json:"input"`
		Want  int    `json:"want"`
	} `json:"tokensIn"`
	TechWords []struct {
		Input []string `json:"input"`
		Want  []string `json:"want"`
	} `json:"techWords"`
}

func TestHintsGolden(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "hints-golden.json"))
	if err != nil {
		t.Fatalf("read testdata/hints-golden.json: %v", err)
	}
	var golden hintsGoldenFile
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatalf("parse hints-golden.json: %v", err)
	}
	if golden.HintBudget != HintBudget {
		t.Fatalf("HintBudget = %d, want %d", HintBudget, golden.HintBudget)
	}
	if len(golden.BuildHints) == 0 || len(golden.TokensIn) == 0 || len(golden.TechWords) == 0 {
		t.Fatalf("golden file unexpectedly empty: build=%d tokens=%d tech=%d",
			len(golden.BuildHints), len(golden.TokensIn), len(golden.TechWords))
	}

	t.Run("tokensIn", func(t *testing.T) {
		for i, tc := range golden.TokensIn {
			got := tokensIn(tc.Input)
			if got != tc.Want {
				t.Errorf("tokensIn[%d](%q) = %d, want %d", i, tc.Input, got, tc.Want)
			}
		}
	})

	t.Run("techWords", func(t *testing.T) {
		for i, tc := range golden.TechWords {
			got := techWords(tc.Input)
			want := tc.Want
			if want == nil {
				want = []string{}
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("techWords[%d](%q) = %#v, want %#v", i, tc.Input, got, want)
			}
		}
	})

	t.Run("buildHints", func(t *testing.T) {
		for i, tc := range golden.BuildHints {
			got := BuildHints(tc.Input)
			if got != tc.Want {
				t.Errorf("BuildHints[%d](%+v) = %q, want %q", i, tc.Input, got, tc.Want)
			}
		}
	})
}
