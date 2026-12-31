package roar

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"testing"
	"unsafe"
)

type abiLayoutFile struct {
	ABIVersion int                       `json:"abi_version"`
	Structs    map[string]abiStructEntry `json:"structs"`
}

type abiStructEntry struct {
	Size   uintptr            `json:"size"`
	Align  uintptr            `json:"align"`
	Fields map[string][2]uint `json:"fields"`
}

func TestHeaderMatchesIncludeDir(t *testing.T) {
	incDir := os.Getenv("ROAR_INCLUDE_DIR")
	if incDir == "" {
		t.Skip("skipping header sync test: ROAR_INCLUDE_DIR is not set")
	}
	want, err := os.ReadFile(filepath.Join(incDir, "roar.h"))
	if err != nil {
		t.Fatalf("read $ROAR_INCLUDE_DIR/roar.h: %v", err)
	}
	got, err := os.ReadFile("roar.h")
	if err != nil {
		t.Fatalf("read bundled roar.h: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("bundled roar.h differs from $ROAR_INCLUDE_DIR/roar.h")
	}
}

func TestStructLayoutsLP64(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 || runtime.GOOS == "windows" {
		t.Skipf("skipping LP64 layout check on %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "layout-lp64.json"))
	if err != nil {
		t.Fatalf("read testdata/layout-lp64.json: %v", err)
	}
	var spec abiLayoutFile
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatalf("parse layout-lp64.json: %v", err)
	}
	if spec.ABIVersion != ExpectedABIVersion {
		t.Fatalf("layout-lp64.json abi_version=%d, want %d", spec.ABIVersion, ExpectedABIVersion)
	}
	if got := ABIVersion(); got != spec.ABIVersion {
		t.Fatalf("roar_abi_version()=%d, want %d", got, spec.ABIVersion)
	}

	gotLayouts := cStructLayouts()
	if len(gotLayouts) != len(spec.Structs) {
		t.Fatalf("checked %d structs, layout spec has %d", len(gotLayouts), len(spec.Structs))
	}
	for name, want := range spec.Structs {
		got, ok := gotLayouts[name]
		if !ok {
			t.Errorf("missing layout entry for %s", name)
			continue
		}
		if got.size != want.Size {
			t.Errorf("%s: size=%d, want %d", name, got.size, want.Size)
		}
		if got.align != want.Align {
			t.Errorf("%s: align=%d, want %d", name, got.align, want.Align)
		}
		if len(got.fields) != len(want.Fields) {
			t.Errorf("%s: field count=%d, want %d", name, len(got.fields), len(want.Fields))
		}
		for fname, fspec := range want.Fields {
			fgot, ok := got.fields[fname]
			if !ok {
				t.Errorf("%s.%s: missing from cStructLayouts", name, fname)
				continue
			}
			wantOff, wantSize := uintptr(fspec[0]), uintptr(fspec[1])
			if fgot.offset != wantOff || fgot.size != wantSize {
				t.Errorf("%s.%s: offset=%d size=%d, want offset=%d size=%d",
					name, fname, fgot.offset, fgot.size, wantOff, wantSize)
			}
		}
	}
}

func TestSymbolCoverage(t *testing.T) {
	required := []string{
		"roar_abi_version",
		"roar_block_init",
		"roar_cancel",
		"roar_chunker_capture",
		"roar_chunker_create",
		"roar_chunker_describe",
		"roar_chunker_feed",
		"roar_chunker_finish",
		"roar_chunker_free",
		"roar_chunker_params_init",
		"roar_chunker_speech_span",
		"roar_active_route",
		"roar_finish_init",
		"roar_get_model_info",
		"roar_hardware_listener_set",
		"roar_is_hardware_yielded",
		"roar_is_supported",
		"roar_last_error",
		"roar_live_accept",
		"roar_live_audio",
		"roar_live_create",
		"roar_live_fed_init",
		"roar_live_feed",
		"roar_live_feed_float",
		"roar_live_finish",
		"roar_live_free",
		"roar_live_job_init",
		"roar_live_next",
		"roar_live_params_init",
		"roar_live_step",
		"roar_live_text",
		"roar_live_update_init",
		"roar_load",
		"roar_log_set",
		"roar_merge_texts",
		"roar_model_at",
		"roar_model_count",
		"roar_model_find",
		"roar_model_info_init",
		"roar_next_job",
		"roar_options_init",
		"roar_pcm16_to_float",
		"roar_piece_samples",
		"roar_pieces_count",
		"roar_pieces_free",
		"roar_pieces_get",
		"roar_result_free",
		"roar_result_init",
		"roar_resume",
		"roar_split",
		"roar_status_name",
		"roar_string_free",
		"roar_threads_for",
		"roar_transcribe",
		"roar_transcribe_params_init",
		"roar_unload",
		"roar_verify_model",
		"roar_wav_read",
		"roar_wav_samples",
		"roar_wav_size_pcm16",
		"roar_wav_write_pcm16",
		"roar_yield",
	}
	forbidden := []string{
		"roar_canceller_create",
		"roar_canceller_free",
		"roar_engine_load",
		"roar_engine_free",
		"roar_engine_backend",
		"roar_engine_decoder_backend",
		"roar_engine_params_init_sized",
		"roar_live_params_init_sized",
		"roar_model_info_init_sized",
		"roar_transcribe_long",
		"roar_result_text",
		"roar_result_language",
		"roar_result_detail",
		"roar_result_timings",
		"ROAR_BACKEND_OPENCL",
	}

	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("readdir: %v", err)
	}
	var combined strings.Builder
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		b, err := os.ReadFile(e.Name())
		if err != nil {
			t.Fatalf("read %s: %v", e.Name(), err)
		}
		combined.Write(b)
		combined.WriteByte('\n')
	}
	src := combined.String()

	for _, sym := range required {
		re := regexp.MustCompile(`\b` + regexp.QuoteMeta(sym) + `\b`)
		if !re.MatchString(src) {
			t.Errorf("required C symbol %s is not referenced in package sources", sym)
		}
	}
	for _, sym := range forbidden {
		re := regexp.MustCompile(`\b` + regexp.QuoteMeta(sym) + `\b`)
		if re.MatchString(src) {
			t.Errorf("forbidden removed C symbol %s must not be bound", sym)
		}
	}
}
