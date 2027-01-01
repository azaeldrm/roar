package roar

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var goFenceRe = regexp.MustCompile("(?s)```go\\r?\\n(.*?)\\r?\\n```")

func TestREADMEGoCodeBlocksCompile(t *testing.T) {
	readmeBytes, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	readme := string(readmeBytes)

	// Privacy check: README code blocks must not print transcript text.
	for _, bad := range []string{"fmt.Println(tr.Text)", "fmt.Print(tr.Text)", "fmt.Printf(\"%s\", tr.Text)", "fmt.Println(dict.Text)"} {
		if strings.Contains(readme, bad) {
			t.Fatalf("README.md prints transcript text: %q", bad)
		}
	}

	matches := goFenceRe.FindAllStringSubmatch(readme, -1)
	if len(matches) < 5 {
		t.Fatalf("expected >= 5 Go code blocks in README.md, found %d", len(matches))
	}

	modDir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}

	tmpDir := t.TempDir()
	goMod := "module readmecheck\n\ngo 1.24\n\nrequire github.com/azaeldrm/roar/bindings/go v0.2.0\n\nreplace github.com/azaeldrm/roar/bindings/go => " + modDir + "\n"
	if err := os.WriteFile(filepath.Join(tmpDir, "go.mod"), []byte(goMod), 0o644); err != nil {
		t.Fatalf("write go.mod: %v", err)
	}

	// Copy go.sum if one exists (stdlib only, so none expected).
	var snippetBodies strings.Builder
	snippetBodies.WriteString("package snippets\n\nimport (\n\t\"context\"\n\t\"errors\"\n\t\"log\"\n\n\troar \"github.com/azaeldrm/roar/bindings/go\"\n)\n\n")
	snippetBodies.WriteString("var _ = context.Background\nvar _ = errors.Is\nvar _ = log.Printf\nvar _ = roar.Version\n\n")

	mainCount := 0
	snippetCount := 0
	for i, m := range matches {
		code := strings.TrimSpace(m[1])
		if strings.HasPrefix(code, "package ") {
			mainCount++
			pkgDir := filepath.Join(tmpDir, "cmd", "block"+string(rune('0'+mainCount)))
			if err := os.MkdirAll(pkgDir, 0o755); err != nil {
				t.Fatalf("mkdir %s: %v", pkgDir, err)
			}
			if err := os.WriteFile(filepath.Join(pkgDir, "main.go"), []byte(code+"\n"), 0o644); err != nil {
				t.Fatalf("write block %d: %v", i, err)
			}
		} else {
			snippetCount++
			snippetBodies.WriteString(code)
			snippetBodies.WriteString("\n\n")
		}
	}
	if mainCount == 0 || snippetCount == 0 {
		t.Fatalf("unexpected block split: main=%d snippets=%d", mainCount, snippetCount)
	}

	snipDir := filepath.Join(tmpDir, "snippets")
	if err := os.MkdirAll(snipDir, 0o755); err != nil {
		t.Fatalf("mkdir snippets: %v", err)
	}
	if err := os.WriteFile(filepath.Join(snipDir, "snippets.go"), []byte(snippetBodies.String()), 0o644); err != nil {
		t.Fatalf("write snippets.go: %v", err)
	}

	args := []string{"build"}
	if readmeBuildTag != "" {
		args = append(args, "-tags", readmeBuildTag)
	}
	args = append(args, "./...")
	cmd := exec.Command("go", args...)
	cmd.Dir = tmpDir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("README Go code blocks failed to compile:\n%s\nerr: %v", string(out), err)
	}
	t.Logf("compiled %d README Go code blocks (%d full programs, %d snippets)", len(matches), mainCount, snippetCount)
}
