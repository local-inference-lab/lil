// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the lil project

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/local-inference-lab/lil/internal/launcher"
)

func configureTestTopologies(t *testing.T) string {
	t.Helper()
	directory := t.TempDir()
	t.Setenv("LIL_TOPOLOGY_DIR", directory)
	for _, fixture := range []string{"local.yaml", "spark.yaml"} {
		data, err := os.ReadFile(filepath.Join("..", "..", "internal", "launcher", "testdata", fixture))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(directory, fixture), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return directory
}

func testModelsConfig() string {
	return filepath.Join(
		"..", "..", "internal", "launcher", "testdata", "model-manifests",
	)
}

func TestListShowsFactsAndPerTopologyDefaults(t *testing.T) {
	configureTestTopologies(t)
	loaded, err := loadCatalog(context.Background(), testModelsConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded.drafts) != 1 {
		t.Fatalf("draft entries: %v", loaded.drafts)
	}
	output := ansi.Strip(renderList(loaded.models))
	for _, want := range []string{
		"Models  9\n\n",
		"DeepSeek-V4.1-Flash",
		"DeepSeek-V4-Flash-0731",
		"148.6 GiB stored  ·  family deepseek-v4  ·  speculator mtp",
		"155.4 GiB stored  ·  family deepseek-v4  ·  speculator dspark",
		"GLM-5.3-NVFP4",
		"GLM-5.3-NVFP4-Spark",
		"GLM-5.3 with NVFP4 routed experts",
		"432.9 GiB stored  ·  family glm  ·  speculator mtp",
		"defaults  ·  local-test: TP 8  ·  spark-test: TP 2",
		"98.6 GiB stored  ·  speculator mtp",
		"defaults  ·  local-test: TP 2  ·  spark-test: TP 2",
		"Topologies  2\n\n",
		"local-test",
		"local  ·  TP 1–12  ·  95.6 GiB/GPU  ·  sm_120a  ·  default TP fit",
		"spark-test",
		"Spark/RDMA  ·  TP 1–2  ·  108.0 GiB/rank  ·  sm_121a  ·  default TP all",
	} {
		if !strings.Contains(output, want) {
			t.Errorf("list output is missing %q:\n%s", want, output)
		}
	}
	for _, line := range strings.Split(strings.TrimSpace(output), "\n") {
		if width := lipgloss.Width(line); width > 80 {
			t.Errorf("list line is %d columns wide: %q", width, line)
		}
	}
}

func TestForwardedArgumentsRequireSeparatorAndRemainLast(t *testing.T) {
	configureTestTopologies(t)
	fs := newFlagSet("render")
	var values launchFlags
	configureLaunchFlags(fs, &values, false)
	values.modelsConfig = testModelsConfig()
	if err := fs.Parse([]string{
		"Qwen3.8-Flash-Next-NVFP4",
		"--speculator", "none",
		"--",
		"--disable-log-requests",
	}); err != nil {
		t.Fatal(err)
	}
	spec, err := buildSpec(context.Background(), fs, values)
	if err != nil {
		t.Fatal(err)
	}
	if got := spec.VLLMArgv[len(spec.VLLMArgv)-1]; got != "--disable-log-requests" {
		t.Fatalf("last vLLM argument: got %q", got)
	}
	if !slices.Contains(spec.VLLMArgv, "--max-model-len") || spec.TPSize != 2 {
		t.Fatalf("resolved argv is incomplete: %v", spec.VLLMArgv)
	}
}

func TestManagedForwardedArgumentFailsClosed(t *testing.T) {
	configureTestTopologies(t)
	fs := newFlagSet("render")
	var values launchFlags
	configureLaunchFlags(fs, &values, false)
	values.modelsConfig = testModelsConfig()
	if err := fs.Parse([]string{
		"Qwen3.8-Flash-Next-NVFP4",
		"--speculator", "none",
		"--",
		"--port", "9000",
	}); err != nil {
		t.Fatal(err)
	}
	_, err := buildSpec(context.Background(), fs, values)
	if err == nil || !strings.Contains(err.Error(), "launcher-managed") {
		t.Fatalf("managed argument error: %v", err)
	}
}

func TestDeepSeekVisionDefaultsAndExplicitVerificationOverrides(t *testing.T) {
	configureTestTopologies(t)
	for _, test := range []struct {
		name     string
		args     []string
		adaptive bool
	}{
		{"default", nil, true},
		{"enabled", []string{"--adaptive-verification=true"}, true},
		{"disabled", []string{"--adaptive-verification=false"}, false},
		{"target-only", []string{"--speculator=none"}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			fs := newFlagSet("render")
			var values launchFlags
			configureLaunchFlags(fs, &values, false)
			values.modelsConfig = testModelsConfig()
			args := append([]string{"DeepSeek-V4-Flash-Vision-Exp", "--config=local-test", "--tp=2"}, test.args...)
			if err := fs.Parse(args); err != nil {
				t.Fatal(err)
			}
			spec, err := buildSpec(context.Background(), fs, values)
			if err != nil {
				t.Fatal(err)
			}
			jsonOption := func(flag string) map[string]any {
				t.Helper()
				index := slices.Index(spec.VLLMArgv, flag)
				if index < 0 || index+1 >= len(spec.VLLMArgv) {
					t.Fatalf("missing %s in %v", flag, spec.VLLMArgv)
				}
				var value map[string]any
				if err := json.Unmarshal([]byte(spec.VLLMArgv[index+1]), &value); err != nil {
					t.Fatal(err)
				}
				return value
			}
			if test.name == "target-only" {
				if slices.Contains(spec.VLLMArgv, "--speculative-config") {
					t.Fatalf("target-only launch enables speculation: %v", spec.VLLMArgv)
				}
				return
			}
			draft := jsonOption("--speculative-config")
			if draft["model"] != "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp" || draft["revision"] != "6821d6ad3681a4b137b066b76094fa82ebd0a380" ||
				draft["method"] != "dspark" || draft["num_speculative_tokens"] != float64(7) || draft["draft_sample_method"] != "probabilistic" {
				t.Fatalf("vision DSpark configuration: %v", draft)
			}
			if (draft["enable_adaptive_verification"] == true) != test.adaptive {
				t.Fatalf("adaptive verification: got %v, want %v", draft["enable_adaptive_verification"], test.adaptive)
			}
			sizes := jsonOption("--compilation-config")["cudagraph_capture_sizes"].([]any)
			if sizes[len(sizes)-1] != float64(64) {
				t.Fatalf("vision DSpark capture envelope: %v", sizes)
			}
		})
	}
}

func TestConfigurationErrorsReturnUsageStatus(t *testing.T) {
	configureTestTopologies(t)
	status, err := execute(context.Background(), []string{
		"render",
		"Qwen3.8-Flash-Next-NVFP4",
		"--models-config", testModelsConfig(),
		"--model-path", "/does/not/exist",
	})
	if status != 2 || err == nil {
		t.Fatalf("status=%d error=%v", status, err)
	}

	status, err = execute(context.Background(), []string{"list", "unexpected"})
	if status != 2 || err == nil {
		t.Fatalf("list status=%d error=%v", status, err)
	}
}

func TestImportRequiresRepositoryAndSourceAndSupportsHelp(t *testing.T) {
	for _, args := range [][]string{{"import"}, {"import", "lab/Model"}, {"import", "lab/Model", "source", "extra"}} {
		if status, err := execute(context.Background(), args); status != 2 || err == nil {
			t.Fatalf("%v: status=%d error=%v", args, status, err)
		}
	}
	if status, err := execute(context.Background(), []string{"import", "--help"}); status != 0 || err != nil {
		t.Fatalf("import help: status=%d error=%v", status, err)
	}
}

func TestRenderJSONUsesSparkTopologyByKind(t *testing.T) {
	configureTestTopologies(t)
	fs := newFlagSet("render")
	var values launchFlags
	configureLaunchFlags(fs, &values, false)
	values.modelsConfig = testModelsConfig()
	values.config = "spark"
	if err := fs.Parse([]string{"GLM-5.3-Flash-NVFP4-Spark"}); err != nil {
		t.Fatal(err)
	}
	spec, err := buildSpec(context.Background(), fs, values)
	if err != nil {
		t.Fatal(err)
	}
	if spec.Topology.Spark == nil || spec.TPSize != 2 || len(spec.SparkNodes) != 2 {
		t.Fatalf("unexpected Spark spec: %+v", spec)
	}
}

func TestClusterHelpReturnsSuccess(t *testing.T) {
	for _, args := range [][]string{
		{"cluster", "--help"},
		{"cluster", "status", "--help"},
	} {
		status, err := execute(context.Background(), args)
		if status != 0 || err != nil {
			t.Errorf("%v: status=%d error=%v", args, status, err)
		}
	}
}

func TestDFlashLaunchValidatesTheDraftEntry(t *testing.T) {
	configureTestTopologies(t)
	fs := newFlagSet("render")
	var values launchFlags
	configureLaunchFlags(fs, &values, false)
	values.modelsConfig = testModelsConfig()
	if err := fs.Parse([]string{"GLM-5.3-Flash-NVFP4", "--speculator", "dflash"}); err != nil {
		t.Fatal(err)
	}
	spec, err := buildSpec(context.Background(), fs, values)
	if err != nil {
		t.Fatal(err)
	}
	if spec.Metadata["speculator"] != "dflash" {
		t.Fatalf("speculator: %v", spec.Metadata["speculator"])
	}
	loaded, err := loadCatalog(context.Background(), testModelsConfig())
	if err != nil {
		t.Fatal(err)
	}
	profile := loaded.models["GLM-5.3-Flash-NVFP4"]
	profile.Model = "local-inference-lab/Other"
	if err := loaded.draftFor(profile); err == nil || !strings.Contains(err.Error(), "not compatible") {
		t.Fatalf("incompatible draft: %v", err)
	}
	profile.Speculators.DFlash.Model = "local-inference-lab/Nope"
	if err := loaded.draftFor(profile); err == nil || !strings.Contains(err.Error(), "no catalog draft entry") {
		t.Fatalf("missing draft: %v", err)
	}
	profile.Speculators.DFlash.Model = profile.Model
	profile.Speculators.DFlash.Subfolder = "dflash"
	if err := loaded.draftFor(profile); err != nil {
		t.Fatalf("target-resident draft: %v", err)
	}
}

func captureStdout(t *testing.T, fn func() (int, error)) (int, error, string) {
	t.Helper()
	orig := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	status, execErr := fn()
	_ = w.Close()
	os.Stdout = orig
	var buf bytes.Buffer
	_, _ = io.Copy(&buf, r)
	_ = r.Close()
	return status, execErr, buf.String()
}

func TestPlanCommandJSONAndTableWithoutHostChecks(t *testing.T) {
	configureTestTopologies(t)

	// JSON output on local-test (note: local.yaml points to /home/luke/... which does NOT exist on disk,
	// confirming `lil plan` never invokes RunChecks!).
	status, err, out := captureStdout(t, func() (int, error) {
		return execute(context.Background(), []string{
			"plan",
			"Qwen3.8-Flash-Next-NVFP4",
			"--models-config", testModelsConfig(),
			"--topology", "local-test",
			"--json",
		})
	})
	if status != 0 || err != nil {
		t.Fatalf("lil plan --json: status=%d err=%v out=%s", status, err, out)
	}
	var plan launcher.FitPlan
	if err := json.Unmarshal([]byte(out), &plan); err != nil {
		t.Fatalf("invalid JSON output: %v\n%s", err, out)
	}
	if !plan.Fits || !plan.EstimateIsAdvisory || plan.Confidence != "advisory_vllm" {
		t.Fatalf("unexpected plan flags: fits=%v advisory=%v conf=%q", plan.Fits, plan.EstimateIsAdvisory, plan.Confidence)
	}
	if plan.KVBytesPerTokenPerRank <= 0 || plan.KVPageBytes <= 0 || plan.MaxKVTokensTotal <= 0 || plan.DownloadBytes <= 0 {
		t.Fatalf("expected positive KV & download fields, got %+v", plan)
	}
	if len(plan.ContextAtConcurrency) != 3 {
		t.Fatalf("expected C=1,4,8 estimates, got %+v", plan.ContextAtConcurrency)
	}

	// Verify --kv-dtype fp8 vs bfloat16 halves KV bytes/tok per rank.
	statusBF16, errBF16, outBF16 := captureStdout(t, func() (int, error) {
		return execute(context.Background(), []string{
			"plan",
			"Qwen3.8-Flash-Next-NVFP4",
			"--models-config", testModelsConfig(),
			"--topology", "local-test",
			"--tp", "2",
			"--kv-dtype", "bfloat16",
			"--json",
		})
	})
	statusFP8, errFP8, outFP8 := captureStdout(t, func() (int, error) {
		return execute(context.Background(), []string{
			"plan",
			"Qwen3.8-Flash-Next-NVFP4",
			"--models-config", testModelsConfig(),
			"--topology", "local-test",
			"--tp", "2",
			"--kv-dtype", "fp8",
			"--json",
		})
	})
	if statusBF16 != 0 || errBF16 != nil || statusFP8 != 0 || errFP8 != nil {
		t.Fatalf("kv-dtype runs failed: bf16=(%d,%v) fp8=(%d,%v)", statusBF16, errBF16, statusFP8, errFP8)
	}
	var planBF16, planFP8 launcher.FitPlan
	_ = json.Unmarshal([]byte(outBF16), &planBF16)
	_ = json.Unmarshal([]byte(outFP8), &planFP8)
	if planBF16.KVBytesPerTokenPerRank != 2*planFP8.KVBytesPerTokenPerRank {
		t.Fatalf("expected bf16 B/tok (%.1f) == 2 * fp8 B/tok (%.1f)",
			planBF16.KVBytesPerTokenPerRank, planFP8.KVBytesPerTokenPerRank)
	}

	// Human-readable table output.
	statusTbl, errTbl, outTbl := captureStdout(t, func() (int, error) {
		return execute(context.Background(), []string{
			"plan",
			"Qwen3.8-Flash-Next-NVFP4",
			"--models-config", testModelsConfig(),
			"--config", "local-test",
		})
	})
	if statusTbl != 0 || errTbl != nil {
		t.Fatalf("lil plan table: status=%d err=%v", statusTbl, errTbl)
	}
	plain := ansi.Strip(outTbl)
	for _, want := range []string{"Fit Plan", "FIT", "WTS/RANK", "SAFE_KV", "KV B/TOK", "C=1", "C=4", "C=8", "estimate_is_advisory=true"} {
		if !strings.Contains(plain, want) {
			t.Errorf("plan table missing %q:\n%s", want, plain)
		}
	}
}

func TestPlanCommandNoFitReturnsStatusOneWithValidJSON(t *testing.T) {
	dir := configureTestTopologies(t)
	tightYAML := `schema_version: 1
kind: local
name: tight-24g
host: 0.0.0.0
port: 8000
gpu_memory_utilization: 0.90
default_tp: fit
device_memory_bytes: 25769803776
repo_root: /nonexistent/vllm
python: /nonexistent/python
b12x_root: /nonexistent/b12x
cuda_home: /nonexistent/cuda
cute_dsl_arch: sm_120a
device_pools:
  - [0]
environment: {}
`
	tightPath := filepath.Join(dir, "tight-24g.yaml")
	if err := os.WriteFile(tightPath, []byte(tightYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	status, err, out := captureStdout(t, func() (int, error) {
		return execute(context.Background(), []string{
			"plan",
			"GLM-5.3-Flash-NVFP4",
			"--models-config", testModelsConfig(),
			"--topology", tightPath,
			"--json",
		})
	})
	if status != 1 || err != nil {
		t.Fatalf("expected status=1 err=nil on no-fit, got status=%d err=%v", status, err)
	}
	var plan launcher.FitPlan
	if err := json.Unmarshal([]byte(out), &plan); err != nil {
		t.Fatalf("invalid no-fit JSON: %v\n%s", err, out)
	}
	if plan.Fits || !plan.EstimateIsAdvisory || len(plan.Reasons) == 0 {
		t.Fatalf("unexpected no-fit plan: %+v", plan)
	}
}

func TestPlanCommandFlagValidationAndHelp(t *testing.T) {
	configureTestTopologies(t)
	if status, err := execute(context.Background(), []string{"plan", "--help"}); status != 0 || err != nil {
		t.Fatalf("plan --help: status=%d err=%v", status, err)
	}
	for _, args := range [][]string{
		{"plan"},
		{"plan", "A", "B"},
		{"plan", "Qwen3.8-Flash-Next-NVFP4", "--models-config", testModelsConfig(), "--config", "local-test", "--topology", "spark-test"},
		{"plan", "Qwen3.8-Flash-Next-NVFP4", "--models-config", testModelsConfig(), "--kv-dtype", "fp8", "--kv-cache-dtype", "bfloat16"},
		{"plan", "Qwen3.8-Flash-Next-NVFP4", "--models-config", testModelsConfig(), "--ple-cpu-offload", "--no-ple-cpu-offload"},
	} {
		if status, err := execute(context.Background(), args); status != 2 || err == nil {
			t.Errorf("%v: expected status=2 err!=nil, got status=%d err=%v", args, status, err)
		}
	}
}
