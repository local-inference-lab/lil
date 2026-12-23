// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the lil project

package launcher

import (
	"math"
	"strings"
	"testing"
)

const testGiB = int64(1) << 30
const testMiB = int64(1) << 20

func gibBytes(v float64) int64 { return int64(v * float64(testGiB)) }

func boolPtr(v bool) *bool    { return &v }
func intPtr(v int) *int       { return &v }
func strPtr(v string) *string { return &v }

func approxEqual(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol
}

func makeTestTopology(name string, numGPUs int, deviceGiB, hostRAMGiB, util float64, unified bool) Topology {
	pool := make([]int, numGPUs)
	for i := range numGPUs {
		pool[i] = i
	}
	arch := "sm_120a"
	if unified {
		arch = "sm_121a"
	}
	return Topology{
		Kind:                 "local",
		GPUMemoryUtilization: util,
		DefaultTP:            DefaultTPFit,
		Local: &LocalTopology{
			Name:              name,
			Host:              "0.0.0.0",
			Port:              8000,
			DeviceMemoryBytes: int64(deviceGiB * float64(testGiB)),
			HostRAMBytes:      int64(hostRAMGiB * float64(testGiB)),
			UnifiedMemory:     unified,
			RepoRoot:          "/nonexistent/vllm",
			Python:            "/nonexistent/python",
			B12XRoot:          "/nonexistent/b12x",
			CUDAHome:          "/nonexistent/cuda",
			CuteDSLArch:       arch,
			DevicePools:       [][]int{pool},
			Environment:       map[string]string{},
		},
	}
}

func makeProfileFromConfig(t *testing.T, name, repo string, cfg map[string]any, weightBytes int64, kvDType string) ModelProfile {
	t.Helper()
	facts, err := FactsFromConfig(cfg, weightBytes, "test", repo+"@test")
	if err != nil {
		t.Fatalf("FactsFromConfig(%s): %v", name, err)
	}
	return ModelProfile{
		Name:        name,
		Model:       repo,
		Precision:   PrecisionPolicy{DType: "bfloat16"},
		Cache:       CachePolicy{KVCacheDType: kvDType},
		Speculators: SpeculatorPolicy{Default: "none"},
		Facts:       facts,
	}
}

func repeatStrings(n int, s string) []any {
	out := make([]any, n)
	for i := range n {
		out[i] = s
	}
	return out
}

func alternatingLayers(total, fullEvery int, fullName, otherName string) []any {
	out := make([]any, total)
	for i := range total {
		if (i+1)%fullEvery == 0 {
			out[i] = fullName
		} else {
			out[i] = otherName
		}
	}
	return out
}

func TestExtractKVGeometryAllNineArchitectures(t *testing.T) {
	config := loadTestConfig(t)

	// 1. Qwen3.5 (Hybrid Gated DeltaNet 24L + Full GQA 8L + 1 MTP)
	qwen35Cfg := map[string]any{
		"architectures": []any{"Qwen3_5ForConditionalGeneration"},
		"vision_config": map[string]any{"hidden_size": 1152},
		"text_config": map[string]any{
			"model_type":              "qwen3_5_text",
			"num_hidden_layers":       32,
			"num_attention_heads":     16,
			"num_key_value_heads":     4,
			"head_dim":                256,
			"hidden_size":             4096,
			"max_position_embeddings": 262144,
			"mtp_num_hidden_layers":   1,
			"layer_types":             alternatingLayers(32, 4, "full_attention", "linear_attention"),
			"linear_num_key_heads":    16,
			"linear_num_value_heads":  32,
			"linear_key_head_dim":     128,
			"linear_value_head_dim":   128,
			"linear_conv_kernel_dim":  4,
		},
	}
	q35 := ExtractKVGeometry(qwen35Cfg)
	if q35.FullKVLayers != 9 || q35.LinearOrSSMLayers != 24 {
		t.Fatalf("Qwen3.5 layers: got full=%d lin=%d, want 9, 24", q35.FullKVLayers, q35.LinearOrSSMLayers)
	}
	if !approxEqual(q35.KVBytesPerTokenBF16TP1, 36864, 0.1) || !approxEqual(q35.KVBytesPerTokenFP8TP1, 18432, 0.1) {
		t.Fatalf("Qwen3.5 KV B/tok: got bf16=%.1f fp8=%.1f, want 36864 / 18432", q35.KVBytesPerTokenBF16TP1, q35.KVBytesPerTokenFP8TP1)
	}
	if !approxEqual(float64(q35.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB), 49.1, 0.2) {
		t.Fatalf("Qwen3.5 recurrent state: got %.2f MiB, want ~49.1 MiB", float64(q35.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB))
	}

	// 2. Qwen3.8-Flash-Next-NVFP4 (from real testdata: 36 GDN + 12 Full + 1 MTP + 512E MoE + PLE)
	q38 := config.profiles[qwenProfile].Facts.KVGeometry
	if q38 == nil {
		t.Fatal("Qwen3.8 KVGeometry is nil")
	}
	if q38.FullKVLayers != 13 || q38.LinearOrSSMLayers != 36 || q38.NumExperts != 512 || !q38.HasVision {
		t.Fatalf("Qwen3.8 geometry mismatch: %+v", q38)
	}
	if !approxEqual(q38.KVBytesPerTokenBF16TP1, 26624, 0.1) || !approxEqual(q38.KVBytesPerTokenFP8TP1, 13312, 0.1) {
		t.Fatalf("Qwen3.8 KV B/tok: got bf16=%.1f fp8=%.1f, want 26624 / 13312", q38.KVBytesPerTokenBF16TP1, q38.KVBytesPerTokenFP8TP1)
	}
	if !approxEqual(float64(q38.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB), 110.1, 0.2) {
		t.Fatalf("Qwen3.8 recurrent state: got %.2f MiB, want ~110.1 MiB", float64(q38.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB))
	}
	if !approxEqual(gib(q38.State.OffloadableTableBytes), 26.82, 0.05) || q38.State.OffloadableToDisk {
		t.Fatalf("Qwen3.8 PLE offload: got %.2f GiB disk=%v, want ~26.82 GiB RAM", gib(q38.State.OffloadableTableBytes), q38.State.OffloadableToDisk)
	}

	// 3a. DeepSeek-V3 Standard MLA (61L + 1 MTP, lora=512, rope=64)
	dsv3Cfg := map[string]any{
		"architectures":            []any{"DeepseekV3ForCausalLM"},
		"model_type":               "deepseek_v3",
		"num_hidden_layers":        61,
		"num_attention_heads":      128,
		"num_key_value_heads":      128,
		"hidden_size":              7168,
		"kv_lora_rank":             512,
		"qk_rope_head_dim":         64,
		"num_nextn_predict_layers": 1,
		"n_routed_experts":         256,
		"max_position_embeddings":  163840,
	}
	dsv3 := ExtractKVGeometry(dsv3Cfg)
	if dsv3.KVHeadsShardable || !approxEqual(dsv3.KVBytesPerTokenBF16TP1, 71424, 0.1) || !approxEqual(dsv3.KVBytesPerTokenFP8TP1, 39680, 0.1) {
		t.Fatalf("DeepSeek-V3 MLA: got shard=%v bf16=%.1f fp8=%.1f, want false, 71424, 39680",
			dsv3.KVHeadsShardable, dsv3.KVBytesPerTokenBF16TP1, dsv3.KVBytesPerTokenFP8TP1)
	}

	// 3b. DeepSeek-V4.1-Flash Shared-KV MLA/MQA + Engram (from real testdata)
	ds41 := config.profiles["DeepSeek-V4.1-Flash"].Facts.KVGeometry
	if ds41 == nil || ds41.KVBytesPerTokenNative == nil {
		t.Fatalf("DeepSeek-V4.1-Flash KVGeometry/native missing: %+v", ds41)
	}
	if !approxEqual(*ds41.KVBytesPerTokenNative, 890.0, 0.1) {
		t.Fatalf("DeepSeek-V4.1-Flash native KV B/tok: got %.1f, want 890.0", *ds41.KVBytesPerTokenNative)
	}
	engramW := ds41.State.OffloadableTableBytes - ds41.State.OffloadableScaleBytes
	if !approxEqual(gib(engramW), 183.11, 0.05) || !approxEqual(gib(ds41.State.OffloadableScaleBytes), 5.72, 0.05) || !ds41.State.OffloadableToDisk {
		t.Fatalf("DeepSeek-V4.1-Flash Engram: got %.2f GiB wts + %.2f GiB scales disk=%v",
			gib(engramW), gib(ds41.State.OffloadableScaleBytes), ds41.State.OffloadableToDisk)
	}

	// 4. GLM-5.3-Flash MLA + DSA + KDA (from real testdata)
	glm53 := config.profiles[glmFlashProfile].Facts.KVGeometry
	if glm53 == nil {
		t.Fatal("GLM-5.3-Flash KVGeometry is nil")
	}
	if !approxEqual(glm53.KVBytesPerTokenFP8TP1, 7788, 0.5) {
		t.Fatalf("GLM-5.3-Flash FP8 KV B/tok: got %.1f, want 7788", glm53.KVBytesPerTokenFP8TP1)
	}
	if got := KVBytesPerTokenPerRank(glm53, 2, 2, "fp8"); !approxEqual(got, 3894, 0.5) {
		t.Fatalf("GLM-5.3-Flash TP2/DCP2 FP8 KV B/tok: got %.1f, want 3894", got)
	}
	if glm53.LinearOrSSMLayers != 34 || glm53.State.RecurrentStateBytesPerSeqTP1 <= 0 {
		t.Fatalf("GLM-5.3-Flash KDA state missing: %+v", glm53)
	}

	// 5. Muse Glimmer SWA + Global Hybrid (via sliding_window_pattern)
	museCfg := map[string]any{
		"architectures":           []any{"MuseGlimmerForCausalLM"},
		"model_type":              "muse_glimmer",
		"num_hidden_layers":       48,
		"num_attention_heads":     32,
		"num_key_value_heads":     8,
		"head_dim":                128,
		"hidden_size":             4096,
		"sliding_window":          2048,
		"sliding_window_pattern":  4,
		"max_position_embeddings": 131072,
	}
	muse := ExtractKVGeometry(museCfg)
	if muse.FullKVLayers != 12 || muse.SWAKVLayers != 36 || muse.SlidingWindow != 2048 {
		t.Fatalf("Muse Glimmer layers: got full=%d swa=%d W=%d, want 12, 36, 2048",
			muse.FullKVLayers, muse.SWAKVLayers, muse.SlidingWindow)
	}
	if !approxEqual(muse.KVBytesPerTokenFP8TP1, float64(12*2*8*128), 0.1) {
		t.Fatalf("Muse Glimmer FP8 KV B/tok: got %.1f, want %d", muse.KVBytesPerTokenFP8TP1, 12*2*8*128)
	}

	// 6. Gemma-4-31B (50 SWA W=1024 + 10 Global K=V kvh=4 hd=512)
	gemmaLayers := make([]any, 60)
	for i := range 60 {
		if (i+1)%6 == 0 {
			gemmaLayers[i] = "full_attention"
		} else {
			gemmaLayers[i] = "sliding_attention"
		}
	}
	gemmaCfg := map[string]any{
		"architectures": []any{"Gemma4ForConditionalGeneration"},
		"text_config": map[string]any{
			"model_type":                 "gemma4_text",
			"num_hidden_layers":          60,
			"num_attention_heads":        32,
			"num_key_value_heads":        16,
			"head_dim":                   256,
			"num_global_key_value_heads": 4,
			"global_head_dim":            512,
			"attention_k_eq_v":           true,
			"sliding_window":             1024,
			"layer_types":                gemmaLayers,
			"max_position_embeddings":    262144,
		},
	}
	gemma := ExtractKVGeometry(gemmaCfg)
	if gemma.FullKVLayers != 10 || gemma.SWAKVLayers != 50 || gemma.SlidingWindow != 1024 {
		t.Fatalf("Gemma-4 layers: got full=%d swa=%d W=%d", gemma.FullKVLayers, gemma.SWAKVLayers, gemma.SlidingWindow)
	}
	if !approxEqual(gemma.KVBytesPerTokenBF16TP1, 40960, 0.1) || !approxEqual(gemma.KVBytesPerTokenFP8TP1, 20480, 0.1) {
		t.Fatalf("Gemma-4 global KV B/tok: got bf16=%.1f fp8=%.1f, want 40960 / 20480", gemma.KVBytesPerTokenBF16TP1, gemma.KVBytesPerTokenFP8TP1)
	}
	swaCapFP8 := swaStatePerSeqPerRank(gemma, 1, 1024, "fp8")
	if !approxEqual(swaCapFP8/float64(testMiB), 400.0, 0.5) {
		t.Fatalf("Gemma-4 SWA window state FP8: got %.1f MiB, want 400.0 MiB", swaCapFP8/float64(testMiB))
	}

	// 7. Llama-3.1-70B Dense GQA (80L, kvh=8, hd=128)
	llamaCfg := map[string]any{
		"architectures":           []any{"LlamaForCausalLM"},
		"model_type":              "llama",
		"num_hidden_layers":       80,
		"num_attention_heads":     64,
		"num_key_value_heads":     8,
		"head_dim":                128,
		"hidden_size":             8192,
		"max_position_embeddings": 131072,
	}
	llama := ExtractKVGeometry(llamaCfg)
	if !approxEqual(llama.KVBytesPerTokenBF16TP1, 327680, 0.1) || !approxEqual(llama.KVBytesPerTokenFP8TP1, 163840, 0.1) {
		t.Fatalf("Llama-3.1-70B KV B/tok: got bf16=%.1f fp8=%.1f", llama.KVBytesPerTokenBF16TP1, llama.KVBytesPerTokenFP8TP1)
	}
	if got := KVBytesPerTokenPerRank(llama, 2, 1, "fp8"); !approxEqual(got, 81920, 0.1) {
		t.Fatalf("Llama-3.1-70B TP=2 FP8 KV B/tok: got %.1f, want 81920", got)
	}

	// 8. Mistral (pure SWA v0.1 + standard GQA v0.3)
	mistralSWACfg := map[string]any{
		"architectures":           []any{"MistralForCausalLM"},
		"model_type":              "mistral",
		"num_hidden_layers":       32,
		"num_attention_heads":     32,
		"num_key_value_heads":     8,
		"head_dim":                128,
		"hidden_size":             4096,
		"sliding_window":          4096,
		"max_position_embeddings": 32768,
	}
	mistralSWA := ExtractKVGeometry(mistralSWACfg)
	if mistralSWA.SWAKVLayers != 32 || mistralSWA.SlidingWindow != 4096 || mistralSWA.FullKVLayers != 0 {
		t.Fatalf("Mistral SWA: %+v", mistralSWA)
	}
	if got := KVBytesPerTokenPerRank(mistralSWA, 1, 1, "fp8"); !approxEqual(got, float64(32*2*8*128), 0.1) {
		t.Fatalf("Mistral SWA FP8 B/tok: got %.1f, want %d", got, 32*2*8*128)
	}

	// 9. Nemotron-3-Nano Hybrid (23 Mamba2 + 6 Attn + 23 MoE)
	nemotronCfg := map[string]any{
		"architectures":           []any{"NemotronHForCausalLM"},
		"model_type":              "nemotron_h",
		"num_hidden_layers":       52,
		"num_attention_heads":     32,
		"num_key_value_heads":     2,
		"head_dim":                128,
		"hidden_size":             2688,
		"hybrid_override_pattern": strings.Repeat("M", 23) + strings.Repeat("*", 6) + strings.Repeat("E", 23),
		"mamba_num_heads":         64,
		"mamba_head_dim":          64,
		"ssm_state_size":          128,
		"n_groups":                8,
		"conv_kernel":             4,
		"max_position_embeddings": 262144,
	}
	nemotron := ExtractKVGeometry(nemotronCfg)
	if nemotron.FullKVLayers != 6 || nemotron.LinearOrSSMLayers != 23 {
		t.Fatalf("Nemotron layers: got full=%d mamba=%d, want 6, 23", nemotron.FullKVLayers, nemotron.LinearOrSSMLayers)
	}
	if !approxEqual(nemotron.KVBytesPerTokenBF16TP1, 6144, 0.1) || !approxEqual(nemotron.KVBytesPerTokenFP8TP1, 3072, 0.1) {
		t.Fatalf("Nemotron KV B/tok: got bf16=%.1f fp8=%.1f, want 6144 / 3072", nemotron.KVBytesPerTokenBF16TP1, nemotron.KVBytesPerTokenFP8TP1)
	}
	if !approxEqual(float64(nemotron.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB), 46.8, 0.2) {
		t.Fatalf("Nemotron Mamba2 state: got %.2f MiB, want ~46.8 MiB", float64(nemotron.State.RecurrentStateBytesPerSeqTP1)/float64(testMiB))
	}
}

func TestPlanFitEightOOMNegativeControlsAndPositiveControl(t *testing.T) {
	config := loadTestConfig(t)

	r4090 := makeTestTopology("rtx4090-1x", 1, 24.0, 64.0, 0.90, false)
	r5090 := makeTestTopology("rtx5090-1x", 1, 32.0, 64.0, 0.90, false)
	pro6k1 := makeTestTopology("pro6000-1x", 1, 95.59, 122.0, 0.95, false)
	pro6k2 := makeTestTopology("pro6000-2x", 2, 95.59, 122.0, 0.95, false)
	spark1 := makeTestTopology("spark-gb10-1x", 1, 108.0, 128.0, 0.90, true)

	qwen32B := makeProfileFromConfig(t, "Qwen3-32B", "Qwen/Qwen3-32B", map[string]any{
		"architectures":           []any{"Qwen3ForCausalLM"},
		"model_type":              "qwen3",
		"num_hidden_layers":       64,
		"num_attention_heads":     64,
		"num_key_value_heads":     8,
		"head_dim":                128,
		"hidden_size":             5120,
		"max_position_embeddings": 40960,
	}, gibBytes(61.0), "fp8")

	llama70B := makeProfileFromConfig(t, "Llama-3.1-70B", "NousResearch/Meta-Llama-3.1-70B-Instruct", map[string]any{
		"architectures":           []any{"LlamaForCausalLM"},
		"model_type":              "llama",
		"num_hidden_layers":       80,
		"num_attention_heads":     64,
		"num_key_value_heads":     8,
		"head_dim":                128,
		"hidden_size":             8192,
		"max_position_embeddings": 131072,
	}, gibBytes(131.4), "fp8")

	dsv3 := makeProfileFromConfig(t, "DeepSeek-V3", "deepseek-ai/DeepSeek-V3", map[string]any{
		"architectures":            []any{"DeepseekV3ForCausalLM"},
		"model_type":               "deepseek_v3",
		"num_hidden_layers":        61,
		"num_attention_heads":      128,
		"num_key_value_heads":      128,
		"hidden_size":              7168,
		"kv_lora_rank":             512,
		"qk_rope_head_dim":         64,
		"num_nextn_predict_layers": 1,
		"n_routed_experts":         256,
		"max_position_embeddings":  163840,
	}, gibBytes(641.3), "fp8")

	ds41 := config.profiles["DeepSeek-V4.1-Flash"]
	ds41Copy := ds41
	ds41Facts := *ds41.Facts
	ds41Facts.WeightBytes = gibBytes(475.3)
	ds41Copy.Facts = &ds41Facts

	q38 := config.profiles[qwenProfile]
	glm53Flash := config.profiles[glmFlashProfile]

	negControls := []struct {
		name    string
		profile ModelProfile
		topo    Topology
		opts    LaunchOptions
	}{
		{"1. Qwen3-32B on 1x24GB 4090", qwen32B, r4090, LaunchOptions{TPSize: intPtr(1)}},
		{"2. Qwen3-32B on 1x32GB 5090", qwen32B, r5090, LaunchOptions{TPSize: intPtr(1)}},
		{"3. Llama-3.1-70B on 1x96GB PRO 6000", llama70B, pro6k1, LaunchOptions{TPSize: intPtr(1)}},
		{"4. Llama-3.1-70B on 1x128GB Spark GB10", llama70B, spark1, LaunchOptions{TPSize: intPtr(1)}},
		{"5. Qwen3.8-Flash-Next NO PLE offload on 1x96GB PRO 6000", q38, pro6k1, LaunchOptions{TPSize: intPtr(1), PLECPUOffload: boolPtr(false)}},
		{"6. DeepSeek-V4.1-Flash non-pooled vLLM on 2x96GB PRO 6000", ds41Copy, pro6k2, LaunchOptions{TPSize: intPtr(2)}},
		{"7. DeepSeek-V3 on 2x96GB PRO 6000", dsv3, pro6k2, LaunchOptions{TPSize: intPtr(2)}},
		{"8. GLM-5.3-Flash-NVFP4 TP2 on 2x96GB PRO 6000 @ default util", glm53Flash, pro6k2, LaunchOptions{TPSize: intPtr(2)}},
	}

	for _, tc := range negControls {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := PlanFit(tc.profile, tc.topo, tc.opts)
			if err != nil {
				t.Fatalf("PlanFit returned unexpected error: %v", err)
			}
			if plan.Fits {
				t.Fatalf("OOM false positive! Expected fits=false, got plan=%+v", plan)
			}
			if !plan.EstimateIsAdvisory || plan.Confidence != "advisory_vllm" {
				t.Fatalf("expected advisory_vllm metadata, got advisory=%v conf=%q", plan.EstimateIsAdvisory, plan.Confidence)
			}
			if len(plan.Reasons) == 0 {
				t.Fatalf("expected non-empty reasons for non-fitting plan")
			}
		})
	}

	// Positive control: Qwen3.8-Flash-Next WITH PLE offload on 1x 96GB PRO 6000 MUST FIT
	// and honor explicit kv_cache_memory_bytes from lil.yaml TP=1 override!
	posPlan, err := PlanFit(q38, pro6k1, LaunchOptions{TPSize: intPtr(1)})
	if err != nil {
		t.Fatalf("Qwen3.8 positive control error: %v", err)
	}
	if !posPlan.Fits {
		t.Fatalf("Qwen3.8 TP=1 with PLE offload should fit on 1x96GB PRO 6000; reasons=%v", posPlan.Reasons)
	}
	if posPlan.Deployments[0].KVCacheAllocation != "explicit" {
		t.Fatalf("expected explicit KV allocation from lil.yaml TP=1 override, got %q", posPlan.Deployments[0].KVCacheAllocation)
	}
	if posPlan.Deployments[0].EstimatedSafeKVBytesPerRank != 1610612736 {
		t.Fatalf("expected explicit kv_cache_memory_bytes 1610612736, got %d", posPlan.Deployments[0].EstimatedSafeKVBytesPerRank)
	}
	if posPlan.Deployments[0].ActivationSafetyPadBytes != 0 {
		t.Fatalf("expected 0 activation pad when kv_cache_memory_bytes is explicit, got %d", posPlan.Deployments[0].ActivationSafetyPadBytes)
	}
	if len(posPlan.ContextAtConcurrency) != 3 || posPlan.ContextAtConcurrency[0].Concurrency != 1 ||
		posPlan.ContextAtConcurrency[1].Concurrency != 4 || posPlan.ContextAtConcurrency[2].Concurrency != 8 {
		t.Fatalf("expected C=1,4,8 context estimates, got %+v", posPlan.ContextAtConcurrency)
	}
}

func TestUnifiedMemoryGrantsZeroHostRAMOffloadCredit(t *testing.T) {
	config := loadTestConfig(t)
	q38 := config.profiles[qwenProfile]

	// 1x Spark GB10 (108 GiB usable unified pool): Qwen3.8 is ~98.6 GiB total.
	// Even with --ple-cpu-offload, unified memory MUST grant ZERO host-RAM offload credit,
	// so TP=1 MUST NOT FIT!
	spark1 := makeTestTopology("spark-1x", 1, 108.0, 128.0, 0.90, true)
	plan1, err := PlanFit(q38, spark1, LaunchOptions{TPSize: intPtr(1), PLECPUOffload: boolPtr(true)})
	if err != nil {
		t.Fatal(err)
	}
	if !plan1.UnifiedMemory {
		t.Fatal("expected UnifiedMemory=true")
	}
	if plan1.Deployments[0].MappedHostWeightBytes != 0 {
		t.Fatalf("unified memory must grant ZERO host-RAM offload credit, got %d bytes", plan1.Deployments[0].MappedHostWeightBytes)
	}
	if plan1.Fits {
		t.Fatalf("Qwen3.8 TP=1 must not fit on 1x 108 GiB unified Spark GB10")
	}

	// 2x Spark GB10 (from testdata spark.yaml): TP=2 fits cleanly even with 0 host-RAM credit.
	plan2, err := PlanFit(q38, config.spark, LaunchOptions{TPSize: intPtr(2)})
	if err != nil {
		t.Fatal(err)
	}
	if !plan2.UnifiedMemory || !plan2.Fits {
		t.Fatalf("Qwen3.8 TP=2 should fit on 2x Spark GB10; unified=%v fits=%v reasons=%v",
			plan2.UnifiedMemory, plan2.Fits, plan2.Reasons)
	}
	if plan2.Deployments[0].MappedHostWeightBytes != 0 {
		t.Fatalf("expected 0 mapped-host credit on Spark, got %d", plan2.Deployments[0].MappedHostWeightBytes)
	}
}

func TestActivationSafetyPadAppliesOnAutoKVForLargeMultimodalMoE(t *testing.T) {
	config := loadTestConfig(t)
	q38 := config.profiles[qwenProfile]
	pro6k2 := makeTestTopology("pro6000-2x", 2, 95.59, 122.0, 0.95, false)

	// TP=2 uses auto KV -> multimodal + 512E MoE + MTP safety pad MUST be > 4 GiB.
	planAuto, err := PlanFit(q38, pro6k2, LaunchOptions{TPSize: intPtr(2), KVCacheMemoryBytes: strPtr("auto")})
	if err != nil {
		t.Fatal(err)
	}
	padGiB := gib(planAuto.Deployments[0].ActivationSafetyPadBytes)
	if padGiB < 4.0 || padGiB > 6.5 {
		t.Fatalf("expected 4-6.5 GiB activation safety pad for Qwen3.8 auto KV, got %.2f GiB", padGiB)
	}

	// Explicit KV disables extra pad and clamps KV budget.
	planExplicit, err := PlanFit(q38, pro6k2, LaunchOptions{TPSize: intPtr(2), KVCacheMemoryBytes: strPtr("4G")})
	if err != nil {
		t.Fatal(err)
	}
	if planExplicit.Deployments[0].ActivationSafetyPadBytes != 0 {
		t.Fatalf("expected 0 pad with explicit KV, got %d", planExplicit.Deployments[0].ActivationSafetyPadBytes)
	}
	if planExplicit.Deployments[0].EstimatedSafeKVBytesPerRank != 4*testGiB {
		t.Fatalf("expected 4 GiB explicit KV, got %d", planExplicit.Deployments[0].EstimatedSafeKVBytesPerRank)
	}
}

func TestTopologyHostRAMAndDiskBackwardCompatibility(t *testing.T) {
	yamlWithHostFields := `
schema_version: 1
kind: local
name: workstation-test
host: 0.0.0.0
port: 8000
gpu_memory_utilization: 0.95
default_tp: fit
device_memory_bytes: 102641958912
host_ram_bytes: 130996502528
host_ram_free_bytes: 96636764160
cache_disk_path: /data/hf-cache
cache_disk_free_bytes: 1099511627776
unified_memory: false
repo_root: /tmp/vllm
python: /tmp/vllm/.venv/bin/python
b12x_root: /tmp/b12x
cuda_home: /usr/local/cuda
cute_dsl_arch: sm_120a
device_pools:
  - [0, 1]
environment: {}
`
	topo, err := LoadTopology([]byte(yamlWithHostFields), "workstation.yaml", "/tmp")
	if err != nil {
		t.Fatalf("LoadTopology failed: %v", err)
	}
	if topo.HostRAMBytes() != 130996502528 || topo.HostRAMFreeBytes() != 96636764160 ||
		topo.CacheDiskPath() != "/data/hf-cache" || topo.CacheDiskFreeBytes() != 1099511627776 ||
		topo.IsUnifiedMemory() {
		t.Fatalf("unexpected topology host fields: %+v", topo.Local)
	}
	marshaled, err := MarshalTopology(topo)
	if err != nil {
		t.Fatalf("MarshalTopology failed: %v", err)
	}
	reloaded, err := LoadTopology(marshaled, "reloaded.yaml", "/tmp")
	if err != nil {
		t.Fatalf("reloaded LoadTopology failed: %v", err)
	}
	if reloaded.HostRAMBytes() != topo.HostRAMBytes() || reloaded.CacheDiskPath() != topo.CacheDiskPath() {
		t.Fatalf("round-trip mismatch: %+v vs %+v", reloaded.Local, topo.Local)
	}

	// Host RAM too small for 26.82 GiB PLE offload (>70% of 32 GiB) must fail cleanly.
	config := loadTestConfig(t)
	tightRAM := makeTestTopology("tight-ram", 1, 95.59, 32.0, 0.95, false)
	plan, err := PlanFit(config.profiles[qwenProfile], tightRAM, LaunchOptions{TPSize: intPtr(1), PLECPUOffload: boolPtr(true)})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Fits {
		t.Fatalf("expected PLE offload >70%% of 32 GiB host RAM to fail fit")
	}
}

func TestParseByteSize(t *testing.T) {
	cases := []struct {
		in   string
		want int64
	}{
		{"1610612736", 1610612736},
		{"2G", 2 * testGiB},
		{"1.5GiB", int64(1.5 * float64(testGiB))},
		{"512M", 512 * testMiB},
		{"64KiB", 64 * 1024},
	}
	for _, tc := range cases {
		got, err := ParseByteSize(tc.in)
		if err != nil || got != tc.want {
			t.Errorf("ParseByteSize(%q) = (%d, %v), want (%d, nil)", tc.in, got, err, tc.want)
		}
	}
	for _, bad := range []string{"", "-10", "abc", "2X"} {
		if _, err := ParseByteSize(bad); err == nil {
			t.Errorf("ParseByteSize(%q): expected error", bad)
		}
	}
}
