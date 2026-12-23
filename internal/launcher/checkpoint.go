// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the lil project

package launcher

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var layerExperts = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.mlp\.experts(?:$|\.)`)

type MTPMoEBackendDecision struct {
	Quantization string
	Backend      string
	Evidence     []string
}

func MTPMoEBackendFromQuantization(quantization, evidence string) (MTPMoEBackendDecision, error) {
	backend, ok := map[string]string{
		"nvfp4": "b12x",
		"mxfp4": "b12x",
		"mxfp8": "humming",
		"bf16":  "b12x",
	}[quantization]
	if !ok {
		return MTPMoEBackendDecision{Quantization: quantization, Evidence: []string{evidence}},
			fmt.Errorf("no default MTP MoE backend for quantization %q; declare speculators.mtp.moe_backend", quantization)
	}
	return MTPMoEBackendDecision{quantization, backend, []string{evidence}}, nil
}

type CheckpointMemory struct {
	TotalBytes      int64
	MappedHostBytes int64
	Source          string
}

func resolveExistingPath(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		return filepath.Clean(path)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	return abs
}

func isFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func safetensorsHeader(path string) (map[string]any, error) {
	source, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("cannot inspect %s: %w", path, err)
	}
	defer source.Close()
	var headerSize uint64
	if err := binary.Read(source, binary.LittleEndian, &headerSize); err != nil {
		return nil, fmt.Errorf("cannot inspect %s: %w", path, err)
	}
	if headerSize > 1<<30 {
		return nil, fmt.Errorf("cannot inspect %s: implausible header size %d", path, headerSize)
	}
	headerBytes := make([]byte, headerSize)
	if _, err := io.ReadFull(source, headerBytes); err != nil {
		return nil, fmt.Errorf("cannot inspect %s: %w", path, err)
	}
	var header map[string]any
	if err := json.Unmarshal(headerBytes, &header); err != nil {
		return nil, fmt.Errorf("cannot inspect %s: %w", path, err)
	}
	return header, nil
}

func tensorBytes(entry any, context string) (int64, error) {
	metadata, ok := entry.(map[string]any)
	if !ok {
		return 0, fmt.Errorf("%s has invalid tensor metadata", context)
	}
	offsets, ok := metadata["data_offsets"].([]any)
	if !ok || len(offsets) != 2 {
		return 0, fmt.Errorf("%s has invalid data offsets", context)
	}
	start, startOK := jsonInteger(offsets[0])
	end, endOK := jsonInteger(offsets[1])
	if !startOK || !endOK || start < 0 || end < start {
		return 0, fmt.Errorf("%s has invalid data offsets", context)
	}
	return end - start, nil
}

func jsonInteger(value any) (int64, bool) {
	switch number := value.(type) {
	case float64:
		integer := int64(number)
		return integer, float64(integer) == number
	case int64:
		return number, true
	case int:
		return int64(number), true
	case json.Number:
		value, err := number.Int64()
		return value, err == nil
	default:
		return 0, false
	}
}

func CheckpointMemoryInfo(modelPath string, pleMappedHost bool) (*CheckpointMemory, error) {
	indexPath := filepath.Join(modelPath, "model.safetensors.index.json")
	if !isFile(indexPath) {
		shards, _ := filepath.Glob(filepath.Join(modelPath, "*.safetensors"))
		if len(shards) == 0 {
			return nil, nil
		}
		var total int64
		for _, shard := range shards {
			info, err := os.Stat(shard)
			if err != nil {
				return nil, fmt.Errorf("cannot inspect %s: %w", shard, err)
			}
			total += info.Size()
		}
		return &CheckpointMemory{total, 0, "safetensors file sizes"}, nil
	}
	var index map[string]any
	data, err := os.ReadFile(indexPath)
	if err != nil || json.Unmarshal(data, &index) != nil {
		return nil, fmt.Errorf("cannot inspect %s", indexPath)
	}
	metadata, _ := index["metadata"].(map[string]any)
	var total int64
	if value, ok := metadata["total_size"]; ok {
		switch typed := value.(type) {
		case float64:
			total = int64(typed)
		case string:
			total, _ = strconv.ParseInt(typed, 10, 64)
		}
	}
	if total <= 0 {
		return nil, nil
	}
	var mappedHost int64
	if pleMappedHost {
		weightMap, ok := index["weight_map"].(map[string]any)
		if !ok {
			return nil, fmt.Errorf("%s.weight_map must be a mapping", indexPath)
		}
		targets := map[string][]string{}
		for tensor, rawShard := range weightMap {
			shard, ok := rawShard.(string)
			if ok && strings.Contains(tensor, ".ple.ple_embedding.ngram_embedding.") {
				targets[shard] = append(targets[shard], tensor)
			}
		}
		for shard, tensors := range targets {
			path := filepath.Join(modelPath, shard)
			header, err := safetensorsHeader(path)
			if err != nil {
				return nil, err
			}
			for _, tensor := range tensors {
				bytes, err := tensorBytes(header[tensor], path+":"+tensor)
				if err != nil {
					return nil, err
				}
				mappedHost += bytes
			}
		}
	}
	return &CheckpointMemory{total, mappedHost, indexPath}, nil
}

func loadConfig(modelPath string) (map[string]any, error) {
	path := filepath.Join(modelPath, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot inspect %s: %w", path, err)
	}
	return ParseCheckpointConfig(data, path)
}

// ParseCheckpointConfig decodes a checkpoint config.json document.
func ParseCheckpointConfig(data []byte, label string) (map[string]any, error) {
	var config map[string]any
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("cannot parse %s: %w", label, err)
	}
	return config, nil
}

func modelConfig(config map[string]any) map[string]any {
	if text, ok := config["text_config"].(map[string]any); ok {
		return text
	}
	return config
}

// FactsFromConfig derives checkpoint facts from a parsed config.json and a
// stored weight size measured elsewhere.
func FactsFromConfig(config map[string]any, weightBytes int64, weightBytesSource, source string) (*CheckpointFacts, error) {
	rawArchitectures, ok := config["architectures"].([]any)
	if !ok || len(rawArchitectures) == 0 {
		return nil, fmt.Errorf("%s: config.json does not list architectures", source)
	}
	architectures := make([]string, 0, len(rawArchitectures))
	for _, raw := range rawArchitectures {
		value, ok := raw.(string)
		if !ok || value == "" {
			return nil, fmt.Errorf("%s: config.json architectures must be strings", source)
		}
		architectures = append(architectures, value)
	}
	heads, ok := jsonInteger(modelConfig(config)["num_attention_heads"])
	if !ok || heads <= 0 {
		return nil, fmt.Errorf("%s: config.json does not declare num_attention_heads", source)
	}
	if weightBytes <= 0 {
		return nil, fmt.Errorf("%s: stored weight size is unknown", source)
	}
	return &CheckpointFacts{
		Source: source, Architectures: architectures, AttentionHeads: int(heads),
		WeightBytes: weightBytes, WeightBytesSource: weightBytesSource, Config: config,
		KVGeometry: ExtractKVGeometry(config),
	}, nil
}

func configIntOr(mapping map[string]any, key string, fallback int) int {
	if value, ok := jsonInteger(mapping[key]); ok {
		return int(value)
	}
	return fallback
}

func configInt64Or(mapping map[string]any, key string, fallback int64) int64 {
	if value, ok := jsonInteger(mapping[key]); ok {
		return value
	}
	return fallback
}

func configStringOr(mapping map[string]any, key, fallback string) string {
	if value, ok := mapping[key].(string); ok && value != "" {
		return value
	}
	return fallback
}

func configBoolOr(mapping map[string]any, key string, fallback bool) bool {
	if value, ok := mapping[key].(bool); ok {
		return value
	}
	return fallback
}

func configIntSlice(value any) []int {
	raw, ok := value.([]any)
	if !ok {
		return nil
	}
	out := make([]int, 0, len(raw))
	for _, item := range raw {
		if n, ok := jsonInteger(item); ok {
			out = append(out, int(n))
		}
	}
	return out
}

func configInt64Slice(value any) []int64 {
	raw, ok := value.([]any)
	if !ok {
		return nil
	}
	out := make([]int64, 0, len(raw))
	for _, item := range raw {
		if n, ok := jsonInteger(item); ok {
			out = append(out, n)
		}
	}
	return out
}

func configStringSlice(value any) []string {
	raw, ok := value.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if s, ok := item.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

func hasKey(mapping map[string]any, key string) bool {
	if mapping == nil {
		return false
	}
	value, ok := mapping[key]
	return ok && value != nil
}

func countExperts(tc, root map[string]any) int {
	for _, key := range []string{"num_experts", "n_routed_experts", "num_local_experts"} {
		if n := configIntOr(tc, key, 0); n > 0 {
			return n
		}
		if n := configIntOr(root, key, 0); n > 0 {
			return n
		}
	}
	return 0
}

func hasVisionConfig(tc, root map[string]any) bool {
	if hasKey(root, "vision_config") || hasKey(tc, "vision_config") {
		return true
	}
	for _, raw := range configStringSlice(root["architectures"]) {
		lower := strings.ToLower(raw)
		if strings.Contains(lower, "conditionalgeneration") || strings.Contains(lower, "vision") || strings.Contains(lower, "vl") {
			return true
		}
	}
	return false
}

func isSlidingLayerType(layerType string) bool {
	return layerType == "sliding_attention" || layerType == "sliding_window" || layerType == "local_attention"
}

func isFullLayerType(layerType string) bool {
	return layerType == "full_attention" || layerType == "global_attention"
}

func hasSlidingLayerType(layerTypes []string) bool {
	for _, lt := range layerTypes {
		if isSlidingLayerType(lt) {
			return true
		}
	}
	return false
}

func hasLinearLayerType(layerTypes []string) bool {
	for _, lt := range layerTypes {
		if strings.Contains(lt, "linear") {
			return true
		}
	}
	return false
}

// ExtractKVGeometry parses attention, KV-cache, recurrent/SWA state, and
// config-derived offloadable table geometry strictly from checkpoint config.json.
func ExtractKVGeometry(config map[string]any) *KVGeometry {
	if config == nil {
		return nil
	}
	tc := modelConfig(config)
	modelType := configStringOr(tc, "model_type", configStringOr(config, "model_type", "unknown"))
	numLayers := configIntOr(tc, "num_hidden_layers", 0)
	qHeads := configIntOr(tc, "num_attention_heads", 0)
	kvHeads := configIntOr(tc, "num_key_value_heads", qHeads)
	if kvHeads <= 0 {
		kvHeads = qHeads
	}
	hiddenSize := configIntOr(tc, "hidden_size", 0)
	headDim := configIntOr(tc, "head_dim", 0)
	if headDim <= 0 && qHeads > 0 && hiddenSize > 0 {
		headDim = hiddenSize / qHeads
	}
	maxPos := configIntOr(tc, "max_position_embeddings", 0)
	numExperts := countExperts(tc, config)
	hasVision := hasVisionConfig(tc, config)

	g := &KVGeometry{
		ModelType:             modelType,
		Mechanism:             "GQA",
		NumHiddenLayers:       numLayers,
		NumAttentionHeads:     qHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		HiddenSize:            hiddenSize,
		MaxPositionEmbeddings: maxPos,
		KVHeadsShardable:      true,
		NumExperts:            numExperts,
		HasVision:             hasVision,
	}

	// 1. DeepSeek-V4.1-Flash / DeepSeek-V4 (shared/compressed KV + indexer + SWA + Engram)
	if modelType == "deepseek_v41_text" || hasKey(tc, "kv_source_layer_ids") ||
		modelType == "deepseek_v4" || hasKey(tc, "compress_ratios") {
		g.Mechanism = "Shared-MLA/MQA + Indexer + SWA"
		g.KVHeadsShardable = false
		kvSrc := configIntSlice(tc["kv_source_layer_ids"])
		compress := configIntSlice(tc["compress_ratios"])
		indexHD := configIntOr(tc, "index_head_dim", 128)
		qkRope := configIntOr(tc, "qk_rope_head_dim", 64)
		g.SlidingWindow = configIntOr(tc, "sliding_window", 128)
		g.MTPLayers = configIntOr(tc, "num_nextn_predict_layers", 0)

		var effLayers float64
		if len(kvSrc) > 0 {
			g.FullKVLayers = len(kvSrc)
			g.SWAKVLayers = max(0, numLayers-len(kvSrc))
			for _, lid := range kvSrc {
				ratio := 1
				if lid >= 0 && lid < len(compress) && compress[lid] > 0 {
					ratio = compress[lid]
				}
				effLayers += 1.0 / float64(ratio)
			}
			g.Notes = append(g.Notes, fmt.Sprintf("%d shared KV source layers, eff_layers=%.2f after compress_ratios", len(kvSrc), effLayers))
		} else {
			for i := 0; i < numLayers && i < len(compress); i++ {
				if compress[i] > 0 {
					effLayers += 1.0 / float64(compress[i])
					g.FullKVLayers++
				}
			}
			g.SWAKVLayers = max(0, numLayers-g.FullKVLayers)
			g.Notes = append(g.Notes, fmt.Sprintf("%d compressed KV layers, eff_layers=%.2f after compress_ratios", g.FullKVLayers, effLayers))
		}

		// Native block-16 NVFP4 latent (0.5B + 1/16B scale) + FP4 indexer (0.5B + 4B scale)
		nativeLatent := float64(headDim)*0.5 + float64(headDim)/16.0
		nativeIndex := float64(indexHD)*0.5 + 4.0
		nativeBPT := effLayers * (nativeLatent + nativeIndex)
		g.KVBytesPerTokenNative = &nativeBPT
		g.NativeKVLabel = "NVFP4-latent+FP4-index (native)"
		g.KVBytesPerTokenFP8TP1 = effLayers * (float64(headDim+qkRope)*1.0 + float64(indexHD)*1.0)
		g.KVBytesPerTokenBF16TP1 = effLayers * (float64(headDim+qkRope)*2.0 + float64(indexHD)*1.0)

		// Config-only Engram table sizing (no 7+ MB safetensors index fetch required)
		var engramRows int64
		for _, rows := range configInt64Slice(tc["engram_num_embeddings"]) {
			engramRows += rows
		}
		if engramRows > 0 {
			engramHD := configInt64Or(tc, "engram_head_dim", 256)
			engramWeights := engramRows * engramHD // FP8 weights (1 B/elem)
			engramScales := engramWeights / 32     // UE8M0 block-32 scales
			g.State.OffloadableTableBytes = engramWeights + engramScales
			g.State.OffloadableScaleBytes = engramScales
			g.State.OffloadableToDisk = true
			g.State.OffloadableTableLabel = "Engram (disk weights + RAM scales)"
			g.Notes = append(g.Notes, fmt.Sprintf("Engram from config: %.2f GiB weights + %.2f GiB scales", gib(engramWeights), gib(engramScales)))
		}
		return g
	}

	// 2. GLM-5.3-Flash / GLM-5.3 (MLA + DSA Indexer + optional KDA Linear Attention)
	kvLora := configIntOr(tc, "kv_lora_rank", 0)
	if modelType == "glm5_next_text" || modelType == "glm_moe_dsa" || (kvLora > 0 && hasKey(tc, "index_head_dim")) {
		qkRope := configIntOr(tc, "qk_rope_head_dim", 0)
		indexHD := configIntOr(tc, "index_head_dim", 128)
		layerTypes := configStringSlice(tc["layer_types"])
		indexerTypes := configStringSlice(tc["indexer_types"])
		mtpLayers := configIntOr(tc, "num_nextn_predict_layers", 0)

		attnLayers, linLayers := numLayers, 0
		if len(layerTypes) > 0 {
			attnLayers, linLayers = 0, 0
			for _, lt := range layerTypes {
				if strings.Contains(lt, "linear") {
					linLayers++
				} else {
					attnLayers++
				}
			}
		}

		fullIdxLayers := attnLayers
		if len(indexerTypes) > 0 {
			fullIdxLayers = 0
			for i, it := range indexerTypes {
				if it == "full" && (len(layerTypes) == 0 || (i < len(layerTypes) && !strings.Contains(layerTypes[i], "linear"))) {
					fullIdxLayers++
				}
			}
		}

		g.FullKVLayers = attnLayers + mtpLayers
		g.MTPLayers = mtpLayers
		g.LinearOrSSMLayers = linLayers
		g.KVHeadsShardable = false
		g.Mechanism = "MLA + DSA-Indexer"
		if linLayers > 0 {
			g.Mechanism += " + KDA-Linear"
		}

		g.KVBytesPerTokenBF16TP1 = float64(attnLayers+mtpLayers)*float64(kvLora+qkRope)*2.0 + float64(fullIdxLayers)*float64(indexHD+4)
		g.KVBytesPerTokenFP8TP1 = float64(attnLayers+mtpLayers)*(float64(kvLora)+float64(kvLora)/32.0+float64(qkRope)*2.0) + float64(fullIdxLayers)*float64(indexHD+4)

		if linLayers > 0 {
			lHeads := configInt64Or(tc, "linear_num_heads", 64)
			lHD := configInt64Or(tc, "linear_head_dim", 128)
			convK := configInt64Or(tc, "linear_conv_kernel_dim", 4)
			ssmBytes := int64(linLayers) * lHeads * lHD * lHD * 4
			convBytes := int64(linLayers) * (3 * lHeads * lHD) * max(int64(0), convK-1) * 2
			g.State.RecurrentStateBytesPerSeqTP1 = ssmBytes + convBytes
			g.State.RecurrentStateShardable = true
		}
		g.Notes = append(g.Notes, fmt.Sprintf("attn=%d+mtp=%d, full_idx=%d, linear=%d", attnLayers, mtpLayers, fullIdxLayers, linLayers))
		return g
	}

	// 3. Standard MLA (DeepSeek-V3 / DeepSeek-R1 / DeepSeek-V2)
	if kvLora > 0 {
		qkRope := configIntOr(tc, "qk_rope_head_dim", 64)
		mtpLayers := configIntOr(tc, "num_nextn_predict_layers", 0)
		g.Mechanism = "MLA"
		g.KVHeadsShardable = false
		g.FullKVLayers = numLayers + mtpLayers
		g.MTPLayers = mtpLayers
		g.KVBytesPerTokenBF16TP1 = float64(g.FullKVLayers) * float64(kvLora+qkRope) * 2.0
		g.KVBytesPerTokenFP8TP1 = float64(g.FullKVLayers) * (float64(kvLora) + float64(qkRope)*2.0)
		g.Notes = append(g.Notes, fmt.Sprintf("MLA latent=%d + rope=%d, layers=%d+mtp=%d", kvLora, qkRope, numLayers, mtpLayers))
		return g
	}

	layerTypes := configStringSlice(tc["layer_types"])
	slidingWindowPattern := configIntOr(tc, "sliding_window_pattern", 0)

	// 4. SWA + Global Hybrid (Gemma-4 / Gemma-3 / Muse Glimmer)
	if modelType == "gemma4_text" || modelType == "gemma3_text" ||
		modelType == "muse_glimmer" || modelType == "muse_spark" ||
		hasSlidingLayerType(layerTypes) || slidingWindowPattern > 1 {
		var nFull, nSWA int
		if len(layerTypes) > 0 {
			for _, lt := range layerTypes {
				switch {
				case isFullLayerType(lt):
					nFull++
				case isSlidingLayerType(lt):
					nSWA++
				}
			}
		} else if slidingWindowPattern > 1 {
			nFull = numLayers / slidingWindowPattern
			nSWA = numLayers - nFull
		} else {
			nFull = numLayers
		}
		nShared := configIntOr(tc, "num_kv_shared_layers", 0)
		mtpLayers := configIntOr(tc, "mtp_num_hidden_layers", configIntOr(tc, "num_nextn_predict_layers", 0))
		g.FullKVLayers = nFull + mtpLayers
		g.MTPLayers = mtpLayers
		g.SWAKVLayers = max(0, nSWA-nShared)
		g.SlidingWindow = configIntOr(tc, "sliding_window", 1024)

		gKVH := configIntOr(tc, "num_global_key_value_heads", kvHeads)
		if gKVH <= 0 {
			gKVH = kvHeads
		}
		gHD := configIntOr(tc, "global_head_dim", headDim)
		if gHD <= 0 {
			gHD = headDim
		}
		kEqV := configBoolOr(tc, "attention_k_eq_v", false)
		kvMult := 2
		kvLabel := "K,V"
		if kEqV {
			kvMult = 1
			kvLabel = "K=V"
		}

		g.Mechanism = fmt.Sprintf("SWA(W=%d) + Global(%s)", g.SlidingWindow, kvLabel)
		g.NumKeyValueHeads = gKVH
		g.KVHeadsShardable = true
		g.KVBytesPerTokenBF16TP1 = float64(g.FullKVLayers*kvMult*gKVH*gHD) * 2.0
		g.KVBytesPerTokenFP8TP1 = float64(g.FullKVLayers*kvMult*gKVH*gHD) * 1.0

		g.State.SWAKVHeads = kvHeads
		g.State.SWAHeadsShardable = true
		g.State.SWABytesPerTokenBF16TP1 = float64(g.SWAKVLayers*2*kvHeads*headDim) * 2.0
		g.State.SWABytesPerTokenFP8TP1 = float64(g.SWAKVLayers*2*kvHeads*headDim) * 1.0
		g.Notes = append(g.Notes, fmt.Sprintf("global=%dL (kvh=%d, hd=%d, k_eq_v=%v); swa=%dL (kvh=%d, hd=%d, W=%d)",
			g.FullKVLayers, gKVH, gHD, kEqV, g.SWAKVLayers, kvHeads, headDim, g.SlidingWindow))
		return g
	}

	// 5. Hybrid Gated DeltaNet + Full GQA (+ optional PLE) (Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4)
	if hasLinearLayerType(layerTypes) {
		var nFull, nLin int
		for _, lt := range layerTypes {
			if strings.Contains(lt, "linear") {
				nLin++
			} else if isFullLayerType(lt) {
				nFull++
			}
		}
		mtpLayers := configIntOr(tc, "mtp_num_hidden_layers", configIntOr(tc, "num_nextn_predict_layers", 0))
		g.FullKVLayers = nFull + mtpLayers
		g.MTPLayers = mtpLayers
		g.LinearOrSSMLayers = nLin
		g.Mechanism = "Gated-DeltaNet + Full-GQA"
		g.KVHeadsShardable = true
		g.KVBytesPerTokenBF16TP1 = float64(g.FullKVLayers*2*kvHeads*headDim) * 2.0
		g.KVBytesPerTokenFP8TP1 = float64(g.FullKVLayers*2*kvHeads*headDim) * 1.0

		lkH := configInt64Or(tc, "linear_num_key_heads", 16)
		lvH := configInt64Or(tc, "linear_num_value_heads", 32)
		lkD := configInt64Or(tc, "linear_key_head_dim", 128)
		lvD := configInt64Or(tc, "linear_value_head_dim", 128)
		convK := configInt64Or(tc, "linear_conv_kernel_dim", 4)
		ssmDT := int64(4)
		if dt := configStringOr(tc, "mamba_ssm_dtype", "float32"); dt != "float32" {
			ssmDT = 2
		}
		ssmBytes := int64(nLin) * lvH * lkD * lvD * ssmDT
		convDim := lkH*lkD*2 + lvH*lvD
		convBytes := int64(nLin) * convDim * max(int64(0), convK-1) * 2
		g.State.RecurrentStateBytesPerSeqTP1 = ssmBytes + convBytes
		g.State.RecurrentStateShardable = true

		// Optional PLE n-gram table offload from config.json
		pleLayers := configIntSlice(tc["ple_layer_ids"])
		ngramVocab := configInt64Or(tc, "ngram_vocab_size_base", 0)
		pleDim := configInt64Or(tc, "ple_embed_dim", 0)
		pleDType := configStringOr(tc, "ple_embedding_dtype", "nvfp4")
		if len(pleLayers) > 0 && ngramVocab > 0 && pleDim > 0 {
			bpe := 2.0
			switch {
			case pleDType == "nvfp4":
				bpe = 0.5625
			case strings.Contains(pleDType, "fp8"):
				bpe = 1.03125
			}
			pleBytes := int64(float64(int64(len(pleLayers))*ngramVocab*pleDim) * bpe)
			g.State.OffloadableTableBytes = pleBytes
			g.State.OffloadableToDisk = false
			g.State.OffloadableTableLabel = fmt.Sprintf("PLE n-gram (%s, CPU pinned RAM)", pleDType)
			g.Mechanism += " + PLE"
			g.Notes = append(g.Notes, fmt.Sprintf("PLE from config: %.2f GiB (%dL x %d x %d @ %s)", gib(pleBytes), len(pleLayers), ngramVocab, pleDim, pleDType))
		}
		g.Notes = append(g.Notes, fmt.Sprintf("full=%d+mtp=%d (kvh=%d, hd=%d); GDN=%dL", nFull, mtpLayers, kvHeads, headDim, nLin))
		return g
	}

	// 6. Nemotron-H (Mamba2 + GQA + MoE hybrid via hybrid_override_pattern)
	if modelType == "nemotron_h" || hasKey(tc, "hybrid_override_pattern") {
		pat := configStringOr(tc, "hybrid_override_pattern", "")
		nMamba := strings.Count(pat, "M")
		nAttn := strings.Count(pat, "*")
		nMoE := strings.Count(pat, "E")
		g.FullKVLayers = nAttn
		g.LinearOrSSMLayers = nMamba
		g.Mechanism = "Mamba2 + GQA + MoE"
		g.KVHeadsShardable = true
		g.KVBytesPerTokenBF16TP1 = float64(nAttn*2*kvHeads*headDim) * 2.0
		g.KVBytesPerTokenFP8TP1 = float64(nAttn*2*kvHeads*headDim) * 1.0

		mHeads := configInt64Or(tc, "mamba_num_heads", 64)
		mHD := configInt64Or(tc, "mamba_head_dim", 64)
		dState := configInt64Or(tc, "ssm_state_size", 128)
		nGroups := configInt64Or(tc, "n_groups", 8)
		convK := configInt64Or(tc, "conv_kernel", 4)
		ssmDT := int64(4)
		if dt := configStringOr(tc, "mamba_ssm_cache_dtype", "float32"); dt != "float32" {
			ssmDT = 2
		}
		ssmBytes := int64(nMamba) * mHeads * mHD * dState * ssmDT
		convDim := mHeads*mHD + 2*nGroups*dState
		convBytes := int64(nMamba) * convDim * max(int64(0), convK-1) * 2
		g.State.RecurrentStateBytesPerSeqTP1 = ssmBytes + convBytes
		g.State.RecurrentStateShardable = true
		g.Notes = append(g.Notes, fmt.Sprintf("pattern: %d Mamba2 + %d Attn + %d MoE", nMamba, nAttn, nMoE))
		return g
	}

	// 7. Pure Sliding-Window Attention (e.g., Mistral-7B-v0.1 with sliding_window < max_position_embeddings)
	if sw := configIntOr(tc, "sliding_window", 0); sw > 0 && (maxPos == 0 || sw < maxPos) {
		g.Mechanism = fmt.Sprintf("SWA(W=%d) GQA", sw)
		g.FullKVLayers = 0
		g.SWAKVLayers = numLayers
		g.SlidingWindow = sw
		g.KVHeadsShardable = true
		g.State.SWAKVHeads = kvHeads
		g.State.SWAHeadsShardable = true
		g.State.SWABytesPerTokenBF16TP1 = float64(numLayers*2*kvHeads*headDim) * 2.0
		g.State.SWABytesPerTokenFP8TP1 = float64(numLayers*2*kvHeads*headDim) * 1.0
		g.Notes = append(g.Notes, fmt.Sprintf("%dL SWA GQA (q=%d, kv=%d, hd=%d, W=%d)", numLayers, qHeads, kvHeads, headDim, sw))
		return g
	}

	// 8. Standard Dense / MoE GQA (Llama, Qwen3, Mistral v0.2+/Small, Mixtral)
	g.FullKVLayers = numLayers
	g.KVHeadsShardable = true
	if numExperts > 0 {
		g.Mechanism = "MoE + GQA"
	} else {
		g.Mechanism = "Dense GQA"
	}
	g.KVBytesPerTokenBF16TP1 = float64(numLayers*2*kvHeads*headDim) * 2.0
	g.KVBytesPerTokenFP8TP1 = float64(numLayers*2*kvHeads*headDim) * 1.0
	g.Notes = append(g.Notes, fmt.Sprintf("%dL %s (q=%d, kv=%d, hd=%d)", numLayers, g.Mechanism, qHeads, kvHeads, headDim))
	return g
}

// LoadCheckpointFacts reads facts from a checkpoint directory. A directory
// holding only config.json and a safetensors index is accepted, which lets a
// metadata-only mirror of a repository stand in for the checkpoint.
func LoadCheckpointFacts(modelPath string) (*CheckpointFacts, error) {
	config, err := loadConfig(modelPath)
	if err != nil {
		return nil, err
	}
	memory, err := CheckpointMemoryInfo(modelPath, false)
	if err != nil {
		return nil, err
	}
	if memory == nil {
		return nil, fmt.Errorf(
			"%s has no model.safetensors.index.json or safetensors shards to size", modelPath,
		)
	}
	return FactsFromConfig(config, memory.TotalBytes, memory.Source, modelPath)
}

func mtpLayerIndices(config map[string]any) map[int64]bool {
	model := modelConfig(config)
	start, startOK := jsonInteger(model["num_hidden_layers"])
	count, countOK := jsonInteger(model["num_nextn_predict_layers"])
	if !countOK {
		count, countOK = jsonInteger(model["mtp_num_hidden_layers"])
	}
	result := map[int64]bool{}
	if !startOK || !countOK || count <= 0 {
		return result
	}
	for layer := start; layer < start+count; layer++ {
		result[layer] = true
	}
	return result
}

func isMTPExpertTarget(target string, layers map[int64]bool) bool {
	normalized := strings.ToLower(target)
	if strings.Contains(normalized, "mtp") && strings.Contains(normalized, ".experts") {
		return true
	}
	match := layerExperts.FindStringSubmatch(normalized)
	if match == nil {
		return false
	}
	layer, _ := strconv.ParseInt(match[1], 10, 64)
	return layers[layer]
}

func normalizeQuantization(value any) string {
	text, ok := value.(string)
	if !ok {
		return ""
	}
	normalized := strings.NewReplacer("_", "", "-", "").Replace(strings.ToLower(text))
	switch {
	case strings.Contains(normalized, "nvfp4"):
		return "nvfp4"
	case strings.Contains(normalized, "mxfp8"):
		return "mxfp8"
	case strings.Contains(normalized, "mxfp4"), normalized == "fp4":
		return "mxfp4"
	case normalized == "fp8", normalized == "e4m3", normalized == "float8e4m3fn":
		return "fp8"
	case normalized == "bf16" || normalized == "bfloat16":
		return "bf16"
	default:
		return ""
	}
}

func groupQuantization(name string, group map[string]any) string {
	if quantization := normalizeQuantization(name); quantization != "" {
		return quantization
	}
	weights, ok := group["weights"].(map[string]any)
	if !ok {
		return ""
	}
	bits, bitsOK := jsonInteger(weights["num_bits"])
	groupSize, sizeOK := jsonInteger(weights["group_size"])
	weightType, _ := weights["type"].(string)
	if bitsOK && sizeOK && bits == 4 && groupSize == 16 && weightType == "float" {
		return "nvfp4"
	}
	if bitsOK && sizeOK && bits == 8 && groupSize == 32 && weightType == "float" {
		return "mxfp8"
	}
	return ""
}

func unquantizedMTPDecision(config map[string]any, defaultDType string) (MTPMoEBackendDecision, error) {
	model := modelConfig(config)
	dtype := model["dtype"]
	if dtype == nil {
		dtype = model["torch_dtype"]
	}
	if dtype == nil {
		dtype = config["dtype"]
	}
	if dtype == nil {
		dtype = config["torch_dtype"]
	}
	if dtype == nil {
		dtype = defaultDType
	}
	normalized := strings.TrimPrefix(strings.ToLower(fmt.Sprint(dtype)), "torch.")
	if normalized != "bf16" && normalized != "bfloat16" {
		return MTPMoEBackendDecision{}, fmt.Errorf(
			"cannot select an MTP MoE backend for unquantized checkpoint dtype %q", dtype,
		)
	}
	return MTPMoEBackendFromQuantization("bf16", fmt.Sprintf("no quantized MTP expert target; dtype=%v", dtype))
}

// blockFP8CheckpointDecision handles checkpoints whose quantization_config
// declares block-scaled FP8 for every projection and an expert_dtype for the
// MoE experts, the layout DeepSeek publishes. The MTP experts share the
// routed experts' format.
func blockFP8CheckpointDecision(config, quantizationConfig map[string]any) (MTPMoEBackendDecision, bool, error) {
	method, _ := quantizationConfig["quant_method"].(string)
	if strings.ToLower(method) != "fp8" {
		return MTPMoEBackendDecision{}, false, nil
	}
	expertDType := "fp4"
	if value, ok := config["expert_dtype"].(string); ok && value != "" {
		expertDType = value
	}
	quantization := normalizeQuantization(expertDType)
	if quantization == "" {
		return MTPMoEBackendDecision{}, false, nil
	}
	evidence := fmt.Sprintf("quantization_config.quant_method=fp8 with expert_dtype=%s", expertDType)
	decision, err := MTPMoEBackendFromQuantization(quantization, evidence)
	return decision, true, err
}

// MTPMoEBackendFromConfig decides the MTP expert kernel backend from the
// quantization metadata of a parsed config.json.
func MTPMoEBackendFromConfig(config map[string]any, defaultDType string) (MTPMoEBackendDecision, error) {
	quantizationConfig, ok := config["quantization_config"].(map[string]any)
	if !ok {
		return unquantizedMTPDecision(config, defaultDType)
	}
	layers := mtpLayerIndices(config)
	type finding struct{ quantization, target string }
	var findings []finding
	if quantizedLayers, ok := quantizationConfig["quantized_layers"].(map[string]any); ok {
		for target, rawSettings := range quantizedLayers {
			if !isMTPExpertTarget(target, layers) {
				continue
			}
			settings, _ := rawSettings.(map[string]any)
			findings = append(findings, finding{normalizeQuantization(settings["quant_algo"]), target})
		}
	}
	if len(findings) == 0 {
		if groups, ok := quantizationConfig["config_groups"].(map[string]any); ok {
			for name, rawGroup := range groups {
				group, ok := rawGroup.(map[string]any)
				if !ok {
					continue
				}
				targets, ok := group["targets"].([]any)
				if !ok {
					continue
				}
				for _, rawTarget := range targets {
					target, ok := rawTarget.(string)
					if ok && isMTPExpertTarget(target, layers) {
						findings = append(findings, finding{groupQuantization(name, group), target})
					}
				}
			}
		}
	}
	if len(findings) == 0 {
		if decision, ok, err := blockFP8CheckpointDecision(config, quantizationConfig); ok {
			return decision, err
		}
		return unquantizedMTPDecision(config, defaultDType)
	}
	unknown := []string{}
	algorithms := map[string]bool{}
	for _, item := range findings {
		if item.quantization == "" {
			unknown = append(unknown, item.target)
		}
		algorithms[item.quantization] = true
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return MTPMoEBackendDecision{}, fmt.Errorf("cannot determine MTP MoE quantization for checkpoint targets: %s", strings.Join(unknown, ", "))
	}
	if len(algorithms) != 1 {
		parts := make([]string, 0, len(findings))
		for _, item := range findings {
			parts = append(parts, item.target+"="+item.quantization)
		}
		sort.Strings(parts)
		return MTPMoEBackendDecision{}, fmt.Errorf("MTP MoE checkpoint targets use conflicting quantization: %s", strings.Join(parts, ", "))
	}
	quantization := findings[0].quantization
	backendDecision, err := MTPMoEBackendFromQuantization(quantization, "checkpoint metadata")
	if err != nil {
		return MTPMoEBackendDecision{}, err
	}
	evidence := make([]string, 0, len(findings))
	for _, item := range findings {
		evidence = append(evidence, item.target)
	}
	sort.Strings(evidence)
	return MTPMoEBackendDecision{quantization, backendDecision.Backend, evidence}, nil
}

// ResolveMTPMoEBackend decides the MTP expert backend from a checkpoint directory.
func ResolveMTPMoEBackend(modelPath, defaultDType string) (MTPMoEBackendDecision, error) {
	config, err := loadConfig(modelPath)
	if err != nil {
		return MTPMoEBackendDecision{}, err
	}
	return MTPMoEBackendFromConfig(config, defaultDType)
}
