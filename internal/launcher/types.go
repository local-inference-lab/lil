// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the lil project

package launcher

import (
	"fmt"
	"sort"
)

const DefaultGPUMemoryUtilization = 0.95

// Default tensor-parallel selection policies stored in topology YAML.
const (
	DefaultTPFit = "fit"
	DefaultTPAll = "all"
)

type LocalTopology struct {
	Name               string
	Host               string
	Port               int
	DeviceMemoryBytes  int64
	HostRAMBytes       int64
	HostRAMFreeBytes   int64
	CacheDiskPath      string
	CacheDiskFreeBytes int64
	UnifiedMemory      bool
	RepoRoot           string
	Python             string
	B12XRoot           string
	CUDAHome           string
	CuteDSLArch        string
	NVRTCLibraryDir    string
	DevicePools        [][]int
	Environment        map[string]string
}

func (t *LocalTopology) MaxDevices() int {
	devices := 0
	for _, pool := range t.DevicePools {
		devices = max(devices, len(pool))
	}
	return devices
}

func (t *LocalTopology) SelectDevices(tpSize int) ([]int, error) {
	for _, pool := range t.DevicePools {
		if len(pool) >= tpSize {
			return append([]int(nil), pool[:tpSize]...), nil
		}
	}
	return nil, fmt.Errorf(
		"topology %q has at most %d local GPUs, but TP=%d was requested",
		t.Name, t.MaxDevices(), tpSize,
	)
}

type SparkNode struct {
	SSHHost           string
	Address           string
	EthernetInterface string
	RDMAInterfaces    []string
}

type CacheMount struct {
	Source string
	Target string
}

type SparkRDMATopology struct {
	Name                  string
	Host                  string
	Port                  int
	DeviceMemoryBytes     int64
	HostRAMBytes          int64
	HostRAMFreeBytes      int64
	CacheDiskPath         string
	CacheDiskFreeBytes    int64
	UnifiedMemory         *bool
	RepoRoot              string
	Python                string
	RuntimeRepoRoot       string
	RuntimePython         string
	VLLMBin               string
	B12XRoot              string
	RuntimeB12XRoot       string
	Nodes                 []SparkNode
	MasterPort            int
	Image                 string
	ContainerNamePrefix   string
	ContainerMemoryGB     int
	ContainerMemorySwapGB int
	ContainerShmGB        int
	ContainerPidsLimit    int
	ContainerNofileLimit  int
	CacheMounts           []CacheMount
	CUDAHome              string
	CuteDSLArch           string
	NCCLDebug             string
	NCCLIBGIDIndex        int
	NCCLIBMergeNICs       bool
	DeviceID              int
	NVRTCLibraryDir       string
	Environment           map[string]string
}

type Topology struct {
	Kind                 string
	GPUMemoryUtilization float64
	DefaultTP            string
	Local                *LocalTopology
	Spark                *SparkRDMATopology
}

func (t Topology) MemoryUtilization() float64 {
	if t.GPUMemoryUtilization == 0 {
		return DefaultGPUMemoryUtilization
	}
	return t.GPUMemoryUtilization
}

func (t Topology) Name() string {
	if t.Local != nil {
		return t.Local.Name
	}
	return t.Spark.Name
}

func (t Topology) Host() string {
	if t.Local != nil {
		return t.Local.Host
	}
	return t.Spark.Host
}

func (t Topology) Port() int {
	if t.Local != nil {
		return t.Local.Port
	}
	return t.Spark.Port
}

func (t Topology) DeviceMemoryBytes() int64 {
	if t.Local != nil {
		return t.Local.DeviceMemoryBytes
	}
	return t.Spark.DeviceMemoryBytes
}

func (t Topology) HostRAMBytes() int64 {
	if t.Local != nil {
		return t.Local.HostRAMBytes
	}
	return t.Spark.HostRAMBytes
}

func (t Topology) HostRAMFreeBytes() int64 {
	if t.Local != nil {
		return t.Local.HostRAMFreeBytes
	}
	return t.Spark.HostRAMFreeBytes
}

func (t Topology) CacheDiskPath() string {
	if t.Local != nil {
		return t.Local.CacheDiskPath
	}
	return t.Spark.CacheDiskPath
}

func (t Topology) CacheDiskFreeBytes() int64 {
	if t.Local != nil {
		return t.Local.CacheDiskFreeBytes
	}
	return t.Spark.CacheDiskFreeBytes
}

// IsUnifiedMemory reports whether GPU and host CPU share one physical memory
// pool (e.g., DGX Spark GB10 / sm_121a, Apple Silicon, Strix Halo). Host-RAM
// offload receives zero device-memory credit on unified-memory topologies.
func (t Topology) IsUnifiedMemory() bool {
	if t.Spark != nil {
		if t.Spark.UnifiedMemory != nil {
			return *t.Spark.UnifiedMemory
		}
		return true
	}
	if t.Local != nil {
		return t.Local.UnifiedMemory || t.Local.CuteDSLArch == "sm_121a"
	}
	return false
}

func (t Topology) RepoRoot() string {
	if t.Local != nil {
		return t.Local.RepoRoot
	}
	return t.Spark.RepoRoot
}

func (t Topology) Python() string {
	if t.Local != nil {
		return t.Local.Python
	}
	return t.Spark.Python
}

func (t Topology) B12XRoot() string {
	if t.Local != nil {
		return t.Local.B12XRoot
	}
	return t.Spark.B12XRoot
}

func (t Topology) CUDAHome() string {
	if t.Local != nil {
		return t.Local.CUDAHome
	}
	return t.Spark.CUDAHome
}

func (t Topology) CuteDSLArch() string {
	if t.Local != nil {
		return t.Local.CuteDSLArch
	}
	return t.Spark.CuteDSLArch
}

// DefaultLoadFormat selects the weight loader for the execution platform.
func (t Topology) DefaultLoadFormat() string {
	if t.Spark != nil || t.CuteDSLArch() == "sm_121a" {
		return "b12x"
	}
	return "instanttensor"
}

// Environment returns the host tuning recorded by discovery for this topology.
func (t Topology) Environment() map[string]string {
	if t.Local != nil {
		return t.Local.Environment
	}
	return t.Spark.Environment
}

// NVRTCLibraryDir is the directory holding the CUDA 13 NVRTC builtins that
// the Humming MoE kernels load at runtime, or empty when discovery found none.
func (t Topology) NVRTCLibraryDir() string {
	if t.Local != nil {
		return t.Local.NVRTCLibraryDir
	}
	return t.Spark.NVRTCLibraryDir
}

// MaxTPSize is the largest tensor-parallel size the topology can host.
func (t Topology) MaxTPSize() int {
	if t.Local != nil {
		return t.Local.MaxDevices()
	}
	return len(t.Spark.Nodes)
}

type Capacity struct {
	GPUMemoryUtilization *float64 `json:"gpu_memory_utilization"`
	KVCacheMemoryBytes   *string  `json:"kv_cache_memory_bytes"`
	MaxModelLen          string   `json:"max_model_len"`
	MaxNumSeqs           int      `json:"max_num_seqs"`
	MaxNumBatchedTokens  int      `json:"max_num_batched_tokens"`
}

// LaunchLayer is one partial contribution to the resolved launch settings.
// Capacity and Compilation are raw mappings so that layers merge recursively
// before the resolved capacity is validated.
type LaunchLayer struct {
	Capacity    map[string]any
	Compilation map[string]any
	Environment map[string]string
}

// OverrideCondition selects the launches an override applies to. Zero-valued
// fields are unconstrained; set fields must all match.
type OverrideCondition struct {
	Kind       string
	Arch       string
	TP         int
	Speculator string
}

func (c OverrideCondition) Matches(kind, arch string, tpSize int, speculator string) bool {
	return (c.Kind == "" || c.Kind == kind) &&
		(c.Arch == "" || c.Arch == arch) &&
		(c.TP == 0 || c.TP == tpSize) &&
		(c.Speculator == "" || c.Speculator == speculator)
}

type LaunchOverride struct {
	When  OverrideCondition
	Layer LaunchLayer
}

type LaunchSettings struct {
	Capacity          Capacity
	CompilationConfig map[string]any
	Environment       map[string]string
}

type MultimodalPolicy struct {
	EncoderTPMode    *string
	ProcessorCacheGB *float64
	LimitPerPrompt   map[string]int
}

type ServingPolicy struct {
	ServedModelName           string
	TrustRemoteCode           bool
	TokenizerMode             string
	ReasoningParser           string
	ToolCallParser            string
	AutoToolChoice            bool
	GenerationConfig          *string
	HFOverrides               map[string]any
	ChatTemplateKwargs        map[string]any
	AsyncScheduling           bool
	SchedulerReserveFullISL   bool
	PrefixCaching             bool
	ChunkedPrefill            bool
	LongPrefillTokenThreshold *int
	PrefillScheduleInterval   *int
	PrefillComputeShare       *string
	PrefillComputeHalfLife    *string
	MaxParallelPrefills       *string
	PrefillPolicy             *string
	DecodeRefillTarget        *string
	JITMonitorMode            *string
	PromptTokensDetails       bool
	ForceIncludeUsage         bool
	RequestIDHeaders          bool
	Multimodal                *MultimodalPolicy
}

type PrecisionPolicy struct {
	DType        string
	Quantization *string
}

type CachePolicy struct {
	KVCacheDType                 string
	IndexerKVDType               *string
	BlockSize                    *int
	MambaCacheMode               *string
	RecurrentCheckpointPolicy    *string
	PrefixCacheRetentionInterval *int
}

type KernelPolicy struct {
	Attention          *string
	Linear             string
	MoE                string
	GDNDecode          *string
	GDNPrefill         *string
	KDAPrefill         *string
	Mamba              *string
	FlashinferAutotune *bool
}

type LoadingPolicy struct {
	LoadFormat              string
	SafetensorsLoadStrategy *string
	LoaderExtraConfig       map[string]any
}

type EngramPolicy struct {
	CPUOffload         bool   `json:"cpu_offload"`
	TableMemory        string `json:"table_memory"`
	DiskResidentScales bool   `json:"disk_resident_scales"`
}

type MTPPolicy struct {
	Tokens                int
	MoEQuantization       string
	MoEBackend            *string
	Attention             *string
	DraftSampleMethod     *string
	RejectionSampleMethod *string
	WeightsInTarget       bool
}

type DFlashPolicy struct {
	Attention *string
	Tokens    int
	Model     string
	Subfolder string
}

// DSparkPolicy describes a DeepSeek DSpark draft, which ships inside the
// target checkpoint.
type DSparkPolicy struct {
	Tokens                        int
	Attention                     *string
	DraftSampleMethod             *string
	RejectionSampleMethod         *string
	AdaptiveVerification          bool
	AdaptiveVerificationCostScale *float64
}

type SpeculatorPolicy struct {
	Default string
	MTP     *MTPPolicy
	DFlash  *DFlashPolicy
	DSpark  *DSparkPolicy
}

type Requirements struct {
	Arch []string
}

// StateGeometry captures per-sequence fixed/windowed state and config-derived
// offloadable table sizes (recurrent GDN/Mamba2/KDA state, SWA window KV, and
// PLE/Engram tables) extracted strictly from checkpoint config.json.
type StateGeometry struct {
	RecurrentStateBytesPerSeqTP1 int64   `json:"recurrent_state_bytes_per_seq_tp1"`
	RecurrentStateShardable      bool    `json:"recurrent_state_shardable"`
	SWABytesPerTokenBF16TP1      float64 `json:"swa_bytes_per_token_bf16_tp1"`
	SWABytesPerTokenFP8TP1       float64 `json:"swa_bytes_per_token_fp8_tp1"`
	SWAHeadsShardable            bool    `json:"swa_heads_shardable"`
	SWAKVHeads                   int     `json:"swa_kv_heads"`
	OffloadableTableBytes        int64   `json:"offloadable_table_bytes"`
	OffloadableScaleBytes        int64   `json:"offloadable_scale_bytes"`
	OffloadableTableLabel        string  `json:"offloadable_table_label,omitempty"`
	OffloadableToDisk            bool    `json:"offloadable_to_disk"`
}

// KVGeometry captures checkpoint attention and KV-cache geometry parsed
// strictly from config.json. Never duplicated into catalog manifests.
type KVGeometry struct {
	ModelType              string        `json:"model_type"`
	Mechanism              string        `json:"mechanism"`
	NumHiddenLayers        int           `json:"num_hidden_layers"`
	NumAttentionHeads      int           `json:"num_attention_heads"`
	NumKeyValueHeads       int           `json:"num_key_value_heads"`
	HeadDim                int           `json:"head_dim"`
	HiddenSize             int           `json:"hidden_size"`
	MaxPositionEmbeddings  int           `json:"max_position_embeddings"`
	FullKVLayers           int           `json:"full_kv_layers"`
	MTPLayers              int           `json:"mtp_layers"`
	SWAKVLayers            int           `json:"swa_kv_layers"`
	SlidingWindow          int           `json:"sliding_window"`
	LinearOrSSMLayers      int           `json:"linear_or_ssm_layers"`
	KVHeadsShardable       bool          `json:"kv_heads_shardable"`
	KVBytesPerTokenBF16TP1 float64       `json:"kv_bytes_per_token_bf16_tp1"`
	KVBytesPerTokenFP8TP1  float64       `json:"kv_bytes_per_token_fp8_tp1"`
	KVBytesPerTokenNative  *float64      `json:"kv_bytes_per_token_native,omitempty"`
	NativeKVLabel          string        `json:"native_kv_label,omitempty"`
	NumExperts             int           `json:"num_experts"`
	HasVision              bool          `json:"has_vision"`
	State                  StateGeometry `json:"state"`
	Notes                  []string      `json:"notes,omitempty"`
}

// ContextEstimate predicts the maximum context length per request at a given
// concurrent sequence count.
type ContextEstimate struct {
	Concurrency      int `json:"concurrency"`
	MaxContextTokens int `json:"max_context_tokens"`
	TotalKVTokens    int `json:"total_kv_tokens"`
}

// DeploymentFitPlan is the advisory pre-download fit and KV capacity estimate
// for one tensor-parallel deployment candidate.
type DeploymentFitPlan struct {
	TPSize                       int               `json:"tensor_parallel"`
	DCPSize                      int               `json:"decode_context_parallel,omitempty"`
	Fits                         bool              `json:"fits"`
	Confidence                   string            `json:"confidence"`
	EstimateIsAdvisory           bool              `json:"estimate_is_advisory"`
	KVCacheDType                 string            `json:"kv_cache_dtype"`
	KVCacheAllocation            string            `json:"kv_cache_allocation"`
	BlockSize                    int               `json:"block_size"`
	KVBytesPerTokenPerRank       float64           `json:"kv_bytes_per_token_per_rank"`
	KVPageBytes                  int64             `json:"kv_page_bytes"`
	RecurrentStateBytesPerSeq    int64             `json:"recurrent_state_bytes_per_seq_per_rank"`
	MaxKVTokensTotal             int64             `json:"max_kv_tokens_total"`
	MaxPositionEmbeddings        int               `json:"max_position_embeddings"`
	ContextAtConcurrency         []ContextEstimate `json:"context_at_concurrency"`
	CheckpointWeightBytes        int64             `json:"checkpoint_weight_bytes"`
	MappedHostWeightBytes        int64             `json:"mapped_host_weight_bytes"`
	OffloadedDiskWeightBytes     int64             `json:"offloaded_disk_weight_bytes"`
	ShardedWeightBytesPerRank    int64             `json:"estimated_sharded_weight_bytes_per_rank"`
	UtilizationLimitBytesPerRank int64             `json:"utilization_limit_bytes_per_rank"`
	RuntimeReserveBytesPerRank   int64             `json:"runtime_reserve_bytes_per_rank"`
	ActivationSafetyPadBytes     int64             `json:"activation_safety_pad_bytes_per_rank"`
	EstimatedSafeKVBytesPerRank  int64             `json:"estimated_safe_kv_bytes_per_rank"`
	OffloadTier                  string            `json:"offload_tier"`
	Reasons                      []string          `json:"reasons"`
	Warnings                     []string          `json:"warnings,omitempty"`
}

// FitPlan is the pre-download fit, memory, and KV capacity report emitted by
// `lil plan`.
type FitPlan struct {
	Schema                 string              `json:"schema"`
	Backend                string              `json:"backend"`
	Model                  string              `json:"model"`
	Repository             string              `json:"repository"`
	Revision               string              `json:"revision,omitempty"`
	Source                 string              `json:"source"`
	Topology               string              `json:"topology"`
	TopologyKind           string              `json:"topology_kind"`
	CuteDSLArch            string              `json:"cute_dsl_arch"`
	MaxTP                  int                 `json:"max_tp"`
	DeviceMemoryBytes      int64               `json:"device_memory_bytes"`
	UnifiedMemory          bool                `json:"unified_memory"`
	HostRAMBytes           int64               `json:"host_ram_bytes,omitempty"`
	HostRAMFreeBytes       int64               `json:"host_ram_free_bytes,omitempty"`
	CacheDiskPath          string              `json:"cache_disk_path,omitempty"`
	CacheDiskFreeBytes     int64               `json:"cache_disk_free_bytes,omitempty"`
	DownloadBytes          int64               `json:"download_bytes"`
	KVGeometry             *KVGeometry         `json:"kv_geometry"`
	Fits                   bool                `json:"fits"`
	EstimateIsAdvisory     bool                `json:"estimate_is_advisory"`
	Confidence             string              `json:"confidence"`
	RecommendedTP          int                 `json:"recommended_tp,omitempty"`
	RecommendedRun         string              `json:"recommended_run,omitempty"`
	KVBytesPerTokenPerRank float64             `json:"kv_bytes_per_token_per_rank"`
	KVPageBytes            int64               `json:"kv_page_bytes"`
	MaxKVTokensTotal       int64               `json:"max_kv_tokens_total"`
	ContextAtConcurrency   []ContextEstimate   `json:"context_at_concurrency"`
	Reasons                []string            `json:"reasons"`
	Warnings               []string            `json:"warnings,omitempty"`
	Deployments            []DeploymentFitPlan `json:"deployments"`
}

// CheckpointFacts are read from the checkpoint itself: config.json plus the
// stored weight size. They are never declared by a manifest.
type CheckpointFacts struct {
	Source            string
	Architectures     []string
	AttentionHeads    int
	WeightBytes       int64
	WeightBytesSource string
	Config            map[string]any
	KVGeometry        *KVGeometry
}

type ModelProfile struct {
	Name           string
	Description    string
	Model          string
	Revision       string
	ManifestCommit string
	Family         string
	Serving        ServingPolicy
	Precision      PrecisionPolicy
	Cache          CachePolicy
	Loading        LoadingPolicy
	Engram         *EngramPolicy
	Kernels        KernelPolicy
	Speculators    SpeculatorPolicy
	Base           LaunchLayer
	Overrides      []LaunchOverride
	Requires       Requirements
	Facts          *CheckpointFacts
	// Both compute-sharing settings are inherited from launcher defaults.
	prefillComputeSharingFromDefaults bool
}

type ProfilerOptions struct {
	OutputDir     string
	RecordShapes  bool
	WithMemory    bool
	WithStack     bool
	WithFlops     bool
	UseGzip       bool
	MaxIterations int
}

type EnvironmentOverride struct {
	Name  string
	Value string
}

type LaunchOptions struct {
	TPSize                    *int
	DPSize                    *int
	DeviceIDs                 []int
	ModelPath                 *string
	ServedModelName           *string
	Host                      *string
	Port                      *int
	GPUMemoryUtilization      *float64
	KVCacheMemoryBytes        *string
	KVCacheDType              *string
	MaxModelLen               *string
	MaxNumSeqs                *int
	MaxNumBatchedTokens       *int
	DCPSize                   int
	DCPCommBackend            string
	Speculator                *string
	SpeculativeTokens         *int
	AdaptiveSpeculativeTokens bool
	AdaptiveWindow            int
	AdaptiveInitial           *int
	AdaptiveVerification      *bool
	PLECPUOffload             *bool
	B12XPolicyMode            string
	Profiler                  *ProfilerOptions
	EnvironmentOverrides      []EnvironmentOverride
	ExtraVLLMArgs             []string
	Detach                    bool
	SyncCode                  bool
	SyncModel                 bool
}

type SparkNodeLaunch struct {
	Node               SparkNode         `json:"-"`
	Rank               int               `json:"rank"`
	ContainerName      string            `json:"container_name"`
	RuntimeEnvironment map[string]string `json:"runtime_environment"`
	VLLMArgv           []string          `json:"vllm_argv"`
	DockerArgv         []string          `json:"docker_argv"`
}

// RepositoryDownload names a Hub repository a launch needs in the standard
// cache, pinned to a commit when the manifest pins one.
type RepositoryDownload struct {
	Repository string `json:"repository"`
	Revision   string `json:"revision,omitempty"`
}

type LaunchSpec struct {
	Model              ModelProfile
	Topology           Topology
	TPSize             int
	DPSize             int
	ModelSource        string
	CheckpointPath     *string
	ServedModelName    string
	Host               string
	Port               int
	Detach             bool
	SyncCode           bool
	SyncModel          bool
	Downloads          []RepositoryDownload
	RuntimeEnvironment map[string]string
	HostEnvironment    map[string]string
	UnsetEnvironment   []string
	VLLMArgv           []string
	CommandArgv        []string
	DeviceIDs          []int
	SparkNodes         []SparkNodeLaunch
	Metadata           map[string]any
}

type SparkTarget struct {
	Topology      *SparkRDMATopology
	ProfileName   string
	TPSize        int
	Port          int
	ContainerName string
	Nodes         []SparkNode
}

type SparkNodeStatus struct {
	Node      SparkNode
	Rank      int
	Exists    bool
	Running   bool
	Status    string
	StartedAt string
	ExitCode  int
}

type CheckResult struct {
	Name   string
	Status string
	Detail string
}

func (r CheckResult) Failed() bool { return r.Status == "FAIL" }

func sortedMapKeys[V any](values map[string]V) []string {
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}
