#include "model.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <stdexcept>

static std::mt19937_64 rng;
void seedSampler(unsigned long long seed) {
  rng.seed(seed);
}

static void sampleTokens(const bf16* logits, int* gpu_sampled_tokens, float* gpu_rand,
                         int num_rows, int top_k, float temperature, std::vector<int>& tokens) {
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> rand_cpu(num_rows);
  for(int i=0; i<num_rows; i++) rand_cpu[i] = dist(rng);

  cudaMemcpy(gpu_rand, rand_cpu.data(), num_rows*sizeof(float), cudaMemcpyHostToDevice);
  topKSample(logits, gpu_sampled_tokens, gpu_rand, num_rows, top_k, temperature);

  tokens.resize(num_rows);
  cudaMemcpy(tokens.data(), gpu_sampled_tokens, num_rows*sizeof(int), cudaMemcpyDeviceToHost);
}

static std::vector<int> stop_token_ids = {END_OF_TEXT_TOKEN_ID, EOT_ID_TOKEN_ID};

void setStopTokens(const std::vector<int>& ids) {
  if(!ids.empty()) stop_token_ids = ids;
}

bool isStopToken(int token) {
  for(int id : stop_token_ids) if(token == id) return true;
  return false;
}

const char* finishReason(const SlotState& s, int max_new_tokens) {
  if(s.stopped) return "stop";
  if(s.generated.empty()) return nullptr;
  if((int)s.generated.size() >= max_new_tokens) return "length";
  if(s.seq_len >= MAX_SEQ_LEN) return "context";
  return nullptr;
}

// Y[T, OUT] = X[T, IN] @ W[OUT, IN]^T, all row major
static void linear(cublasHandle_t h, const bf16* X, const bf16* W, bf16* Y,
                   int T, int IN, int OUT) {
  const float alpha = 1.0f, beta = 0.0f;
  cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
               OUT, T, IN,
               &alpha, W, CUDA_R_16BF, IN,
                       X, CUDA_R_16BF, IN,
               &beta,  Y, CUDA_R_16BF, OUT,
               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

static void project(cublasHandle_t h, const bf16* X, const bf16* W, const int8_t* quantized_matrix, const float* scales, bf16* Y, int T, int IN, int OUT, Buffers& buf) {
  if(quantized_matrix) {
    cudaStream_t stream;
    if(cublasGetStream(h, &stream) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("Could not get the cuBLAS stream");
    }

    dequantizeProjection(quantized_matrix, scales, buf.projection_scratch, OUT, IN, stream);
    W = buf.projection_scratch;
  }

  linear(h, X, W, Y, T, IN, OUT);
}

// embedding -> N_LAYERS -> final rmsNorm. leaves the normalized hidden states
// for every prompt position in buf.rms_norms, one E_DIM row per token.
void forwardPrefill(const std::vector<int>& prompt, int start_pos, int chunk_len, int slot,
                    Weights& weights, QuantizedWeights& quantized_weights,
                    cublasHandle_t cublas_handle, Buffers& buf, bool write_kv_cache) {
  int* gpu_block_table = buf.gpu_block_table;
  int* gpu_input_tokens = buf.gpu_input_tokens;
  int* gpu_positions = buf.gpu_positions;
  int* gpu_slots = buf.gpu_slots;
  bf16* kv_cache = buf.kv_cache;
  bf16* hidden_state = buf.hidden_state;
  bf16* rms_norms = buf.rms_norms;
  bf16* q_proj = buf.q_proj;
  bf16* k_proj = buf.k_proj;
  bf16* v_proj = buf.v_proj;
  bf16* attn_out = buf.attn_out;
  bf16* o_proj = buf.o_proj;
  bf16* gate = buf.gate;
  bf16* up = buf.up;
  bf16* down = buf.down;

  static std::vector<int> token_slots(MAX_PROMPT_LEN);
  std::fill(token_slots.begin(), token_slots.begin() + chunk_len, slot);
  cudaMemcpy(gpu_slots, token_slots.data(), chunk_len*sizeof(int), cudaMemcpyHostToDevice);

  static std::vector<int> token_positions = []() {
      std::vector<int> v(MAX_SEQ_LEN);
      std::iota(v.begin(), v.end(), 0);
      return v;
  }();
  cudaMemcpy(gpu_positions, token_positions.data() + start_pos, chunk_len*sizeof(int), cudaMemcpyHostToDevice);

  cudaMemcpy(gpu_input_tokens, prompt.data() + start_pos, chunk_len*sizeof(int), cudaMemcpyHostToDevice);
  bf16* embed;
  bf16** input_layernorm;
  bf16** post_attn_layernorms;
  bf16* norm;
  if(quantized_weights.embed_tokens) {
    embed = quantized_weights.embed_tokens;
    input_layernorm = quantized_weights.input_layernorm;
    post_attn_layernorms = quantized_weights.post_attn_layernorms;
    norm = quantized_weights.norm;
  } else {
    embed = weights.embed_tokens;
    input_layernorm = weights.input_layernorm;
    post_attn_layernorms = weights.post_attn_layernorms;
    norm = weights.norm;
  }
  embeddingGather(gpu_input_tokens, hidden_state, embed, chunk_len);

  for(int layer=0; layer<N_LAYERS; layer++) {
    rmsNorm(hidden_state, rms_norms, input_layernorm[layer], chunk_len);

    project(cublas_handle, rms_norms, weights.w_q[layer], quantized_weights.w_q[layer], quantized_weights.w_q_scales[layer], q_proj, chunk_len, E_DIM, E_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_k[layer], quantized_weights.w_k[layer], quantized_weights.w_k_scales[layer], k_proj, chunk_len, E_DIM, KV_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_v[layer], quantized_weights.w_v[layer], quantized_weights.w_v_scales[layer], v_proj, chunk_len, E_DIM, KV_DIM, buf);

    ropeDecode(q_proj, gpu_positions, chunk_len, E_DIM );
    ropeDecode(k_proj, gpu_positions, chunk_len, KV_DIM);

    if(write_kv_cache) {
      kvCacheScatter(kv_cache, gpu_block_table, k_proj, v_proj, layer,
                     gpu_slots, gpu_positions, chunk_len, TOTAL_BLOCKS);
      pagedFlashAttentionPrefillWmma(kv_cache, gpu_block_table, q_proj, attn_out,
                                     layer, slot, start_pos, chunk_len, TOTAL_BLOCKS);
    } else {
      flashAttentionPrefillWmma(q_proj, k_proj, v_proj, attn_out, chunk_len);
    }

    project(cublas_handle, attn_out, weights.w_o[layer], quantized_weights.w_o[layer], quantized_weights.w_o_scales[layer], o_proj, chunk_len, E_DIM, E_DIM, buf);
    residualAdd(o_proj, hidden_state, chunk_len);

    cudaMemcpy(hidden_state, o_proj, chunk_len*E_DIM*sizeof(bf16), cudaMemcpyDeviceToDevice);
    rmsNorm(hidden_state, rms_norms, post_attn_layernorms[layer], chunk_len);

    project(cublas_handle, rms_norms, weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj_scales[layer], gate, chunk_len, E_DIM, INTERMEDIATE_DIM, buf);
    project(cublas_handle, rms_norms, weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj_scales[layer], up, chunk_len, E_DIM, INTERMEDIATE_DIM, buf);
    silu(gate, up, chunk_len);
    project(cublas_handle, gate, weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj_scales[layer], down, chunk_len, INTERMEDIATE_DIM, E_DIM, buf);

    residualAdd(down, hidden_state, chunk_len);

    cudaMemcpy(hidden_state, down, chunk_len*E_DIM*sizeof(bf16), cudaMemcpyDeviceToDevice);
  }

  rmsNorm(hidden_state, rms_norms, norm, chunk_len);
}

void forwardStep(const UnifiedBatch& batch, std::vector<SlotState>& slots,
                 const Config& cfg, Weights& weights,
                 QuantizedWeights& quantized_weights,
                 cublasHandle_t cublas_handle, Buffers& buf) {
  const int T = (int) batch.token_ids.size();
  if(T == 0) return;
  if(T > MAX_PROMPT_LEN) {
    throw std::runtime_error("Unified batch exceeds activation buffer capacity (MAX_PROMPT_LEN)");
  }

  const int num_decode = (int)batch.decode_slots.size();

  int* gpu_block_table = buf.gpu_block_table;
  int* gpu_input_tokens = buf.gpu_input_tokens;
  int* gpu_positions = buf.gpu_positions;
  int* gpu_slots = buf.gpu_slots;
  bf16* kv_cache = buf.kv_cache;
  bf16* hidden_state = buf.hidden_state;
  bf16* rms_norms = buf.rms_norms;
  bf16* q_proj = buf.q_proj;
  bf16* k_proj = buf.k_proj;
  bf16* v_proj = buf.v_proj;
  bf16* attn_out = buf.attn_out;
  bf16* o_proj = buf.o_proj;
  bf16* gate = buf.gate;
  bf16* up = buf.up;
  bf16* down = buf.down;
  bf16* logits = buf.logits;

  cudaMemcpy(gpu_input_tokens, batch.token_ids.data(), T * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_positions, batch.positions.data(), T * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_slots, batch.slots.data(), T * sizeof(int), cudaMemcpyHostToDevice);

  bf16* embed;
  bf16** input_layernorm;
  bf16** post_attn_layernorms;
  bf16* norm;
  if(quantized_weights.embed_tokens) {
    embed = quantized_weights.embed_tokens;
    input_layernorm = quantized_weights.input_layernorm;
    post_attn_layernorms = quantized_weights.post_attn_layernorms;
    norm = quantized_weights.norm;
  } else {
    embed = weights.embed_tokens;
    input_layernorm = weights.input_layernorm;
    post_attn_layernorms = weights.post_attn_layernorms;
    norm = weights.norm;
  }

  embeddingGather(gpu_input_tokens, hidden_state, embed, T);

  for(int layer = 0; layer < N_LAYERS; layer++) {
    rmsNorm(hidden_state, rms_norms, input_layernorm[layer], T);

    project(cublas_handle, rms_norms, weights.w_q[layer], quantized_weights.w_q[layer], quantized_weights.w_q_scales[layer], q_proj, T, E_DIM, E_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_k[layer], quantized_weights.w_k[layer], quantized_weights.w_k_scales[layer], k_proj, T, E_DIM, KV_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_v[layer], quantized_weights.w_v[layer], quantized_weights.w_v_scales[layer], v_proj, T, E_DIM, KV_DIM, buf);

    ropeDecode(q_proj, gpu_positions, T, E_DIM);
    ropeDecode(k_proj, gpu_positions, T, KV_DIM);

    kvCacheScatter(kv_cache, gpu_block_table, k_proj, v_proj, layer, gpu_slots, gpu_positions, T, TOTAL_BLOCKS);

    if(num_decode > 0) {
      pagedGQA(kv_cache, gpu_block_table, q_proj, attn_out, layer, gpu_slots, gpu_positions, num_decode, TOTAL_BLOCKS);
    }
    for(const PrefillChunk& pc: batch.prefills) {
      pagedFlashAttentionPrefillWmma(kv_cache, gpu_block_table, q_proj + (size_t)pc.token_offset * E_DIM,
                                     attn_out + (size_t)pc.token_offset * E_DIM, layer,
                                     pc.slot, pc.start_pos, pc.chunk_len, TOTAL_BLOCKS);
    }

    project(cublas_handle, attn_out, weights.w_o[layer], quantized_weights.w_o[layer], quantized_weights.w_o_scales[layer], o_proj, T, E_DIM, E_DIM, buf);
    residualAdd(o_proj, hidden_state, T);
    cudaMemcpy(hidden_state, o_proj, (size_t)T * E_DIM * sizeof(bf16), cudaMemcpyDeviceToDevice);

    rmsNorm(hidden_state, rms_norms, post_attn_layernorms[layer], T);

    project(cublas_handle, rms_norms, weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj_scales[layer], gate, T, E_DIM, INTERMEDIATE_DIM, buf);
    project(cublas_handle, rms_norms, weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj_scales[layer], up, T, E_DIM, INTERMEDIATE_DIM, buf);
    silu(gate, up, T);
    project(cublas_handle, gate, weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj_scales[layer], down, T, INTERMEDIATE_DIM, E_DIM, buf);

    residualAdd(down, hidden_state, T);
    cudaMemcpy(hidden_state, down, (size_t)T * E_DIM * sizeof(bf16), cudaMemcpyDeviceToDevice);
  }

  std::vector<int> sample_rows;
  std::vector<int> finished_prefill_slots;
  sample_rows.reserve(num_decode + batch.prefills.size());

  for(int b = 0; b < num_decode; b++) {
    sample_rows.push_back(b);
  }

  for(const PrefillChunk& pc: batch.prefills) {
    SlotState& s = slots[pc.slot];
    s.prefill_offset += pc.chunk_len;
    s.seq_len = s.prefill_offset;
    if(s.prefill_offset >= s.prompt_len) {
      sample_rows.push_back(pc.token_offset + pc.chunk_len - 1);
      finished_prefill_slots.push_back(pc.slot);
    }
  }

  const int num_sample = (int)sample_rows.size();
  if(num_sample == 0) return;
  if(num_sample > MAX_SEQUENCES) {
    throw std::runtime_error("Sampled rows exceed logits buffer capacity (MAX_SEQUENCES)");
  }

  rmsNorm(hidden_state, rms_norms, norm, T);

  for(int i = 0; i < num_sample; i++) {
      cudaMemcpy(hidden_state + (size_t)i * E_DIM,
                 rms_norms + (size_t)sample_rows[i] * E_DIM,
                 E_DIM * sizeof(bf16),
                 cudaMemcpyDeviceToDevice);
  }

  linear(cublas_handle, hidden_state, embed, logits, num_sample, E_DIM, VOCAB_SIZE);

  std::vector<int> sampled;
  sampleTokens(logits, buf.gpu_sampled_tokens, buf.gpu_rand, num_sample, cfg.top_k, cfg.temperature, sampled);

  for(int b = 0; b < num_decode; b++) {
    int s = batch.decode_slots[b];
    if(isStopToken(sampled[b])) {
      slots[s].stopped = true;
      continue;
    }
    slots[s].seq_len += 1;
    slots[s].last_token = sampled[b];
    slots[s].generated.push_back(sampled[b]);
  }

  for(size_t i = 0; i < finished_prefill_slots.size(); i++) {
    int slot = finished_prefill_slots[i];
    SlotState& s = slots[slot];
    int tok = sampled[num_decode + i];
    s.active = true;
    s.is_prefilling = false;
    s.prompt_tokens.clear();
    s.stopped = isStopToken(tok);
    s.last_token = tok;
    s.generated.clear();
    if(!s.stopped) s.generated.push_back(tok);
  }
}
