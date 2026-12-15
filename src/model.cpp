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

void prefill(const std::vector<int>& prompt, int slot, const Config& cfg,
             Weights& weights, QuantizedWeights& quantized_weights,
             cublasHandle_t cublas_handle, Buffers& buf, std::vector<SlotState>& slots) {
  SlotState& s = slots[slot];
  int start_pos = s.prefill_offset;
  int chunk_len = std::min(cfg.prefill_chunk_size, s.prompt_len - start_pos);

  forwardPrefill(prompt, start_pos, chunk_len, slot, weights, quantized_weights, cublas_handle, buf, true);
  s.prefill_offset += chunk_len;
  s.seq_len = s.prefill_offset;

  if(s.prefill_offset < s.prompt_len) return;

  bf16* last = buf.rms_norms + (chunk_len-1)*E_DIM;
  bf16* embed;
  if(quantized_weights.embed_tokens) {
    embed = quantized_weights.embed_tokens;
  } else {
    embed = weights.embed_tokens;
  }
  linear(cublas_handle, last, embed, buf.logits, 1, E_DIM, VOCAB_SIZE);

  std::vector<int> sampled;
  sampleTokens(buf.logits, buf.gpu_sampled_tokens, buf.gpu_rand, 1, cfg.top_k, cfg.temperature, sampled);

  s.active = true;
  s.is_prefilling = false;
  s.prompt_tokens.clear();
  s.stopped = isStopToken(sampled[0]);
  s.last_token = sampled[0];
  s.generated.clear();
  if(!s.stopped) s.generated.push_back(sampled[0]);
}

void decode(std::vector<SlotState>& slots, const Config& cfg,
            Weights& weights, QuantizedWeights& quantized_weights,
            cublasHandle_t cublas_handle, Buffers& buf, DecodeBatch& decode_batch) {
  bf16* kv_cache = buf.kv_cache;
  int* gpu_block_table = buf.gpu_block_table;
  int* gpu_input_tokens = buf.gpu_input_tokens;
  int* gpu_positions = buf.gpu_positions;
  int* gpu_slots = buf.gpu_slots;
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

  std::vector<int> active = decode_batch.active; // active[b] is the slot that row b belongs to
  std::vector<int> batch_tokens = decode_batch.batch_tokens;
  std::vector<int> batch_positions = decode_batch.batch_positions;

  int B = active.size();
  if(B == 0) return;

  cudaMemcpy(gpu_input_tokens, batch_tokens.data(), B*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_positions, batch_positions.data(), B*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_slots, active.data(), B*sizeof(int), cudaMemcpyHostToDevice);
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
  embeddingGather(gpu_input_tokens, hidden_state, embed, B);

  for(int layer=0; layer<N_LAYERS; layer++) {
    rmsNorm(hidden_state, rms_norms, input_layernorm[layer], B);

    project(cublas_handle, rms_norms, weights.w_q[layer], quantized_weights.w_q[layer], quantized_weights.w_q_scales[layer], q_proj, B, E_DIM, E_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_k[layer], quantized_weights.w_k[layer], quantized_weights.w_k_scales[layer], k_proj, B, E_DIM, KV_DIM, buf);
    project(cublas_handle, rms_norms, weights.w_v[layer], quantized_weights.w_v[layer], quantized_weights.w_v_scales[layer], v_proj, B, E_DIM, KV_DIM, buf);

    ropeDecode(q_proj, gpu_positions, B, E_DIM);
    ropeDecode(k_proj, gpu_positions, B, KV_DIM);

    kvCacheScatter(kv_cache, gpu_block_table, k_proj, v_proj, layer, gpu_slots, gpu_positions, B, TOTAL_BLOCKS);

    pagedGQA(kv_cache, gpu_block_table, q_proj, attn_out, layer, gpu_slots, gpu_positions, B, TOTAL_BLOCKS);

    project(cublas_handle, attn_out, weights.w_o[layer], quantized_weights.w_o[layer], quantized_weights.w_o_scales[layer], o_proj, B, E_DIM, E_DIM, buf);
    residualAdd(o_proj, hidden_state, B);
    cudaMemcpy(hidden_state, o_proj, B*E_DIM*sizeof(bf16), cudaMemcpyDeviceToDevice);

    rmsNorm(hidden_state, rms_norms, post_attn_layernorms[layer], B);

    project(cublas_handle, rms_norms, weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj[layer], quantized_weights.mlp_gate_proj_scales[layer], gate, B, E_DIM, INTERMEDIATE_DIM, buf);
    project(cublas_handle, rms_norms, weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj[layer], quantized_weights.mlp_up_proj_scales[layer], up, B, E_DIM, INTERMEDIATE_DIM, buf);
    silu(gate, up, B);
    project(cublas_handle, gate, weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj[layer], quantized_weights.mlp_down_proj_scales[layer], down, B, INTERMEDIATE_DIM, E_DIM, buf);

    residualAdd(down, hidden_state, B);
    cudaMemcpy(hidden_state, down, B*E_DIM*sizeof(bf16), cudaMemcpyDeviceToDevice);
  }

  rmsNorm(hidden_state, rms_norms, norm, B);
  linear(cublas_handle, rms_norms, embed, logits, B, E_DIM, VOCAB_SIZE);

  std::vector<int> sampled;
  sampleTokens(logits, buf.gpu_sampled_tokens, buf.gpu_rand, B, cfg.top_k, cfg.temperature, sampled);

  for(int b=0; b<B; b++) {
    int s = active[b];
    if(isStopToken(sampled[b])) {
      slots[s].stopped = true;
      continue;
    }
    slots[s].seq_len += 1;
    slots[s].last_token = sampled[b];
    slots[s].generated.push_back(sampled[b]);
  }
}
