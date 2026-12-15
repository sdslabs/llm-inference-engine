#pragma once
#include <chrono>
#include <cublas_v2.h>
#include <string>
#include <vector>
#include <functional>
#include "kernels.cuh"
#include "config.h"
#include "runtime.h"

struct SlotState {
  bool active = false;
  bool stopped = false;
  bool is_prefilling = false;

  int prefill_offset = 0;
  int max_tokens = 0;
  int prompt_len = 0;
  int seq_len = 0;
  int last_token = 0;

  std::vector<int> prompt_tokens;
  std::vector<int> generated;
  std::string id;
  std::string prompt_text;
  std::function<void(const std::string& token_text, bool is_finished)> on_token_callback;
  std::chrono::steady_clock::time_point arrival_time;

};

struct DecodeBatch {
  std::vector<int> active; // active[b] is the slot that row b belongs to
  std::vector<int> batch_tokens;
  std::vector<int> batch_positions;
};

bool isStopToken(int token);
void setStopTokens(const std::vector<int>& ids);

void seedSampler(unsigned long long seed);
const char* finishReason(const SlotState& s, int max_new_tokens);

void forwardPrefill(const std::vector<int>& prompt, int start_pos, int chunk_len, int slot,
                    Weights& weights, QuantizedWeights& quantized_weights,
                    cublasHandle_t cublas_handle, Buffers& buf,
                    bool write_kv_cache = true);

void prefill(const std::vector<int>& prompt, int slot, const Config& cfg,
             Weights& weights, QuantizedWeights& quantized_weights,
             cublasHandle_t cublas_handle, Buffers& buf, std::vector<SlotState>& slots);

void decode(std::vector<SlotState>& slots, const Config& cfg,
            Weights& weights, QuantizedWeights& quantized_weights,
            cublasHandle_t cublas_handle, Buffers& buf, DecodeBatch& decode_batch);
