#pragma once
#include <filesystem>
#include <string>
#include <vector>
#include <optional>
#include "kernels.cuh"

struct Config {
  std::filesystem::path model_path;
  std::filesystem::path tokenizer_path;
  std::optional<std::filesystem::path> prompts_path;

  std::vector<std::string> prompts;

  int max_new_tokens = MAX_NEW_TOKENS_GENERATED;
  int top_k = DEFAULT_TOP_K;
  int expected_seq_len = MAX_SEQ_LEN / 2; // expected average sequence length per request; default value set to half of max seq len by assuming a uniform distribution of seq lengths
  int vram_percentage = 85;
  int prefill_chunk_size = DEFAULT_PREFILL_CHUNK_SIZE;
  float temperature = TEMPERATURE;
  bool greedy = false;

  unsigned long long seed = 0;
  bool seeded = false;
  bool score_mode = false;
  bool server_mode = false;
  bool quantized_weights = false;
  std::filesystem::path output_path;
};

enum class ParseResult { Ok, Error, Exit };

ParseResult parseArgs(int argc, char* argv[], Config& cfg);
