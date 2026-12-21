#pragma once
#include <vector>

constexpr int EMERGENCY_RESERVE_PCTG = 2;

enum class AllocResult : int {
  Success,
  InsufficientBlocks,
};

enum class SlotType : int {
  Prefill,
  Decode,
};

class FreeStack {
  private:
  std::vector<int> free_stack_;
  std::vector<int>::iterator top_; // this iterator points to the top element in the stack

  public:
  FreeStack(int sz); // sz is the total number of blocks carved out of the kv cache
  [[nodiscard]] AllocResult multipop(int amt, int* dest, SlotType slot_type);
  void multipush(int amt, int* src);
  long capacity() const;
  long emergencyReserve() const;
};

class BlockManager {
  private:
  FreeStack free_blocks_;
  int max_sequences_;
  int max_blocks_per_seq_;
  int* gpu_block_table_;
  std::vector<int> using_count_; //book-keeping data structure which stores how many blocks have been allocated for a certain slot
  std::vector<int> block_table_;

  public:
  BlockManager(int max_sequences, int max_blocks_per_seq, int total_blocks, int* gpu_block_table);
  [[nodiscard]] AllocResult allocate(int slot, int amt, SlotType slot_type);
  void deallocate(int slot);
  long maxPrefillBlocks() const;

  // slot = -1 means copy whole block table
  // Any other valid non-negative integer input causes only the block table entries for that slot to get copied over to the gpu table
  void syncBlockTableToGPU(int slot = -1);
};
