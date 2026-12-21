#include <cassert>
#include <numeric>
#include <algorithm>
#include "block_manager.h"
#include <cuda_runtime.h>

FreeStack::FreeStack(int sz) : free_stack_(sz), top_(free_stack_.end() - 1) {
    assert(sz > 0);
    std::iota(free_stack_.begin(), free_stack_.end(), 0);
}

[[nodiscard]] AllocResult FreeStack::multipop(int amt, int* dest, SlotType slot_type) {
    assert(amt > 0);

    bool cond;
    if(slot_type == SlotType::Decode) cond = top_ - free_stack_.begin() >= amt - 1;
    else if(slot_type == SlotType::Prefill) {
        long free_top = top_ - free_stack_.begin();
        long reserve  = emergencyReserve();
        cond = free_top - reserve >= amt - 1;
    }

    if(cond) {
        std::copy(top_ - amt + 1, top_ + 1, dest);
        top_ -= amt;
        return AllocResult::Success;
    }
    else {
        return AllocResult::InsufficientBlocks;
    }
}

void FreeStack::multipush(int amt, int* src) {
    assert(amt > 0);
    assert(top_ + amt < free_stack_.end());

    std::copy(src, src + amt, top_ + 1);
    top_ += amt;
}

long FreeStack::capacity() const {
  return static_cast<long>(free_stack_.size());
}

long FreeStack::emergencyReserve() const {
  return (capacity() * EMERGENCY_RESERVE_PCTG) / 100;
}

BlockManager::BlockManager(int max_sequences, int max_blocks_per_seq, int total_blocks, int* gpu_block_table)
    : free_blocks_(total_blocks),
      max_sequences_(max_sequences),
      max_blocks_per_seq_(max_blocks_per_seq),
      using_count_(max_sequences, 0),
      block_table_(max_sequences * max_blocks_per_seq, 0),
      gpu_block_table_(gpu_block_table) {}

[[nodiscard]] AllocResult BlockManager::allocate(int slot, int amt, SlotType slot_type) { // amt is the number of blocks to allocate
    assert(slot >= 0 && slot < max_sequences_);
    assert(amt > 0 && using_count_[slot] + amt <= max_blocks_per_seq_);

    int* block_table_entry = block_table_.data() + slot * max_blocks_per_seq_ + using_count_[slot];
    AllocResult res = free_blocks_.multipop(amt, block_table_entry, slot_type);
    if(res == AllocResult::Success) {
        using_count_[slot] += amt;
    }

    return res;
}

void BlockManager::deallocate(int slot) {
    assert(slot >= 0 && slot < max_sequences_);
    assert(using_count_[slot] > 0 && "double-free, or slot was never allocated");

    int* block_table_slot = block_table_.data() + slot * max_blocks_per_seq_;
    free_blocks_.multipush(using_count_[slot], block_table_slot);
    using_count_[slot] = 0;
}

long BlockManager::maxPrefillBlocks() const {
    return std::min<long>(max_blocks_per_seq_, free_blocks_.capacity() - free_blocks_.emergencyReserve());
}

void BlockManager::syncBlockTableToGPU(int slot) {
    assert(slot == -1 || slot >= 0 && slot < max_sequences_);

    // add proper cuda error handling later....this is just placeholder code for the time being
    cudaError_t err;
    if(slot != -1) {
        size_t offset =  (size_t)slot * max_blocks_per_seq_;
        err = cudaMemcpy(gpu_block_table_ + offset, block_table_.data() + offset, max_blocks_per_seq_ * sizeof(int), cudaMemcpyHostToDevice);
    }
    else {
        err = cudaMemcpy(gpu_block_table_, block_table_.data(), block_table_.size() * sizeof(int), cudaMemcpyHostToDevice);
    }

    assert(err == cudaSuccess && "block table syncing failed");
}
