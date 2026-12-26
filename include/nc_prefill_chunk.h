#pragma once

#include <algorithm>
#include <vector>

// Prefill chunking and prefix-checkpoint placement for paged KV mode. Free of CUDA so it can be tested on the host.
namespace nc {

constexpr int TEKKEN_INST_TOKEN_ID  = 3;   // Tekken v15 [INST]
constexpr int PREFILL_PAGE_TOKENS   = 256; // Must equal KV_PAGE_TOKENS (checked in engine.cu)

// Prompt position right after the last [INST], where prefill splits to publish an exact turn-boundary
// checkpoint. Returns -1 if there is none, or if it adds less than one KV page over the cached prefix.
inline int turn_checkpoint_pos(const std::vector<int>& prompt_ids, int cached_len) {
    for (int k = static_cast<int>(prompt_ids.size()) - 2; k + 1 - cached_len >= PREFILL_PAGE_TOKENS; --k) {
        if (prompt_ids[k] == TEKKEN_INST_TOKEN_ID) return k + 1;
    }
    return -1;
}

// Length of the next prefill chunk: stops at turn_pos if the chunk would cross it. Otherwise the chunk before
// the final one ends on a KV page boundary, so that it can publish a checkpoint even after an unaligned start.
// If the rest of the prompt fits in one chunk (e.g. a short user turn after turn_pos), there is no such chunk.
inline int next_prefill_chunk_len(int pos, int prompt_len, int chunk_sz, int turn_pos) {
    int cur_len = std::min(chunk_sz, prompt_len - pos);
    if (pos < turn_pos && turn_pos <= pos + cur_len) return turn_pos - pos;
    const int end = pos + cur_len;
    if (end < prompt_len && end + chunk_sz >= prompt_len && cur_len > PREFILL_PAGE_TOKENS) {
        cur_len -= end % PREFILL_PAGE_TOKENS;
    }
    return cur_len;
}

// Whether a chunk that ended at pos publishes an intermediate checkpoint: at the turn boundary, or at the
// last page-aligned chunk end before the final chunk. The end of the prompt is always published separately.
inline bool is_intermediate_checkpoint(int pos, int prompt_len, int chunk_sz, int turn_pos) {
    if (pos >= prompt_len) return false;
    return pos == turn_pos || (pos + chunk_sz >= prompt_len && pos % PREFILL_PAGE_TOKENS == 0);
}

} // namespace nc
