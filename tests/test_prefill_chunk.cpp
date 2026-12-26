// Standalone CPU coverage for prefill chunk splits and prefix-checkpoint placement.
#undef NDEBUG
#include "nc_prefill_chunk.h"
#include <cassert>
#include <random>
#include <vector>

using Tokens = std::vector<int>;

static const int INST = nc::TEKKEN_INST_TOKEN_ID;
static const int INST_END = 4;

static void append(Tokens& out, int count, int tok) { out.insert(out.end(), count, tok); }

struct Prefill {
    Tokens chunks;       // Length of each forward pass
    Tokens checkpoints;  // Published prefix lengths, including the end of the prompt
};

// Same loop as the scheduler's single-slot prefill path. The scheduler picks the chunk size again for every
// chunk, depending on whether other requests are decoding, so this cycles through `sizes`.
static Prefill prefill_switching(const Tokens& prompt, const Tokens& sizes, int cached) {
    Prefill out;
    const int n = static_cast<int>(prompt.size());
    const int turn_pos = nc::turn_checkpoint_pos(prompt, cached);
    int pos = cached;
    while (pos < n) {
        const int chunk_sz = sizes[out.chunks.size() % sizes.size()];
        const int len = nc::next_prefill_chunk_len(pos, n, chunk_sz, turn_pos);
        assert(len >= 1 && len <= chunk_sz && pos + len <= n);
        pos += len;
        out.chunks.push_back(len);
        if (nc::is_intermediate_checkpoint(pos, n, chunk_sz, turn_pos)) out.checkpoints.push_back(pos);
    }
    out.checkpoints.push_back(n);
    return out;
}

static Prefill prefill(const Tokens& prompt, int chunk_sz, int cached = 0) {
    return prefill_switching(prompt, Tokens{chunk_sz}, cached);
}

// System prompt of `sys` tokens, then one user turn: a document and a question.
static Tokens chat(int sys, int doc, int question, int question_tok) {
    Tokens p;
    append(p, sys, 100);
    append(p, 1, INST);
    append(p, doc, 70);
    append(p, question, question_tok);
    append(p, 1, INST_END);
    return p;
}

static void test_turn_position() {
    assert(nc::turn_checkpoint_pos({}, 0) == -1);
    assert(nc::turn_checkpoint_pos({INST}, 0) == -1);
    assert(nc::turn_checkpoint_pos(Tokens(1000, 9), 0) == -1);

    // The boundary must add at least one page over what is already cached.
    assert(nc::turn_checkpoint_pos(chat(254, 0, 10, 80), 0) == -1);
    assert(nc::turn_checkpoint_pos(chat(255, 0, 10, 80), 0) == 256);
    assert(nc::turn_checkpoint_pos(chat(1255, 0, 10, 80), 1000) == 1256);
    assert(nc::turn_checkpoint_pos(chat(1254, 0, 10, 80), 1000) == -1);

    // An [INST] that ends the prompt is covered by the end-of-prompt checkpoint.
    Tokens p(1000, 9);
    p[999] = INST;
    assert(nc::turn_checkpoint_pos(p, 0) == -1);
    // The last boundary wins.
    p[998] = INST;
    p[500] = INST;
    assert(nc::turn_checkpoint_pos(p, 0) == 999);
}

// A shared 16K system prompt whose [INST] sits just before a 4096-token chunk end.
static void test_shared_system_prompt() {
    const Prefill r = prefill(chat(16382, 0, 1, 50), 4096);
    assert((r.checkpoints == Tokens{16383, 16385}));
    assert((r.chunks == Tokens{4096, 4096, 4096, 4095, 2}));

    // The follow-up request resumes there and adds only its own final checkpoint.
    const Prefill next = prefill(chat(16382, 0, 2048, 60), 4096, 16383);
    assert((next.chunks == Tokens{2049}));
    assert((next.checkpoints == Tokens{18432}));
}

// The split must not cost a long document in the user turn its page-aligned checkpoint. This needs more than
// one chunk after [INST]: a shorter document only has the turn boundary to resume from.
static void test_shared_document_in_user_turn() {
    assert((prefill(chat(100, 10000, 30, 80), 4096).checkpoints == Tokens{8192, 10132}));
    assert((prefill(chat(300, 10000, 30, 80), 4096).checkpoints == Tokens{301, 8448, 10332}));
    assert((prefill(chat(2000, 10000, 30, 80), 4096).checkpoints == Tokens{2001, 9984, 12032}));
    assert((prefill(chat(4999, 3999, 1, 80), 4096).checkpoints == Tokens{5000, 9001}));
}

// Page alignment must not shorten every chunk when the chunk size is not a multiple of the page size.
static void test_pass_count() {
    const Tokens p(60000, 9);
    assert(prefill(p, 4096).chunks.size() == 15);
    assert(prefill(p, 1024).chunks.size() == 59);
    assert(prefill(p, 1000).chunks.size() == 61);
}

// Other requests can start or stop decoding in the middle of a prefill.
static void test_chunk_size_switch() {
    const Tokens p(8000, 9);
    assert((prefill_switching(p, Tokens{4096, 1024, 1024, 1024}, 0).checkpoints == Tokens{4096, 7168, 8000}));
    assert((prefill_switching(p, Tokens{1024, 4096}, 0).checkpoints == Tokens{5120, 8000}));
}

// A cold multi-turn chat must not flood the prefix LRU with one checkpoint per chunk.
static void test_long_multi_turn_chat() {
    Tokens p;
    append(p, 1000, 100);
    for (int turn = 0; turn < 128; ++turn) {
        append(p, 1, INST);
        append(p, 200, 70);
        append(p, 1, INST_END);
        append(p, 299, 90);
    }
    append(p, 1, INST);
    append(p, 50, 55);
    append(p, 1, INST_END);
    assert((prefill(p, 4096).checkpoints == Tokens{61440, 65129, 65180}));
    assert((prefill(p, 1024).checkpoints == Tokens{64512, 65129, 65180}));
}

// Resuming just before [INST] must not spend a forward pass on a couple of tokens.
static void test_follow_up_turn() {
    Tokens p;
    append(p, 1405, 90);
    append(p, 1, INST);
    append(p, 400, 71);
    append(p, 1, INST_END);
    const Prefill r = prefill(p, 4096, 1404);
    assert((r.chunks == Tokens{403}));
    assert((r.checkpoints == Tokens{1807}));
}

// A fully cached prompt has nothing to prefill.
static void test_exact_hit() {
    const Tokens p = chat(2000, 0, 10, 80);
    const int n = static_cast<int>(p.size());
    assert(nc::next_prefill_chunk_len(n, n, 4096, nc::turn_checkpoint_pos(p, n)) == 0);
}

// Checks that hold for any prompt. `max_checkpoints` includes the one at the end of the prompt.
static void check_prefill(const Prefill& r, int n, int cached, int turn_pos, int max_checkpoints) {
    int covered = cached;
    for (int len : r.chunks) covered += len;
    assert(covered == n);
    assert(static_cast<int>(r.checkpoints.size()) <= max_checkpoints);
    bool published_turn = false;
    int prev = cached;
    for (int c : r.checkpoints) {
        assert(c > prev || (c == n && cached == n));
        prev = c;
        if (c == turn_pos) published_turn = true;
        else assert(c == n || c % nc::PREFILL_PAGE_TOKENS == 0);
    }
    assert(published_turn == (turn_pos >= 0));
}

static void test_random_prompts() {
    std::mt19937 rng(1);
    const Tokens chunk_sizes = {64, 256, 512, 1000, 1024, 2048, 4096};
    for (int i = 0; i < 5000; ++i) {
        const int n = 1 + static_cast<int>(rng() % 12000);
        Tokens p(n, 9);
        const int turns = static_cast<int>(rng() % 20);
        for (int t = 0; t < turns; ++t) p[rng() % n] = INST;
        const int cached = (rng() % 2) ? static_cast<int>(rng() % (n + 1)) : 0;
        const int turn_pos = nc::turn_checkpoint_pos(p, cached);
        const int chunk_sz = chunk_sizes[i % 7];

        // At most one page-aligned, one turn-boundary and one end-of-prompt checkpoint.
        const Prefill r = prefill(p, chunk_sz, cached);
        check_prefill(r, n, cached, turn_pos, 3);
        // The split and the alignment cost at most one extra pass each.
        assert(static_cast<int>(r.chunks.size()) <= (n - cached + chunk_sz - 1) / chunk_sz + 2);

        // Each of the two chunk sizes can add its own page-aligned checkpoint.
        Tokens sizes;
        for (int k = 0; k < 16; ++k) sizes.push_back((rng() % 2) ? 1024 : 4096);
        check_prefill(prefill_switching(p, sizes, cached), n, cached, turn_pos, 4);
    }
}

int main() {
    test_turn_position();
    test_shared_system_prompt();
    test_shared_document_in_user_turn();
    test_pass_count();
    test_chunk_size_switch();
    test_long_multi_turn_chat();
    test_follow_up_turn();
    test_exact_hit();
    test_random_prompts();
}
