// Standalone CPU coverage for the state passed to the CUDA mask.
#include "nc_tool_choice.h"
#include <cassert>
#include <initializer_list>

static void expect(const nc::ToolHeader& h, std::initializer_list<int> ids) {
    auto a = h.allowed();
    assert(std::equal(a.ids, a.ids + a.count, ids.begin(), ids.end()));
}

int main() {
    nc::ToolHeader h;
    assert(!h.active());
    assert(h.advance(4));
    for (const std::vector<int>& wire : std::vector<std::vector<int>>{
             {}, {9, 32}, {9, 77, 32, -1}, {9, -2, 32}, {9, 256, 32},
             {9, 77, 32, -1, 9, 88, 31}, {9, 77, 32, 88, 32}}) {
        assert(!h.init(wire, 256));
    }
    // One name prefixes a second. The model can either end it or continue.
    assert(h.init({9, 77, 88, 32, -1, 9, 77, 32, -1, 9, 42, 32}, 256));
    expect(h, {9});
    assert(h.advance(9));
    expect(h, {42, 77});
    assert(h.advance(77));
    expect(h, {32, 88});
    auto other = h;
    assert(other.advance(32) && !other.active());
    assert(h.advance(88));
    expect(h, {32});
    assert(h.advance(32) && !h.active());
    assert(h.advance(123));  // Unconstrained arguments
    assert(h.init({9, 77, 32}, 256));
    assert(h.advance(9) && !h.advance(42));
    std::vector<int> many;
    for (int id = 100; id < 228; ++id) {
        if (!many.empty()) many.push_back(-1);
        many.insert(many.end(), {9, id, 32});
    }
    assert(h.init(many, 256) && h.advance(9));
    assert(h.allowed().count == 128);
    many.insert(many.end(), {-1, 9, 228, 32});
    assert(!h.init(many, 256));
}
