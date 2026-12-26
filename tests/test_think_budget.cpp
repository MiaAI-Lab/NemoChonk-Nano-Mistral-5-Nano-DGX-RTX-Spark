// Standalone CPU coverage for the thinking budget the scheduler feeds every emitted token.
#include "nc_think_budget.h"
#include <cassert>
#include <initializer_list>
#include <vector>

namespace {

constexpr int THINK = 34, END = 35, EOS = 2;

// The reply the scheduler emits for a model that would think `think_len` tokens: the tokens up to the one that
// reaches the budget, then [/THINK] in place of the model's next token, then the answer, cut at max_tokens.
std::vector<int> reply(nc::ThinkBudget b, int think_len, int max_tokens, bool inside = false) {
    std::vector<int> model;
    if (!inside) model.push_back(THINK);
    model.insert(model.end(), think_len, 100);
    model.insert(model.end(), {END, 500, 501, EOS});
    std::vector<int> out;
    bool closing = false;
    for (std::size_t i = 0; i < model.size() && static_cast<int>(out.size()) < max_tokens;) {
        int tok = closing ? b.close_id() : model[i];
        if (closing) {
            closing = false;
            while (model[i] != END) ++i;  // the model answers after [/THINK]
        }
        ++i;
        out.push_back(tok);
        closing = b.reached(tok, static_cast<int>(out.size()), max_tokens);
    }
    return out;
}

std::vector<int> think(int n, bool open = true) {
    std::vector<int> v;
    if (open) v.push_back(THINK);
    v.insert(v.end(), n, 100);
    return v;
}

std::vector<int> cat(std::vector<int> a, std::initializer_list<int> b) {
    a.insert(a.end(), b);
    return a;
}

}  // namespace

int main() {
    nc::ThinkBudget off;
    assert(reply(off, 50, 1000) == cat(think(50), {END, 500, 501, EOS}));

    nc::ThinkBudget b;
    b.init(10, THINK, END, false);
    assert(reply(b, 50, 1000) == cat(think(10), {END, 500, 501, EOS}));
    // Below the budget the reply is the model's.
    assert(reply(b, 5, 1000) == cat(think(5), {END, 500, 501, EOS}));
    // With a 13-token cap two tokens follow the budget token: [/THINK] and the answer's first.
    assert(reply(b, 50, 13) == cat(think(10), {END, 500}));
    // With a 12-token cap only one token follows the budget token: the reply ends at the cap anyway, so the model's
    // own token stays, as the server's resume left it.
    assert(reply(b, 50, 12) == think(11));
    // A continued reply starts inside the think block.
    nc::ThinkBudget in;
    in.init(3, THINK, END, true);
    assert(reply(in, 50, 1000, true) == cat(think(3, false), {END, 500, 501, EOS}));
    // Without marker ids the budget never fires.
    nc::ThinkBudget no_ids;
    no_ids.init(3, -1, -1, true);
    assert(reply(no_ids, 8, 1000, true) == cat(think(8, false), {END, 500, 501, EOS}));
    // The budget closes the reasoning once.
    nc::ThinkBudget once;
    once.init(2, THINK, END, false);
    for (int tok : {THINK, 100}) assert(!once.reached(tok, 1, 100));
    assert(once.reached(100, 3, 100));
    for (int tok : {END, THINK, 100, 100, 100}) assert(!once.reached(tok, 4, 100));

    return 0;
}
