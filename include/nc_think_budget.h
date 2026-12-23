#pragma once

#include <algorithm>

namespace nc {

// A reply's thinking budget. The session feeds it every token it emits; it counts the tokens inside [THINK] ...
// [/THINK] and says when [/THINK] has to be the next token. Without a budget or the marker ids it never does.
class ThinkBudget {
    int budget_ = 0;
    int open_ = -1;
    int close_ = -1;
    int spent_ = 0;
    bool inside_ = false;
    bool reached_ = false;

public:
    // `inside`: the prompt ends inside an open think block (a continued reply).
    void init(int budget, int open_id, int close_id, bool inside) {
        budget_ = std::max(0, budget);
        open_ = open_id;
        close_ = close_id;
        inside_ = inside;
    }

    int open_id() const { return open_; }
    int close_id() const { return close_; }

    // True when `tok` is the reasoning token that reaches the budget and the reply has room for one more token
    // (`generated` counts `tok`). The caller then makes [/THINK] the next token. A reply with no room ends at
    // max_tokens anyway. The budget closes the reasoning once, as the server's resume did before.
    bool reached(int tok, int generated, int max_tokens) {
        if (open_ < 0 || close_ < 0) return false;
        if (tok == open_) {
            inside_ = true;
            return false;
        }
        if (tok == close_) {
            inside_ = false;
            return false;
        }
        if (!inside_ || budget_ <= 0 || reached_ || ++spent_ < budget_) return false;
        reached_ = true;
        return generated + 1 < max_tokens;
    }
};

} // namespace nc
