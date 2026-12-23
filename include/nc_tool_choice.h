#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace nc {

// Small enough to pass to a kernel by value. Each slot owns its own choices.
struct AllowedTokens {
    static constexpr int capacity = 128;
    int count;
    int ids[capacity];
};

// One or more [TOOL_CALLS] name... [ARGS] token paths, separated by -1
// on the wire. All control IDs come from the frontend's actual vocabulary.
class ToolHeader {
    std::vector<std::vector<int>> paths_;
    std::size_t pos_ = 0;

public:
    bool init(const std::vector<int>& wire, int vocab_size) {
        if (wire.empty() || wire.size() > 67 * AllowedTokens::capacity) return false;
        std::vector<std::vector<int>> paths(1);
        for (int tok : wire) {
            if (tok == -1) {
                if (paths.size() == AllowedTokens::capacity) return false;
                paths.emplace_back();
            } else {
                if (tok < 0 || tok >= vocab_size || paths.back().size() >= 66) return false;
                paths.back().push_back(tok);
            }
        }
        const int start = wire.front(), args = wire.back();
        if (start == args) return false;
        for (const auto& path : paths) {
            if (path.size() < 3 || path.front() != start || path.back() != args) return false;
            for (std::size_t i = 1; i + 1 < path.size(); ++i)
                if (path[i] == start || path[i] == args) return false;
        }
        paths_ = std::move(paths);
        pos_ = 0;
        return true;
    }

    bool active() const { return !paths_.empty(); }

    AllowedTokens allowed() const {
        AllowedTokens out{};
        for (const auto& path : paths_) out.ids[out.count++] = path[pos_];
        std::sort(out.ids, out.ids + out.count);
        out.count = static_cast<int>(std::unique(out.ids, out.ids + out.count) - out.ids);
        return out;
    }

    bool advance(int tok) {
        if (!active()) return true;
        auto end = std::remove_if(paths_.begin(), paths_.end(),
                                  [&](const auto& path) { return path[pos_] != tok; });
        paths_.erase(end, paths_.end());
        if (paths_.empty()) return false;
        // A terminal marker can never appear inside a longer name.
        if (++pos_ == paths_.front().size()) paths_.clear();
        return true;
    }
};

} // namespace nc
