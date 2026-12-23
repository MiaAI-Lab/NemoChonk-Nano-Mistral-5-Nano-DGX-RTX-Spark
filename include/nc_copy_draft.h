#pragma once

namespace nc {

// A lane may verify this many copied drafts in one pass. MTP drafts stay at 3.
constexpr int LONG_COPY_MAX   = 7;
constexpr int LONG_COPY_MATCH = 12; // the longest suffix match the drafter reports
constexpr int WIN_STRIDE      = LONG_COPY_MAX + 1; // tokens per lane in the verify window

// Depth of a copy the allocator admitted at chosen_k. Long copies are all of
// one length, so they add one captured graph shape, and need:
//   - one decoding lane: more rows would slow the other sessions
//   - a full suffix match, after a copy that was accepted whole
//   - limit tokens to copy (found) and to write (room)
inline int long_copy_depth(int limit, int lanes, int mtp_k, int chosen_k,
                           int found, int match_len, bool last_copy_whole, int room)
{
    if (limit > LONG_COPY_MAX) limit = LONG_COPY_MAX;
    const bool admitted = chosen_k > 0 && chosen_k == mtp_k;
    if (limit <= 3 || lanes != 1 || mtp_k != 3 || !admitted) return chosen_k;
    if (match_len < LONG_COPY_MATCH || !last_copy_whole)     return chosen_k;
    return (found >= limit && room >= limit) ? limit : chosen_k;
}

} // namespace nc
