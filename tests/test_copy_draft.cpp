#include "nc_copy_draft.h"

#include <cstdio>

int main() {
    int failed = 0;
    auto expect = [&](const char* name, int got, int want) {
        if (got == want) return;
        std::printf("FAIL %s: got %d, want %d\n", name, got, want);
        ++failed;
    };
    using nc::long_copy_depth;
    //                                          limit lanes mtp k found match whole room
    expect("long",             long_copy_depth(7, 1, 3, 3, 7, 12, true, 100), 7);
    expect("shorter limit",    long_copy_depth(5, 1, 3, 3, 7, 12, true, 100), 5);
    expect("limit is clamped", long_copy_depth(99, 1, 3, 3, 99, 12, true, 100), 7);
    expect("off",              long_copy_depth(0, 1, 3, 3, 7, 12, true, 100), 3);
    expect("negative limit",   long_copy_depth(-1, 1, 3, 3, 7, 12, true, 100), 3);
    expect("two lanes",        long_copy_depth(7, 2, 3, 3, 7, 12, true, 100), 3);
    expect("lower --mtp",      long_copy_depth(7, 1, 2, 2, 7, 12, true, 100), 2);
    expect("not admitted",     long_copy_depth(7, 1, 3, 0, 7, 12, true, 100), 0);
    expect("cut by allocator", long_copy_depth(7, 1, 3, 2, 7, 12, true, 100), 2);
    expect("weak match",       long_copy_depth(7, 1, 3, 3, 7, 11, true, 100), 3);
    expect("last copy missed", long_copy_depth(7, 1, 3, 3, 7, 12, false, 100), 3);
    expect("few tokens left",  long_copy_depth(7, 1, 3, 3, 6, 12, true, 100), 3);
    expect("no room",          long_copy_depth(7, 1, 3, 3, 7, 12, true, 6), 3);
    expect("just enough room", long_copy_depth(7, 1, 3, 3, 7, 12, true, 7), 7);
    if (!failed) std::puts("copy draft: ok");
    return failed != 0;
}
