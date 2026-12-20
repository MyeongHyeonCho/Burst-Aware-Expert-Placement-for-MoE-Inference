// Four ranks, single path per directed pair. Rates for each active-flow set
// are precomputed by max-min progressive filling in network.py.
#include <algorithm>
#include <cstddef>
#include <limits>

namespace {
constexpr int pairs[] = {1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14};
constexpr int flows = 12;

double phase(const double* counts, bool reverse, const double* table,
             double scale, double startup) {
    unsigned mask = 0;
    double left[flows];
    for (int k = 0; k < flows; ++k) {
        const int i = pairs[k];
        left[k] = counts[reverse ? (i % 4) * 4 + i / 4 : i];
        if (left[k] > 0) mask |= 1u << k;
    }
    if (!mask) return 0;
    double elapsed = 0;
    while (mask) {
        const double* rates = table + mask * flows;
        double dt = std::numeric_limits<double>::infinity();
        int first = 0;
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            const int k = __builtin_ctz(bits);
            const double time = left[k] / rates[k];
            if (time < dt) {
                dt = time;
                first = k;
            }
        }
        // Saturated messages depart together. Explicitly retire the first
        // finisher even if subtraction would leave a small positive residue.
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            const int k = __builtin_ctz(bits);
            const double old = left[k];
            left[k] -= rates[k] * dt;
            if (k == first || left[k] <= 1e-12 * old) mask &= ~(1u << k);
        }
        elapsed += dt;
    }
    return startup + elapsed * scale;
}
}  // namespace

extern "C" void replay_phases(const double* counts, std::size_t n,
                              const double* table, double scale,
                              double startup, double* out) {
    for (std::size_t w = 0; w < n; ++w) {
        out[w] = phase(counts + 16 * w, false, table, scale, startup);
        out[n + w] = phase(counts + 16 * w, true, table, scale, startup);
    }
}
