#ifndef ALBANY_EXACT_SUM_HPP
#define ALBANY_EXACT_SUM_HPP

// Order-independent summation for reproducible assembly.
//
// The residual and Jacobian are sums of element contributions. In floating
// point the value of such a sum depends on the order of the additions, and in
// parallel that order depends on the partition: each rank adds the
// contributions of its own elements, and the owner of a shared row then adds
// the partial sums of the ranks that share it. Serial and parallel runs, or
// runs on different numbers of ranks, then differ in the last bits.
//
// ExactSum removes that dependence. Each contribution x is split into K
// chunks on a fixed grid of powers of two:
//
//   x = sum_k c_k * 2^(L + B*k) + remainder,   |c_k| < 2^B, c_k integer,
//
// where the remainder (|remainder| < 2^L) is dropped. The chunks are stored as
// doubles, and are added chunk by chunk. A double holds every integer below
// 2^53 exactly, so as long as fewer than 2^(53-B) contributions are added into
// one entry, all those additions are exact: they give the same result in any
// order, within a rank and across ranks in the Export. combine() then turns
// the chunk sums of an entry into one double, in a fixed order. The result is
// the same, bit for bit, for any partition, element order or thread count.
//
// Range: contributions must satisfy |x| < 2^(L + B*K) = 2^108 (about 3e32).
// Parts below 2^L = 2^-102 (about 2e-31) are dropped. A larger contribution,
// which only a diverging Newton iteration produces, is turned into an
// infinity of the same sign: the entry is then not finite on any partition,
// the solver fails the step, and the time step is cut, the same way on any
// number of ranks.

#include <cmath>
#include <cstdint>

#include "Kokkos_Core.hpp"
#include "Teuchos_ArrayView.hpp"
#include "Teuchos_Comm.hpp"
#include "Teuchos_CommHelpers.hpp"

namespace Albany {
namespace ExactSum {

constexpr int K = 7;     // number of chunks
constexpr int B = 30;    // bits per chunk
constexpr int L = -102;  // exponent of the lowest chunk

// Largest number of contributions that can be added into one entry without
// losing exactness: a chunk sum must stay below 2^53.
constexpr long long max_terms = 1LL << (53 - B);

// Split x into its K chunks.
KOKKOS_INLINE_FUNCTION
void
split(double const x, double c[K])
{
  double const limit = std::ldexp(1.0, L + B * K);
  if (!(std::fabs(x) < limit)) {
    // NaN, infinity, or out of range: carry a non-finite value so that the
    // combined value is not finite. Sums of infinities and NaNs do not depend
    // on the order of the additions.
    double const v = std::isnan(x) ? x : (x > 0.0 ? Kokkos::Experimental::infinity_v<double> : -Kokkos::Experimental::infinity_v<double>);
    for (int k = 0; k < K; ++k) c[k] = v;
    return;
  }
  double r = x;
  for (int k = K - 1; k >= 0; --k) {
    // Multiplying by a power of two, truncating, and removing the part taken
    // are all exact operations here.
    double const q = std::trunc(std::ldexp(r, -(L + B * k)));
    c[k]           = q;
    r -= std::ldexp(q, L + B * k);
  }
}

// Turn the chunk sums of one entry into a double. The result depends only on
// the values of S, not on how they were accumulated.
inline double
combine(double const S[K])
{
  for (int k = 0; k < K; ++k) {
    if (!std::isfinite(S[k])) {
      double v = 0.0;
      for (int j = 0; j < K; ++j) v += S[j];
      return v;
    }
  }
  // Normalize: move carries up so that every chunk but the top one is in
  // [0, 2^B). Integer arithmetic, so exact. The sign of the total is then the
  // sign of the top chunk.
  std::int64_t const base = std::int64_t(1) << B;
  auto const normalize = [base](std::int64_t s[K]) {
    for (int k = 0; k < K - 1; ++k) {
      std::int64_t q = s[k] / base;
      if (s[k] - q * base < 0) --q;  // floor division
      s[k] -= q * base;
      s[k + 1] += q;
    }
  };
  std::int64_t s[K];
  for (int k = 0; k < K; ++k) s[k] = static_cast<std::int64_t>(S[k]);
  normalize(s);
  // For a negative total, work with its magnitude, so that all chunks are
  // non-negative and nothing cancels when they are added below.
  bool const negative = s[K - 1] < 0;
  if (negative) {
    for (int k = 0; k < K; ++k) s[k] = -static_cast<std::int64_t>(S[k]);
    normalize(s);
  }
  // Add from the lowest chunk to the highest in extended precision, and round
  // once to double.
  long double v = 0.0L;
  for (int k = 0; k < K; ++k) v += std::ldexp(static_cast<long double>(s[k]), L + B * k);
  return negative ? -static_cast<double>(v) : static_cast<double>(v);
}

// Sum the values of all ranks. The result is the same, bit for bit, for any
// distribution of the values over the ranks. Each rank adds its chunks in
// 64-bit integers and moves the carries up, so that every chunk but the top
// one is below 2^B; the MPI sum of those chunks is then exact for fewer than
// 2^(53-B) ranks.
inline double
sumAll(Teuchos::Comm<int> const& comm, Teuchos::ArrayView<double const> const values)
{
  std::int64_t acc[K] = {0};
  bool         finite = true;
  double       naninf = 0.0;
  for (double const x : values) {
    if (!std::isfinite(x)) {
      finite = false;
      naninf += x;
      continue;
    }
    double c[K];
    split(x, c);
    if (!std::isfinite(c[0])) {  // out of range
      finite = false;
      naninf += c[0];
      continue;
    }
    for (int k = 0; k < K; ++k) acc[k] += static_cast<std::int64_t>(c[k]);
  }
  std::int64_t const base = std::int64_t(1) << B;
  for (int k = 0; k < K - 1; ++k) {
    std::int64_t q = acc[k] / base;
    if (acc[k] - q * base < 0) --q;
    acc[k] -= q * base;
    acc[k + 1] += q;
  }
  double local[K + 1], global[K + 1];
  for (int k = 0; k < K; ++k) local[k] = static_cast<double>(acc[k]);
  local[K] = finite ? 0.0 : naninf;
  Teuchos::reduceAll<int, double>(comm, Teuchos::REDUCE_SUM, K + 1, local, global);
  if (global[K] != 0.0 || !std::isfinite(global[K])) return global[K];
  return combine(global);
}

}  // namespace ExactSum
}  // namespace Albany

#endif  // ALBANY_EXACT_SUM_HPP
