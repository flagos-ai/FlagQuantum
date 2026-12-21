#include <algorithm>
#include <gmpxx.h>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

// Optional CPU prefix for small, balanced MPS forward retries.
// Build with C++17 and GMP. Each scalar carries its own precision.
namespace {
template <int bits> struct Solver {
  struct R : mpf_class {
    R(double x = 0) : mpf_class(x, bits) {}
    template <class T> R(const __gmp_expr<mpf_t, T> &x) : mpf_class(x, bits) {}
  };
  struct Z {
    R r, i;
    Z(R x = 0, R y = 0) : r(x), i(y) {}
    Z conj() const { return Z(r, -i); }
    R norm() const { return r * r + i * i; }
    bool zero() const { return r == 0 && i == 0; }
    Z operator+(const Z &b) const { return {r + b.r, i + b.i}; }
    Z operator-(const Z &b) const { return {r - b.r, i - b.i}; }
    Z operator*(const Z &b) const {
      return {r * b.r - i * b.i, r * b.i + i * b.r};
    }
    Z operator*(const R &x) const { return {r * x, i * x}; }
  };
  struct M {
    int h, w;
    std::vector<Z> d;
    M(int a, int b) : h(a), w(b), d(a * b) {}
    Z &at(int i, int j) { return d[i * w + j]; }
    M adj() {
      M a(w, h);
      for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++)
          a.at(j, i) = at(i, j).conj();
      return a;
    }
  };
  int cap;
  R eps;
  std::vector<M> sites;
  double *tails;
  int count = 0;
  Solver(int n, int k, double *t)
      : cap(k), eps(1), sites(n, M(2, 1)), tails(t) {
    eps >>= bits - 12;
    for (auto &x : sites)
      x.at(0, 0) = Z(1);
  }
  // Reuse fixed-precision scratch storage within one solve. Keep each
  // product separate to preserve the order of the GMP arithmetic.
  struct Scratch {
    R x, y, real, imag;
    void add_norm(R &sum, const Z &z) {
      mpf_mul(x.get_mpf_t(), z.r.get_mpf_t(), z.r.get_mpf_t());
      mpf_mul(y.get_mpf_t(), z.i.get_mpf_t(), z.i.get_mpf_t());
      mpf_add(real.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
      sum += real;
    }
    void product(const Z &a, const Z &b, bool conjugate) {
      mpf_mul(x.get_mpf_t(), a.r.get_mpf_t(), b.r.get_mpf_t());
      mpf_mul(y.get_mpf_t(), a.i.get_mpf_t(), b.i.get_mpf_t());
      if (conjugate)
        mpf_add(real.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
      else
        mpf_sub(real.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
      mpf_mul(x.get_mpf_t(), a.r.get_mpf_t(), b.i.get_mpf_t());
      mpf_mul(y.get_mpf_t(), a.i.get_mpf_t(), b.r.get_mpf_t());
      if (conjugate)
        mpf_sub(imag.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
      else
        mpf_add(imag.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
    }
    void accumulate(Z &sum, const Z &a, const Z &b, bool conjugate = false) {
      product(a, b, conjugate);
      sum.r += real;
      sum.i += imag;
    }
    void mix(R &u, R &v, const R &q, const R &c, const R &s) {
      mpf_mul(x.get_mpf_t(), u.get_mpf_t(), s.get_mpf_t());
      mpf_mul(y.get_mpf_t(), q.get_mpf_t(), c.get_mpf_t());
      mpf_add(v.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
      mpf_mul(x.get_mpf_t(), u.get_mpf_t(), c.get_mpf_t());
      mpf_mul(y.get_mpf_t(), q.get_mpf_t(), s.get_mpf_t());
      mpf_sub(u.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
    }
  } scratch;
  void rotate(M &x, int a, int b, const R &c, const R &s, const Z &phase) {
    for (int j = 0; j < x.h; j++) {
      auto &u = x.at(j, a), &v = x.at(j, b);
      if (u.zero() && v.zero())
        continue;
      scratch.product(v, phase, false);
      scratch.mix(u.r, v.r, scratch.real, c, s);
      scratch.mix(u.i, v.i, scratch.imag, c, s);
    }
  }
  std::pair<M, M> split(M x) {
    if (x.w > x.h) {
      auto p = split(x.adj());
      return {p.second.adj(), p.first.adj()};
    }
    int n = x.w, k = std::min(n, cap);
    M v(n, n);
    R scale = 0;
    for (int i = 0; i < n; i++)
      v.at(i, i) = Z(1);
    for (auto &z : x.d)
      scratch.add_norm(scale, z);
    // Bound the residual inner product for Jacobi convergence only.
    // All nonzero column norms remain eligible, however small.
    R limit = eps * eps * scale;
    std::vector<R> norms(n);
    auto refresh = [&](int col) {
      auto &value = norms[col];
      mpf_set_ui(value.get_mpf_t(), 0);
      for (int j = 0; j < x.h; j++)
        scratch.add_norm(value, x.at(j, col));
    };
    for (int col = 0; col < n; col++)
      refresh(col);
    Z dot;
    for (int it = 0; it < 60; it++) {
      bool changed = false;
      for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++) {
          const R &aa = norms[a], &bb = norms[b];
          mpf_set_ui(dot.r.get_mpf_t(), 0);
          mpf_set_ui(dot.i.get_mpf_t(), 0);
          for (int j = 0; j < x.h; j++) {
            auto &u = x.at(j, a), &w = x.at(j, b);
            if (!u.zero() && !w.zero())
              scratch.accumulate(dot, u, w, true);
          }
          R g2 = dot.norm();
          if (g2 <= limit * (aa + bb))
            continue;
          R g = sqrt(g2), tau = (bb - aa) / (2 * g);
          R t = (tau < 0 ? -1 : 1) / (abs(tau) + sqrt(1 + tau * tau));
          R c = 1 / sqrt(1 + t * t), s = c * t;
          Z phase = dot.conj() * R(1 / g);
          rotate(x, a, b, c, s, phase);
          rotate(v, a, b, c, s, phase);
          // Only these columns changed. Recompute from the actual entries
          // instead of updating the norms by a rounded rotation formula.
          refresh(a);
          refresh(b);
          changed = true;
        }
      if (!changed)
        break;
      if (it == 59)
        throw std::runtime_error("Jacobi");
    }
    std::vector<int> ix(n);
    std::iota(ix.begin(), ix.end(), 0);
    std::stable_sort(ix.begin(), ix.end(),
                     [&](int a, int b) { return norms[a] > norms[b]; });
    R loss = 0;
    for (int j = k; j < n; j++)
      loss += norms[ix[j]];
    tails[count++] = loss.get_d();
    M left(x.h, k), right(k, n);
    for (int j = 0; j < k; j++) {
      int a = ix[j];
      if (norms[a] == 0)
        continue;
      R root = sqrt(sqrt(norms[a])), inv = 1 / root;
      for (int i = 0; i < x.h; i++)
        left.at(i, j) = x.at(i, a) * inv;
      for (int i = 0; i < n; i++)
        right.at(j, i) = v.at(i, a).conj() * root;
    }
    return {std::move(left), std::move(right)};
  }
  // Site storage is (left * physical, right). Refactor across the
  // balanced pivot and reinterpret the right factor as a site.
  void two(int i, const Z *op, bool reverse = false) {
    M &a = sites[i], &b = sites[i + 1];
    int l = a.h / 2, r = b.w;
    M x(2 * l, 2 * r);
    for (int j = 0; j < l; j++)
      for (int k = 0; k < r; k++) {
        Z pair[4];
        for (int t = 0; t < a.w; t++)
          for (int p = 0; p < 2; p++)
            for (int q = 0; q < 2; q++) {
              auto &u = a.at(2 * j + p, t), &v = b.at(2 * t + q, k);
              if (!u.zero() && !v.zero())
                scratch.accumulate(pair[2 * p + q], u, v);
            }
        int flip[] = {0, 2, 1, 3};
        for (int p = 0; p < 4; p++) {
          Z &z = x.at(2 * j + p / 2, (p % 2) * r + k);
          if (!op)
            z = pair[flip[p]];
          else
            for (int q = 0; q < 4; q++) {
              auto &f =
                  op[4 * (reverse ? flip[p] : p) + (reverse ? flip[q] : q)];
              if (!f.zero())
                scratch.accumulate(z, f, pair[q]);
            }
        }
      }
    auto out = split(std::move(x));
    a = std::move(out.first);
    b = std::move(out.second);
    b.h *= 2;
    b.w /= 2;
  }
  void gate(int a, int b, const double *data, int cut) {
    Z op[16];
    for (int i = 0; i < (b < 0 ? 4 : 16); i++)
      op[i] = Z(data[2 * i], data[2 * i + 1]);
    if (b < 0) {
      M &x = sites[a];
      for (int i = 0; i < x.h; i += 2)
        for (int j = 0; j < x.w; j++) {
          Z u = x.at(i, j), v = x.at(i + 1, j);
          x.at(i, j) = op[0] * u + op[1] * v;
          x.at(i + 1, j) = op[2] * u + op[3] * v;
        }
      return;
    }
    int lo = std::min(a, b), hi = std::max(a, b), mid = (lo + hi) / 2;
    for (int i = lo; i < mid; i++)
      two(i, nullptr);
    if (cut == 1)
      return;
    for (int i = hi - 1; i > mid; i--)
      two(i, nullptr);
    two(mid, op, a > b);
    if (cut == 2)
      return;
    for (int i = mid + 1; i < hi; i++)
      two(i, nullptr);
    for (int i = mid - 1; i >= lo; i--)
      two(i, nullptr);
  }
};
template <int bits>
int run(int n, int cap, int end, const int *ws, const double *ops, int cut,
        double *out, int *dims, double *tails) {
  Solver<bits> s(n, cap, tails);
  for (int j = 0; j < end; j++)
    s.gate(ws[2 * j], ws[2 * j + 1], ops + 32 * j, j == end - 1 ? cut : 0);
  for (auto &m : s.sites) {
    *dims++ = m.w;
    for (auto &z : m.d) {
      *out++ = z.r.get_d();
      *out++ = z.i.get_d();
    }
  }
  return s.count;
}
} // namespace
extern "C" int fq_prefix_v1(int n, int cap, int end, const int *ws,
                            const double *ops, int cut, double *out, int *dims,
                            double *tails, int digits) {
  if (n < 2 || n > 1024 || end < 1 || end > 65536 || cap < 2 ||
      (cap > 8 && cap != 16) ||
      (cut != 1 && cut != 2) || (digits != 48 && digits != 96))
    return -1;
  for (int j = 0; j < end; j++) {
    int a = ws[2 * j], b = ws[2 * j + 1];
    if (a < 0 || a >= n || b < -1 || b >= n || a == b)
      return -1;
  }
  try {
    return digits == 48 ? run<176>(n, cap, end, ws, ops, cut, out, dims, tails)
                        : run<336>(n, cap, end, ws, ops, cut, out, dims, tails);
  } catch (...) {
    return -1;
  }
}
