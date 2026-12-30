// Sparse Pauli readout for the limited-API CPU extension.
#pragma once
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fq_sparse {
using Word = std::uint64_t;

// Native-endian layout shared with _native_program. Read via memcpy so Python
// bytes need no alignment. Only local shifts are used for array indexing.
struct Gate {
  std::uint16_t a, b;
  std::uint8_t rotation, overlap, padding[2], delta[16];
  double factor[16], branch[16];
  Word change[32];
};
static_assert(sizeof(Gate) == 536);

struct Result {
  double expectation = 0;
  double loss = 0;
  size_t count = 0;
};

template <size_t N>
struct Term {
  std::array<Word, N> key{};
  double weight = 1;
};

template <size_t N>
void prune(std::vector<Term<N>>& terms, double cutoff, size_t cap,
           double allowance, double& loss) {
  if (terms.size() > cap || allowance > 0) {
    std::vector<size_t> order(terms.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
      double x = std::abs(terms[i].weight), y = std::abs(terms[j].weight);
      return allowance > 0 ? x < y : x > y;
    });
    double prefix = 0;
    for (size_t i = 0; i < order.size(); ++i) {
      double& w = terms[order[i]].weight;
      prefix += std::abs(w);
      if (allowance > 0 ? prefix <= allowance : i >= cap) {
        loss += std::abs(w);
        w = 0;
      }
    }
  }
  terms.erase(std::remove_if(terms.begin(), terms.end(), [&](const auto& t) {
    if (std::abs(t.weight) < cutoff) {
      loss += std::abs(t.weight);
      return true;
    }
    return t.weight == 0;
  }), terms.end());
}

template <size_t N>
Result propagate(const char* initial, size_t bytes, const std::vector<Gate>& gates,
                 size_t remaining, double cutoff, size_t cap, double budget) {
  std::vector<Term<N>> terms(1);
  std::memcpy(terms[0].key.data(), initial, bytes);
  Result result;
  size_t last = gates.size();
  // A final run of one-wire Cliffords only changes which local axis
  // contributes to <0|P|0> and its sign. Fold it into two bit masks.
  std::array<Word, N> low{}, high{}, negative{};
  low.fill(0x5555555555555555ULL);
  while (last && !gates[last-1].rotation && gates[last-1].a == gates[last-1].b) {
    const Gate& g = gates[--last];
    const size_t k = g.a / 64, s = g.a % 64;
    const Word bit = Word{1} << s;
    unsigned axis = ((high[k] & bit) ? 1 : 0) | ((low[k] & bit) ? 2 : 0);
    for (unsigned x = 1; x <= 3; ++x) {
      const unsigned d = g.delta[5*x];
      if ((x ^ (d & 3) ^ (d >> 2)) != axis) continue;
      low[k] = (low[k] & ~bit) | ((x & 2) ? bit : 0);
      high[k] = (high[k] & ~bit) | ((x & 1) ? bit : 0);
      if (g.factor[5*x] < 0) negative[k] ^= bit;
      break;
    }
  }
  for (size_t i = 0; i < last && !terms.empty(); ++i) {
    const Gate& g = gates[i];
    const size_t a = g.a / 64, b = g.b / 64;
    const unsigned sa = g.a % 64, sb = g.b % 64;
    const size_t n = terms.size();
    if (g.rotation) terms.reserve(2*n);
    bool zeros = false;
    for (size_t j = 0; j < n; ++j) {
      auto& t = terms[j];
      const unsigned x = ((t.key[a] >> sa) & 3) | (((t.key[b] >> sb) & 3) << 2);
      if (g.rotation) {
        double w = t.weight * g.branch[x];
        if (w != 0) {
          // Fixed-size contiguous XOR lets the compiler vectorize wide keys.
          terms.emplace_back();
          auto& other = terms.back();
          for (size_t k = 0; k < N; ++k) other.key[k] = t.key[k] ^ g.change[k];
          other.weight = w;
        }
        zeros |= (t.weight *= g.factor[x]) == 0;
      } else {
        Word d = g.delta[x];
        t.key[a] ^= (d & 3) << sa;
        t.key[b] ^= (d >> 2) << sb;
        t.weight *= g.factor[x];
      }
    }
    if (!g.rotation) continue;
    if (g.overlap) {
      std::sort(terms.begin(), terms.end(), [](const auto& l, const auto& r) {
        return std::lexicographical_compare(l.key.rbegin(), l.key.rend(),
                                            r.key.rbegin(), r.key.rend());
      });
      // XOR is bijective. Each key occurs at most twice.
      for (size_t j = 1; j < terms.size(); ++j) {
        if (terms[j-1].key == terms[j].key) {
          terms[j-1].weight += terms[j].weight;
          terms[j].weight = 0;
          zeros = true;
        }
      }
    }
    const double allowance = budget > 0 && !cutoff && cap == SIZE_MAX
                                 ? (budget - result.loss) / remaining : 0;
    --remaining;
    if (zeros || cutoff || terms.size() > cap || allowance > 0) {
      prune(terms, cutoff, cap, allowance, result.loss);
      if (budget >= 0 && result.loss > budget) break;
    }
  }
  result.count = terms.size();
  for (const auto& t : terms) {
    Word off = 0, sign = 0;
    for (size_t k = 0; k < N; ++k) {
      Word x = t.key[k], z = x >> 1;
      off |= (x & low[k]) ^ (z & high[k]);
      sign ^= (x | z) & negative[k];
    }
    if (off) continue;
    bool minus = false;
    while (sign) {
      sign &= sign - 1;
      minus = !minus;
    }
    result.expectation += minus ? -t.weight : t.weight;
  }
  return result;
}

inline PyObject* readout(PyObject*, PyObject* args) {
  PyObject *program, *key;
  double cutoff, budget;
  Py_ssize_t limit;
  if (!PyArg_ParseTuple(args, "SSdnd", &program, &key, &cutoff, &limit, &budget))
    return nullptr;
  char *data, *initial;
  Py_ssize_t length, bytes;
  if (PyBytes_AsStringAndSize(program, &data, &length) < 0 ||
      PyBytes_AsStringAndSize(key, &initial, &bytes) < 0) return nullptr;
  if (length % sizeof(Gate) || bytes <= 0 || bytes > 256 || bytes % 8 || limit < 0) {
    PyErr_SetString(PyExc_ValueError, "Invalid sparse program dimensions");
    return nullptr;
  }
  try {
    std::vector<Gate> gates(length / sizeof(Gate));
    if (length) std::memcpy(gates.data(), data, length);
    size_t rotations = 0;
    for (const auto& g : gates) {
      if (g.a >= bytes*8 || g.b >= bytes*8 || (g.a | g.b) & 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid Pauli shift");
        return nullptr;
      }
      rotations += g.rotation != 0;
    }
    const size_t cap = limit ? static_cast<size_t>(limit) : SIZE_MAX;
    Result r;
    PyThreadState* state = PyEval_SaveThread();
    try {
      auto run = [&](auto width) {
        return propagate<decltype(width)::value>(initial, bytes, gates, rotations,
                                                 cutoff, cap, budget);
      };
      if (bytes == 8) r = run(std::integral_constant<size_t, 1>{});
      else if (bytes <= 16) r = run(std::integral_constant<size_t, 2>{});
      else if (bytes <= 32) r = run(std::integral_constant<size_t, 4>{});
      else if (bytes <= 64) r = run(std::integral_constant<size_t, 8>{});
      else if (bytes <= 128) r = run(std::integral_constant<size_t, 16>{});
      else r = run(std::integral_constant<size_t, 32>{});
    } catch (...) {
      PyEval_RestoreThread(state);
      throw;
    }
    PyEval_RestoreThread(state);
    return Py_BuildValue("dnd", r.expectation, static_cast<Py_ssize_t>(r.count), r.loss);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}
}  // namespace fq_sparse
