#pragma once
#include "rwt.h"
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>
namespace rwt {
using Matrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using FloatMatrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Sparse = Eigen::SparseMatrix<double>;
struct NumericalError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
inline void require(bool valid, const char *message) {
  if (!valid)
    throw std::invalid_argument(message);
}
inline int64_t count(int64_t rows, int64_t cols) {
  require(rows >= 0 && cols >= 0 && rows <= INT_MAX && cols <= INT_MAX,
          "Invalid dimension (limit INT_MAX)");
  require(cols == 0 || rows <= INT_MAX / cols,
          "Buffer exceeds INT_MAX elements");
  return rows * cols;
}
template <class T> void buffer(const T *p, int64_t n) {
  require(n >= 0 && n <= INT_MAX, "Invalid buffer size");
  require(n == 0 || (p && reinterpret_cast<uintptr_t>(p) % alignof(T) == 0),
          "Null or misaligned buffer");
}
inline void numeric(const float *p, int64_t n) {
  buffer(p, n);
  for (int64_t i = 0; i < n; ++i)
    require(std::isfinite(p[i]), "Nonfinite numeric input");
}
inline void mask(const uint8_t *p, int64_t n) {
  buffer(p, n);
  for (int64_t i = 0; i < n; ++i)
    require(p[i] <= 1, "Mask must contain only 0 or 1");
}
inline void indices(const int32_t *p, int64_t n, int64_t nv) {
  buffer(p, n);
  for (int64_t i = 0; i < n; ++i)
    require(p[i] >= 0 && p[i] < nv, "Index out of bounds");
}
inline Eigen::Map<const FloatMatrix> matrix(const float *p, int64_t n, int64_t k) {
  return Eigen::Map<const FloatMatrix>(p, n, k);
}
template <class F> int32_t boundary(char *error, int64_t cap, F &&fn) noexcept {
  if (cap < 0 || cap > INT_MAX || (cap > 0 && !error))
    return RWT_INVALID_ARGUMENT;
  if (cap)
    error[0] = '\0';
  auto fail = [&](int status, const char *msg) {
    if (cap) {
      std::strncpy(error, msg, static_cast<size_t>(cap - 1));
      error[cap - 1] = '\0';
    }
    return status;
  };
  try {
    fn();
    return RWT_OK;
  } catch (const std::invalid_argument &e) {
    return fail(RWT_INVALID_ARGUMENT, e.what());
  } catch (const NumericalError &e) {
    return fail(RWT_NUMERICAL_ERROR, e.what());
  } catch (const std::bad_alloc &e) {
    return fail(RWT_OUT_OF_MEMORY, e.what());
  } catch (const std::exception &e) {
    return fail(RWT_INTERNAL_ERROR, e.what());
  } catch (...) {
    return fail(RWT_INTERNAL_ERROR, "Unknown native exception");
  }
}
inline void geometry(const float *v, int64_t nv, const int32_t *f,
                     int64_t nf) {
  require(nv > 0, "At least one vertex is required");
  numeric(v, count(nv, 3));
  indices(f, count(nf, 3), nv);
}
inline void iterations(int64_t it) {
  require(it >= 0 && it <= 1000000, "Iteration count outside [0,1000000]");
}
} // namespace rwt
