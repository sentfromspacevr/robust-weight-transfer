/* Robust Weight Transfer C ABI v2. GPL-2.0-or-later; see LICENSE.
 * All matrices are row-major. Array storage is float32, indices and labels int32_t,
 * masks uint8_t (0 or 1). Dimensions/counts are int64_t, limited to INT_MAX
 * elements per buffer (mesh faces <= INT_MAX/12, point vertices <= INT_MAX/360,
 * and sparse product contributions <= INT_MAX) before conversion to upstream
 * 32-bit sparse indices. Caller owns aligned buffers of the declared size, and
 * must not alias output and input or concurrently mutate them. No pointers are
 * retained. Outputs are undefined on any nonzero status. Error text is UTF-8,
 * NUL-terminated if capacity > 0. Null error storage is allowed only with
 * capacity == 0. Geometry and the sparse solve use double precision.
 */
#pragma once
#include <stdint.h>
#if defined(_WIN32)
#if defined(RWT_BUILD)
#define RWT_API __declspec(dllexport)
#else
#define RWT_API __declspec(dllimport)
#endif
#else
#define RWT_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
enum {
  RWT_OK = 0,
  RWT_INVALID_ARGUMENT = 1,
  RWT_NUMERICAL_ERROR = 2,
  RWT_OUT_OF_MEMORY = 3,
  RWT_INTERNAL_ERROR = 4
};
RWT_API uint32_t rwt_abi_version(void);
/* Use ng == 0 and null weight buffers for mask-only matching. Rejected rows
 * in the optional weights output are zero. */
RWT_API int32_t rwt_match(const float *sv, int64_t ns, const int32_t *faces,
                          int64_t nf, const float *sn, const float *tv,
                          int64_t nt, const float *tn, const float *sw,
                          int64_t ng, double distance_squared,
                          double angle_degrees, uint8_t flip, uint8_t *matched,
                          float *weights, char *error, int64_t error_capacity);
RWT_API int32_t rwt_inpaint(const float *v, int64_t nv, const int32_t *faces,
                            int64_t nf, const float *w, int64_t ng,
                            const uint8_t *matched, uint8_t point_cloud,
                            float *result, char *error,
                            int64_t error_capacity);
RWT_API int32_t rwt_diagnose(const float *v, int64_t nv, const int32_t *faces,
                             int64_t nf, const uint8_t *matched,
                             uint8_t point_cloud, int32_t *labels,
                             uint8_t *unanchored, char *error,
                             int64_t error_capacity);
RWT_API int32_t rwt_smooth(const float *v, int64_t nv, const int32_t *edges,
                           int64_t ne, const float *w, int64_t ng,
                           const uint8_t *matched, int64_t iterations,
                           double alpha, double distance, float *result,
                           char *error, int64_t error_capacity);
RWT_API int32_t rwt_limit_mask(const float *w, int64_t nv, int64_t ng,
                               const int32_t *edges, int64_t ne, int64_t limit,
                               int64_t iterations, float *result, char *error,
                               int64_t error_capacity);
#ifdef __cplusplus
}
#endif
