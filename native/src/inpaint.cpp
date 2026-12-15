#include "common.h"
#include "robust_laplacian.h"
#include <igl/min_quad_with_fixed.h>
#include <numeric>
#include <utility>
using namespace rwt;
namespace {
std::pair<Sparse, Sparse> laplacian(const float *v, int64_t nv,
                                    const int32_t *f, int64_t nf,
                                    uint8_t point) {
  require(point ? nv <= INT_MAX / 360 : nf <= INT_MAX / 12,
          "Laplacian construction exceeds upstream index limit");
  require(
      point ? nv >= 31 : nf > 0,
      point
          ? "Point-cloud Laplacian requires at least 31 vertices (30 neighbors)"
          : "Mesh Laplacian requires triangles");
  geometrycentral::DenseMatrix<double> verts = matrix(v, nv, 3).cast<double>();
  geometrycentral::DenseMatrix<size_t> faces(nf, 3);
  for (int64_t i = 0; i < nf * 3; ++i)
    faces(i / 3, i % 3) = static_cast<size_t>(f[i]);
  Sparse l, m;
  try {
    if (point)
      std::tie(l, m) = buildPointCloudLaplacian(verts, 1e-5, 30);
    else
      std::tie(l, m) = buildMeshLaplacian(verts, faces, 1e-5);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &e) {
    throw NumericalError(std::string("Laplacian construction failed: ") +
                         e.what());
  }
  for (int k = 0; k < l.outerSize(); ++k)
    for (Sparse::InnerIterator it(l, k); it; ++it)
      if (!std::isfinite(it.value()))
        throw NumericalError(
            "Laplacian construction produced nonfinite entries");
  for (int i = 0; i < nv; ++i)
    if (!std::isfinite(m.coeff(i, i)) || m.coeff(i, i) <= 0)
      throw NumericalError("Laplacian construction produced invalid mass");
  return {std::move(l), std::move(m)};
}
struct Components {
  std::vector<int32_t> label;
  std::vector<int> size;
  std::vector<uint8_t> anchored;
};

Components components(const Sparse &laplacian, const uint8_t *matched) {
  const int nv = static_cast<int>(laplacian.rows());
  std::vector<int> parent(nv);
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  for (int k = 0; k < laplacian.outerSize(); ++k)
    for (Sparse::InnerIterator it(laplacian, k); it; ++it)
      if (it.row() != it.col() && it.value() != 0) {
        auto a = root(static_cast<int>(it.row()));
        auto b = root(static_cast<int>(it.col()));
        parent[std::max(a, b)] = std::min(a, b);
      }
  std::vector<int32_t> ids(nv, -1);
  Components result;
  result.label.resize(nv);
  for (int i = 0; i < nv; ++i) {
    auto r = root(i);
    if (ids[r] < 0) {
      ids[r] = static_cast<int32_t>(result.size.size());
      result.size.push_back(0);
      result.anchored.push_back(0);
    }
    const int32_t id = ids[r];
    result.label[i] = id;
    ++result.size[id];
    result.anchored[id] |= matched[i];
  }
  return result;
}
} // namespace
extern "C" int32_t rwt_inpaint(const float *v, int64_t nv, const int32_t *f,
                               int64_t nf, const float *w, int64_t ng,
                               const uint8_t *matched, uint8_t point,
                               float *result, char *error, int64_t cap) {
  return boundary(error, cap, [&] {
    require(ng > 0, "Inpainting requires at least one weight group");
    numeric(w, count(nv, ng));
    mask(matched, nv);
    buffer(result, count(nv, ng));
    geometry(v, nv, f, nf);
    require(point <= 1, "Invalid point-cloud flag");
    if (std::all_of(matched, matched + nv, [](uint8_t m) { return m != 0; })) {
      std::copy_n(w, nv * ng, result);
      return;
    }

    auto [l, mass] = laplacian(v, nv, f, nf, point);
    const auto regions = components(l, matched);
    for (int i = 0; i < nv; ++i) {
      const auto id = regions.label[i];
      if (!regions.anchored[id] &&
          (regions.size[id] > 1 || l.coeff(i, i) <= 0))
        throw NumericalError(
            "Unanchored inpainting region has no matched vertices. Use Select "
            "Rejected Loose Parts to locate it, then adjust the matching "
            "settings or try Point mode for disconnected surfaces.");
    }
    l.makeCompressed();
    Sparse inv(nv, nv);
    for (int i = 0; i < nv; ++i)
      inv.insert(i, i) = 1. / mass.coeff(i, i);
    // Upper bound on sparse product contributions, checked before 32-bit
    // upstream sparse storage can overflow. This does not allocate a dense
    // matrix.
    int64_t contributions = 0;
    for (int col = 0; col < l.outerSize(); ++col)
      for (Sparse::InnerIterator it(l, col); it; ++it) {
        contributions +=
            l.outerIndexPtr()[it.row() + 1] - l.outerIndexPtr()[it.row()];
        require(contributions <= INT_MAX,
                "Inpainting sparse product exceeds index limit");
      }
    Sparse q = l + l * inv * l;
    std::vector<int> fixed;
    for (int i = 0; i < nv; ++i)
      if (matched[i])
        fixed.push_back(i);
    Eigen::VectorXi known(fixed.size());
    Eigen::MatrixXd bc(fixed.size(), ng);
    for (int i = 0; i < static_cast<int>(fixed.size()); ++i) {
      known(i) = fixed[i];
      for (int j = 0; j < ng; ++j)
        bc(i, j) = w[static_cast<int64_t>(fixed[i]) * ng + j];
    }
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(nv, ng), beq(0, 0), solution;
    Sparse aeq(0, 0);
    igl::min_quad_with_fixed_data<double> data;
    if (!igl::min_quad_with_fixed_precompute(q, known, aeq, true, data) ||
        !igl::min_quad_with_fixed_solve(data, b, bc, beq, solution))
      throw NumericalError("Constrained inpainting solve failed");
    if (!solution.allFinite())
      throw NumericalError(
          "Constrained inpainting solve produced nonfinite weights");
    if (solution.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
      throw NumericalError("Inpainted weights exceed float32 range");
    Eigen::Map<FloatMatrix>(result, nv, ng) = solution.cast<float>();
  });
}
extern "C" int32_t rwt_diagnose(const float *v, int64_t nv, const int32_t *f,
                                int64_t nf, const uint8_t *matched,
                                uint8_t point, int32_t *labels,
                                uint8_t *unanchored, char *error, int64_t cap) {
  return boundary(error, cap, [&] {
    mask(matched, count(nv, 1));
    buffer(labels, nv);
    buffer(unanchored, nv);
    geometry(v, nv, f, nf);
    require(point <= 1, "Invalid point-cloud flag");
    const auto lm = laplacian(v, nv, f, nf, point);
    const auto regions = components(lm.first, matched);
    std::copy(regions.label.begin(), regions.label.end(), labels);
    for (int64_t i = 0; i < nv; ++i)
      unanchored[i] = !regions.anchored[labels[i]];
  });
}
