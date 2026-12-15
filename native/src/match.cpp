#include "common.h"
#include <Eigen/Geometry>
#include <igl/point_mesh_squared_distance.h>

using namespace rwt;

extern "C" uint32_t rwt_abi_version(void) { return 2; }

extern "C" int32_t rwt_match(const float *sv, int64_t ns, const int32_t *faces,
                             int64_t nf, const float *sn, const float *tv,
                             int64_t nt, const float *tn, const float *sw,
                             int64_t ng, double distance_squared,
                             double angle_degrees, uint8_t flip,
                             uint8_t *matched, float *weights, char *error,
                             int64_t cap) {
  return boundary(error, cap, [&] {
    geometry(sv, ns, faces, nf);
    numeric(sn, count(ns, 3));
    numeric(tv, count(nt, 3));
    numeric(tn, count(nt, 3));
    buffer(matched, nt);
    if (ng != 0) {
      numeric(sw, count(ns, ng));
      buffer(weights, count(nt, ng));
    } else {
      require(!sw && !weights, "Mask-only matching requires null weight buffers");
    }
    require(nf > 0 && nt > 0, "Matching requires triangles and target vertices");
    require(std::isfinite(distance_squared) && distance_squared >= 0,
            "Invalid distance threshold");
    require(std::isfinite(angle_degrees) && angle_degrees >= 0 &&
                angle_degrees <= 180 && flip <= 1,
            "Invalid angle or flip flag");

    using Positions = Eigen::Matrix<double, Eigen::Dynamic, 3>;
    const Positions v = matrix(sv, ns, 3).cast<double>();
    const Positions p = matrix(tv, nt, 3).cast<double>();
    const Eigen::MatrixXi f =
        Eigen::Map<const Eigen::Matrix<int32_t, Eigen::Dynamic, 3, Eigen::RowMajor>>(
            faces, nf, 3).cast<int>();
    const auto normals = matrix(sn, ns, 3);
    const auto target_normals = matrix(tn, nt, 3);

    Eigen::VectorXd squared;
    Eigen::VectorXi primitive;
    Positions closest;
    igl::point_mesh_squared_distance(p, v, f, squared, primitive, closest);

    constexpr double pi = 3.14159265358979323846;
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    const double min_cos = angle_degrees == 90 ? 0 : std::cos(angle_degrees * (pi / 180));
    for (int i = 0; i < nt; ++i) {
      matched[i] = 0;
      if (ng != 0)
        std::fill_n(weights + i * ng, ng, 0.f);
      if (squared(i) > distance_squared)
        continue;

      const int a = f(primitive(i), 0);
      const int b = f(primitive(i), 1);
      const int c = f(primitive(i), 2);
      const Eigen::Vector3d ab = v.row(b) - v.row(a);
      const Eigen::Vector3d ac = v.row(c) - v.row(a);
      const Eigen::Vector3d offset = closest.row(i) - v.row(a);
      const Eigen::Vector3d area = ab.cross(ac);
      const double area_squared = area.squaredNorm();
      if (!(area_squared > 0) || !std::isfinite(area_squared))
        throw NumericalError("Closest triangle has undefined barycentric coordinates");
      const double wb = offset.cross(ac).dot(area) / area_squared;
      const double wc = ab.cross(offset).dot(area) / area_squared;
      const double wa = 1 - wb - wc;

      Eigen::Vector3d normal = wa * normals.row(a).cast<double>() +
                               wb * normals.row(b).cast<double>() +
                               wc * normals.row(c).cast<double>();
      Eigen::Vector3d target = target_normals.row(i).cast<double>();
      const double length = normal.norm(), target_length = target.norm();
      if (length == 0 || target_length == 0)
        continue;
      normal /= length;
      target /= target_length;
      const double dot = normal.dot(target);
      const double similarity = flip ? std::abs(dot) : dot;
      const bool angle_ok = angle_degrees == 0
                                ? similarity > 0 && normal.cross(target).norm() <= tolerance
                                : similarity >= min_cos - tolerance;
      if (!angle_ok)
        continue;

      matched[i] = 1;
      if (ng != 0) {
        const auto source_weights = matrix(sw, ns, ng);
        Eigen::Map<Eigen::RowVectorXf> row(weights + i * ng, ng);
        row = (wa * source_weights.row(a).cast<double>() +
               wb * source_weights.row(b).cast<double>() +
               wc * source_weights.row(c).cast<double>()).cast<float>();
        if (!row.allFinite())
          throw NumericalError("Interpolated weights exceed float32 range");
      }
    }
  });
}
