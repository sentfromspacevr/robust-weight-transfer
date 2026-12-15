#include "common.h"
#include <numeric>

using namespace rwt;

namespace {
struct Graph {
  std::vector<int> offsets;
  std::vector<int> neighbors;
  std::vector<double> inverse_degree;

  Graph(int64_t nv, const int32_t *edges, int64_t ne)
      : offsets(nv + 1, 0), inverse_degree(nv) {
    for (int64_t e = 0; e < ne; ++e) {
      const int a = edges[2 * e], b = edges[2 * e + 1];
      if (a != b) {
        ++offsets[a + 1];
        ++offsets[b + 1];
      }
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    neighbors.resize(offsets.back());
    auto cursor = offsets;
    for (int64_t e = 0; e < ne; ++e) {
      const int a = edges[2 * e], b = edges[2 * e + 1];
      if (a != b) {
        neighbors[cursor[a]++] = b;
        neighbors[cursor[b]++] = a;
      }
    }
    for (int i = 0; i < nv; ++i) {
      std::sort(neighbors.begin() + offsets[i], neighbors.begin() + offsets[i + 1]);
      // Every vertex contributes once to its own average.
      inverse_degree[i] = 1. / (1. + offsets[i + 1] - offsets[i]);
    }
  }

  double average(const Matrix &values, int vertex, int group) const {
    double sum = values(vertex, group);
    for (int e = offsets[vertex]; e < offsets[vertex + 1]; ++e)
      sum += values(neighbors[e], group);
    return sum * inverse_degree[vertex];
  }
};
} // namespace

extern "C" int32_t rwt_smooth(const float *v, int64_t nv, const int32_t *edges,
                              int64_t ne, const float *w, int64_t ng,
                              const uint8_t *matched, int64_t iters,
                              double alpha, double distance, float *result,
                              char *error, int64_t cap) {
  return boundary(error, cap, [&] {
    numeric(v, count(nv, 3));
    numeric(w, count(nv, ng));
    mask(matched, nv);
    buffer(result, count(nv, ng));
    indices(edges, count(ne, 2), nv);
    iterations(iters);
    require(nv > 0 && ng > 0 && std::isfinite(alpha) && alpha >= 0 &&
                alpha <= 1 && std::isfinite(distance) && distance >= 0,
            "Invalid smoothing parameters");

    if (iters == 0 || alpha == 0 || distance == 0 ||
        std::all_of(matched, matched + nv, [](uint8_t m) { return m != 0; })) {
      std::copy_n(w, nv * ng, result);
      return;
    }

    const Graph graph(nv, edges, ne);
    const auto verts = matrix(v, nv, 3);
    const auto original = matrix(w, nv, ng);
    std::vector<int> visited(nv, -1), stack;
    std::vector<uint8_t> smooth(nv, 0);
    int64_t remaining = 0;
    for (int i = 0; i < nv; ++i) {
      smooth[i] = !matched[i];
      remaining += matched[i];
    }
    // Each search uses its own visited stamps because its radius is centered
    // at a different vertex. The smoothing mask is the union of all searches.
    for (int seed = 0; seed < nv && remaining > 0; ++seed) {
      if (matched[seed])
        continue;
      visited[seed] = seed;
      stack.push_back(seed);
      while (!stack.empty() && remaining > 0) {
        const int vertex = stack.back();
        stack.pop_back();
        if (!smooth[vertex]) {
          smooth[vertex] = 1;
          --remaining;
        }
        for (int e = graph.offsets[vertex]; e < graph.offsets[vertex + 1]; ++e) {
          const int neighbor = graph.neighbors[e];
          if (visited[neighbor] == seed)
            continue;
          visited[neighbor] = seed;
          if ((verts.row(neighbor).cast<double>() - verts.row(seed).cast<double>())
                  .norm() < distance)
            stack.push_back(neighbor);
        }
      }
    }

    Matrix current = original.cast<double>(), next(nv, ng);
    for (int64_t t = 0; t < iters; ++t) {
      for (int i = 0; i < nv; ++i) {
        if (!smooth[i])
          next.row(i) = original.row(i).cast<double>();
        else
          for (int j = 0; j < ng; ++j)
            next(i, j) = (1 - alpha) * current(i, j) + alpha * graph.average(current, i, j);
      }
      current.swap(next);
    }
    Eigen::Map<FloatMatrix>(result, nv, ng) = current.cast<float>();
  });
}

extern "C" int32_t rwt_limit_mask(const float *w, int64_t nv, int64_t ng,
                                  const int32_t *edges, int64_t ne, int64_t limit,
                                  int64_t iters, float *result, char *error,
                                  int64_t cap) {
  return boundary(error, cap, [&] {
    numeric(w, count(nv, ng));
    buffer(result, count(nv, ng));
    indices(edges, count(ne, 2), nv);
    iterations(iters);
    require(limit > 0, "Group limit must be positive");
    if (nv == 0 || ng == 0)
      return;
    if (ng <= limit) {
      std::fill_n(result, nv * ng, 0.f);
      return;
    }

    const Graph graph(nv, edges, ne);
    const auto weights = matrix(w, nv, ng);
    Matrix current = Matrix::Zero(nv, ng), next(nv, ng);
    std::vector<int> groups;
    for (int i = 0; i < nv; ++i) {
      groups.clear();
      for (int j = 0; j < ng; ++j)
        if (weights(i, j) != 0)
          groups.push_back(j);
      if (static_cast<int64_t>(groups.size()) <= limit)
        continue;
      auto dropped = groups.begin() + limit;
      std::nth_element(groups.begin(), dropped, groups.end(), [&](int a, int b) {
        const float wa = weights(i, a), wb = weights(i, b);
        return wa == wb ? a < b : wa > wb;
      });
      // Include unused groups on limited rows so the mask also attenuates
      // their weights on neighboring rows, as in the original propagation.
      current.row(i).setOnes();
      for (auto kept = groups.begin(); kept != dropped; ++kept)
        current(i, *kept) = 0;
    }

    for (int64_t t = 0; t < iters; ++t) {
      for (int i = 0; i < nv; ++i)
        for (int j = 0; j < ng; ++j)
          next(i, j) = std::max(current(i, j), graph.average(current, i, j));
      current.swap(next);
    }
    Eigen::Map<FloatMatrix>(result, nv, ng) = current.cast<float>();
  });
}
