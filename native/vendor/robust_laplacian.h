#pragma once
#include "geometrycentral/numerical/linear_algebra_types.h"
#include <tuple>
std::tuple<geometrycentral::SparseMatrix<double>, geometrycentral::SparseMatrix<double>>
buildMeshLaplacian(const geometrycentral::DenseMatrix<double>&, const geometrycentral::DenseMatrix<size_t>&, double);
std::tuple<geometrycentral::SparseMatrix<double>, geometrycentral::SparseMatrix<double>>
buildPointCloudLaplacian(const geometrycentral::DenseMatrix<double>&, double, size_t);
