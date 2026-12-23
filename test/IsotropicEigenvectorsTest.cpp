/** @file Regression tests for direction recovery from symmetric 3D structure tensors.
 *  Build from the repository root with g++ -std=c++17 -Itest/cuda-host test/IsotropicEigenvectorsTest.cpp.
 */
#include "../src/JCudaWrapper/kernels/kernels.cu"
#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using Tensor = std::array<double, 6>;  ///< XX, XY, XZ, YY, YZ, ZZ.
using Axis = std::array<double, 3>;

struct Estimate {
    std::array<float, 3> axis;
    float coherence, azimuth, zenith;
};

/** @brief Run one tensor through the production kernel using one host-emulated CUDA thread. */
Estimate estimate(const Tensor& tensor, int index = 2) {
    Estimate result{};
    int one = 1, dims[] = {1, 1, 1, 1, 1, 1, 1};
    const double* entries[6];
    for (int i = 0; i < 6; ++i) entries[i] = &tensor[i];
    float *axis = result.axis.data(), *c = &result.coherence, *az = &result.azimuth, *ze = &result.zenith;
    threadIdx = {0, 0, 0};
#define ONE_PAGE(p) &(p), &one, 1, 1
    eigenBatch3d(ONE_PAGE(entries[0]), ONE_PAGE(entries[1]), ONE_PAGE(entries[2]),
                 ONE_PAGE(entries[3]), ONE_PAGE(entries[4]), ONE_PAGE(entries[5]),
                 ONE_PAGE(axis), ONE_PAGE(c), ONE_PAGE(az), ONE_PAGE(ze), dims, 1, 1, index, 1e-5f);
#undef ONE_PAGE
    return result;
}

/** @brief Require a finite unit vector parallel to the expected axis, allowing either sign. */
void requireAxis(const Estimate& result, Axis expected) {
    double norm = std::sqrt(expected[0]*expected[0] + expected[1]*expected[1] + expected[2]*expected[2]);
    double dot = 0;
    for (int i = 0; i < 3; ++i) dot += result.axis[i] * expected[i];
    double sign = dot < 0 ? -1.0 : 1.0;
    for (int i = 0; i < 3; ++i)
        if (!(std::abs(result.axis[i] - sign * expected[i] / norm) < 1e-6))
            throw std::runtime_error("Unexpected 3D eigenvector");
}

/** @brief Check the known null vector (1,3,d) and the identical problem with Y and Z exchanged. */
void checkAxisExchange() {
    constexpr double d = 5e-6;
    // Outer products of (3,-1,0) and (-3d,0,3) give this rank-two tensor.
    Tensor xy = {9 + 9*d*d, -3, -9*d, 1, 0, 9};
    Tensor xz = {xy[0], xy[2], xy[1], xy[5], xy[4], xy[3]};
    requireAxis(estimate(xy), {1, 3, d});
    requireAxis(estimate(xz), {1, d, 3});
}

/** @brief All three axes of the same tensor must survive large positive rescalings. */
void checkTensorScale() {
    for (double scale : {1.0, 0x1p20, 0x1p40}) {
        Tensor tensor = {scale, -scale, 0, scale, 0, scale};
        requireAxis(estimate(tensor, 0), {1, -1, 0});
        requireAxis(estimate(tensor, 1), {0, 0, 1});
        requireAxis(estimate(tensor, 2), {1, 1, 0});
    }
}

/** @brief Keep missing directions for ambiguous axes and the signed normal for a sheet. */
void checkRepeatedEigenvalues() {
    for (Tensor tensor : {Tensor{}, Tensor{4, 0, 0, 4, 0, 4}}) {
        Estimate flat = estimate(tensor);
        if (flat.coherence != 0 || !std::isnan(flat.axis[0]))
            throw std::runtime_error("A flat tensor has no preferred direction");
    }
    Tensor fiber = {4, 0, 0, 4, 0, 1};
    requireAxis(estimate(fiber), {0, 0, 1});
    if (!std::isnan(estimate(fiber, 0).axis[0]))
        throw std::runtime_error("An axis in a repeated eigenspace is ambiguous");
    Estimate sheet = estimate({4, 0, 0, 1, 0, 1});
    requireAxis(sheet, {1, 0, 0});
    if (!(sheet.coherence < 0)) throw std::runtime_error("Expected signed sheet coherence");
}
} // namespace

int main() {
    checkAxisExchange();
    checkTensorScale();
    checkRepeatedEigenvalues();
}
