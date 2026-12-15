// g++ -std=c++17 -Itest/cuda-host test/CrossSliceKernelsTest.cpp -o /tmp/pig-kernel-test && /tmp/pig-kernel-test
#include "../src/JCudaWrapper/kernels/kernels.cu"
#include <array>
#include <vector>
#include <stdexcept>

constexpr int depth = 7, frames = 2, width = 4, height = 3;
constexpr int pitchStride = depth + 2, pageStride = depth + 1;
int dims[] = {height, width, depth, frames, height * width,
              height * width * depth, height * width * depth * frames};

template<class T>
struct Volume {
    std::vector<T> storage[frames * depth];
    T* pages[frames * pageStride] = {};
    const T* inputs[frames * pageStride] = {};
    int pitches[frames * pitchStride] = {};

    explicit Volume(int shift) {
        for (int t = 0; t < frames; ++t) {
            for (int z = 0; z < depth; ++z) {
                int pitch = height + ((z + 2*t + shift) % depth);
                pitches[t*pitchStride + z] = pitch;
                auto& slice = storage[t*depth + z];
                slice.assign(width * pitch, -1234);
                pages[t*pageStride + z] = slice.data();
                inputs[t*pageStride + z] = slice.data();
            }
        }
    }

    T& at(int x, int y, int z, int t) {
        return pages[t*pageStride + z][x*pitches[t*pitchStride + z] + y];
    }
};

#define INPUT(v) (v).inputs, (v).pitches, pitchStride, pageStride
#define OUTPUT(v) (v).pages, (v).pitches, pitchStride, pageStride

template<class F>
void eachVoxel(F check) {
    for (int t = 0; t < frames; ++t)
        for (int z = 0; z < depth; ++z)
            for (int x = 0; x < width; ++x)
                for (int y = 0; y < height; ++y)
                    check(x, y, z, t);
}

void checkGradient() {
    Volume<float> input(0), dx(1), dy(2), dz(3);
    eachVoxel([&](int x, int y, int z, int t) {
        input.at(x,y,z,t) = x + 2*y + 3*z + 100*t;
    });
    eachVoxel([&](int x, int y, int z, int t) {
        threadIdx = {t*width+x, y, z};
        batchGrad3d(INPUT(input), OUTPUT(dx), OUTPUT(dy), OUTPUT(dz), dims, 2.0);
        if (dx.at(x,y,z,t) != 1 || dy.at(x,y,z,t) != 2 || dz.at(x,y,z,t) != 1.5)
            throw std::runtime_error("Gradient mismatch");
    });
}

void checkRollingSum() {
    Volume<double> input(2), output(4);
    eachVoxel([&](int x, int y, int z, int t) {
        input.at(x,y,z,t) = x + 2*y + z*z + 100*t;
    });
    for (int radius : {0, 1, 3, 5, 8}) {
        for (int t = 0; t < frames; ++t)
            for (int x = 0; x < width; ++x)
                for (int y = 0; y < height; ++y) {
                    threadIdx = {y, x, t};
                    neighborhoodSumZ(INPUT(input), OUTPUT(output), dims, radius);
                }
        eachVoxel([&](int x, int y, int z, int t) {
            double expected = 0;
            for (int i = std::max(0,z-radius); i <= std::min(depth-1,z+radius); ++i)
                expected += input.at(x,y,i,t);
            if (output.at(x,y,z,t) != expected)
                throw std::runtime_error("Z sum mismatch");
        });
    }
}

void checkZenith() {
    Vec3 vector(1e-5);
    for (double sign : {-1.0, 1.0}) {
        vector.set(0, 0, sign);
        if (vector.zenith() != 0) throw std::runtime_error("Polar zenith mismatch");
        vector.set(0, 0.6*sign, 0.8*sign);
        if (fabs(vector.zenith() - acos(0.8)) > 1e-6)
            throw std::runtime_error("Oblique zenith mismatch");
    }
}

int main() {
    checkGradient();
    checkRollingSum();
    checkZenith();
}
