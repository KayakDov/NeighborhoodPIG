#pragma once
#include <algorithm>
#include <cstdio>
#include <cmath>
using std::min;
using std::max;
#define __global__
#define __device__
struct HostIndex {int x,y,z;};
static HostIndex blockIdx{0,0,0}, blockDim{1,1,1}, threadIdx{0,0,0};
