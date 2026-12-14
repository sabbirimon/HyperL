// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
#include <hyperl.hpp>
#include <array>
#include <iostream>

int main() {
    hyperl::Context cpu(HL_DEVICE_CPU, 1);
    hyperl::Tensor x(cpu, std::array<int64_t, 1>{2});
    hyperl::Tensor w(cpu, std::array<int64_t, 2>{1, 2});
    x.data_f32()[0] = 2;
    x.data_f32()[1] = 3;
    w.data_f32()[0] = 5;
    w.data_f32()[1] = 7;
    auto y = hyperl::ops::gemv(cpu, w, x);
    std::cout << "Projection: " << y.data_f32()[0] << '\n';
    return y.data_f32()[0] == 31 ? 0 : 1;
}
