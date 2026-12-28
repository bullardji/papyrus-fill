// Host-native interleaved float32 XYZ on stdin/stdout. No solver code here.
#include "vc/core/util/InpaintSurface.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: inpaint ROWS COLS");
        const int rows = std::stoi(argv[1]), cols = std::stoi(argv[2]);
        if (rows < 1 || cols < 1 || rows > 4096 || cols > 4096)
            throw std::invalid_argument("grid out of range");
        cv::Mat_<cv::Vec3f> points(rows, cols);
        const auto bytes = rows * cols * 3 * sizeof(float);
        if (!std::cin.read(reinterpret_cast<char*>(points.data), bytes)) return 2;
        int count = vc::core::util::inpaintSurfaceHoles(points);
        std::cerr << "filled " << count << "\n";
        std::cout.write(reinterpret_cast<char*>(points.data), bytes);
        return std::cout.good() ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
