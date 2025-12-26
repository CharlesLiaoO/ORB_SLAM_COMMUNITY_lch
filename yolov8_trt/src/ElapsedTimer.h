#include <chrono>
#include <iostream>
#include <fmt/core.h>

class ElapsedTimer {
public:
    ElapsedTimer(bool start_=true) {
        if (start_)
            start();
    }

    void start() {
        start_ = std::chrono::steady_clock::now();
    }
    auto timepointNanoSec() {
        return start_.time_since_epoch().count();
    }

    // Return milliseconds
    float elapsed() {
        auto now = std::chrono::steady_clock::now();
        float ret = std::chrono::duration<float, std::milli>(now - start_).count();
        start_ = now;
        return ret;
    }

    void elapsed_cout(const std::string &msg="", bool newline=true) {
        float et = elapsed();
        if (newline)
            std::cout<< fmt::format("{}={:.3f}ms\n", msg, et);
        else
            std::cout<< fmt::format("{}={:.3f}ms, ", msg, et);
    }
private:
    std::chrono::steady_clock::time_point start_;
};
