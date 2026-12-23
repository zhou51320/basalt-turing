#pragma once

#include <cstdint>
#include <cstring>

namespace fnx {

inline float bf16_to_float(uint16_t value) noexcept {
    const uint32_t bits = (uint32_t) value << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

}  // namespace fnx
