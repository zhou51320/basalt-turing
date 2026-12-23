#include "bf16.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

int main() {
    constexpr uint16_t values[] = {
        0x0000, 0x8000, 0x3F80, 0xBF80, 0x0001, 0x007F, 0x0080, 0x7F7F,
        0x7F80, 0xFF80, 0x7FC1, 0xFFC1, 0x4780, 0xC780, 0x3EAA, 0xBEAA,
    };
    for (uint16_t value : values) {
        const float decoded = fnx::bf16_to_float(value);
        uint32_t bits;
        std::memcpy(&bits, &decoded, sizeof(bits));
        const uint32_t expected = (uint32_t) value << 16;
        if (bits != expected) {
            std::fprintf(stderr, "BF16 %04x decoded to %08x, expected %08x\n", value, bits, expected);
            return 1;
        }
    }
    std::puts("TP2 BF16 PLE decoding: OK");
    return 0;
}
