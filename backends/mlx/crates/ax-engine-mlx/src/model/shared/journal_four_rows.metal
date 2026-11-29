// Each SIMD group computes four output channels. A packed weight quartet is
// decoded once for all input rows. Keep the singleton qdot accumulation order.
constexpr uint values_per_lane = 16;
const uint lane = thread_index_in_simdgroup;
const uint first_out = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const device uchar* bytes = reinterpret_cast<const device uchar*>(weight);
float result[Leading][4] = {};
for (uint k = 0; k < InputDim; k += values_per_lane * 32) {
    const uint group = k / GroupSize + lane / (GroupSize / values_per_lane);
    float scale[4];
    const device ushort* packed[4];
    for (uint r = 0; r < 4; ++r) {
        uint row = first_out + r;
        uchar exponent = scales[row * GroupCount + group];
        scale[r] = as_type<float>(exponent == 0 ? 0x400000u : (uint(exponent) << 23));
        packed[r] = reinterpret_cast<const device ushort*>(
            bytes + row * PackedCols * 4 + k / 2 + lane * (values_per_lane / 2));
    }
    float partial[Leading][4] = {};
    for (uint i = 0; i < values_per_lane / 4; ++i) {
        float quad[4][4];
        for (uint r = 0; r < 4; ++r) {
            ushort pack = packed[r][i];
            for (uint n = 0; n < 4; ++n) {
                uint nibble = (pack >> (4 * n)) & 15u;
                half magnitude = as_type<half>(ushort((nibble & 7u) << 9)) * 16384.0h;
                quad[r][n] = (nibble & 8u) ? -float(magnitude) : float(magnitude);
            }
        }
        for (uint token = 0; token < Leading; ++token) {
            const device InputT* input = x + token * InputDim + k + lane * values_per_lane + 4 * i;
            float a = float(input[0]), b = float(input[1]), c = float(input[2]), d = float(input[3]);
            for (uint r = 0; r < 4; ++r) {
                partial[token][r] += (a * quad[r][0] + b * quad[r][1] +
                                      c * quad[r][2] + d * quad[r][3]);
            }
        }
    }
    for (uint token = 0; token < Leading; ++token) {
        for (uint r = 0; r < 4; ++r) {
            result[token][r] += scale[r] * partial[token][r];
        }
    }
}
for (uint token = 0; token < Leading; ++token) {
    for (uint r = 0; r < 4; ++r) {
        float total = simd_sum(result[token][r]);
        if (lane == 0) out[token * OutDim + first_out + r] = static_cast<OutT>(total);
    }
}
