// One SIMD group computes four gathered output rows of a Q3 affine matrix.
// The input width D is a multiple of 512, with 64 features per quantization group.
const uint lane = thread_index_in_simdgroup;
const uint base = (thread_position_in_grid.x / 32) * 4;
float sums[4] = {0, 0, 0, 0};
const device uchar *bytes = reinterpret_cast<const device uchar *>(packed);
for (uint block = 0; block < D; block += 512) {
    const uint column = block + 16 * lane;
    float v[16];
    float xsum = 0;
    for (uint p = 0; p < 16; p += 8) {
        for (uint j = 0; j < 8; ++j) v[p+j] = float(x[column+p+j]);
        xsum += v[p] + v[p+1] + v[p+2] + v[p+3] + v[p+4] + v[p+5] + v[p+6] + v[p+7];
    }
    for (uint i = 0; i < 4; ++i) {
        const uint row = rows[base+i];
        const device uchar *src = bytes + size_t(row) * (D/8*3) + column/8*3;
        float dot = 0;
        for (uint p = 0; p < 2; ++p) {
            uint bits = uint(src[p*3]) | (uint(src[p*3+1]) << 8) | (uint(src[p*3+2]) << 16);
            for (uint j = 0; j < 8; ++j) {
                const uint value = (bits >> (3*j)) & 7;
                // The parent adds fields crossing a byte boundary in two
                // operations. Preserve their rounding order before BF16.
                const uint low = j == 2 ? 3 : j == 5 ? 1 : 7;
                dot += float(value & low) * v[8*p+j];
                if (low != 7) dot += float(value & ~low) * v[8*p+j];
            }
        }
        const size_t g = size_t(row)*(D/64) + column/64;
        sums[i] += float(scales[g]) * dot + float(offsets[g]) * xsum;
    }
}
for (uint i = 0; i < 4; ++i) {
    float total = simd_sum(sums[i]);
    if (lane == 0) score[base+i] = bfloat(total);
}
