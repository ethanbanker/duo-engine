// Checks the math of patch 0008s duo vector kernel and multi-token kernel on the CPU. Build in a llama.cpp build: g++ -O2 -std=c++17 q4k-vector-check.cpp -I<llama.cpp>/ggml/include -L<build>/bin -lggml-base -lggml
// host emulation of duo_mmvq_q4k_vec's per-lane math, checked against ggml's own q4_K dequantization
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstdint>
#define QK_K 256
#define K_SCALE_SIZE 12
struct bq4K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct bq81 { uint16_t d, s; int8_t qs[32]; };
static int dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; ++i) c += (int)(int8_t)(a >> (8*i)) * (int)(int8_t)(b >> (8*i));
    return c;
}
int main() {
    const int K = 14336, R = 8;
    std::vector<float> x(R*K), yf(K);
    srand(1);
    for (auto & v : x) v = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (auto & v : yf) v = (rand() / (float) RAND_MAX - 0.5f) * 3.0f;
    const size_t rs = ggml_row_size(GGML_TYPE_Q4_K, K);
    std::vector<uint8_t> xq(R*rs);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, x.data(), xq.data(), 0, R, K, nullptr);
    // q8_1 of y
    std::vector<bq81> yq(K/32);
    std::vector<float> ydq(K);
    for (int b = 0; b < K/32; ++b) {
        float amax = 0; for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(yf[b*32+i]));
        float d = amax / 127.0f; int sum = 0;
        for (int i = 0; i < 32; ++i) { int q = (int) roundf(yf[b*32+i] / d); yq[b].qs[i] = q; sum += q; ydq[b*32+i] = q * d; }
        yq[b].d = ggml_fp32_to_fp16(d); yq[b].s = ggml_fp32_to_fp16(d * sum); for (int i = 0; i < 32; ++i) ydq[b*32+i] = yq[b].qs[i] * ggml_fp16_to_fp32(yq[b].d);
    }
    const auto * tt = ggml_get_type_traits(GGML_TYPE_Q4_K);
    double maxrel = 0;
    for (int r = 0; r < R; ++r) {
        std::vector<float> xd(K);
        tt->to_float(xq.data() + r*rs, xd.data(), K);
        double ref = 0; for (int i = 0; i < K; ++i) ref += (double) xd[i] * ydq[i];
        // the kernel's math, lane by lane
        const bq4K * row = (const bq4K *) (xq.data() + r*rs);
        float acc = 0, acc_multi = 0;
        for (int kb = 0; kb < K/QK_K; ++kb) for (int sub = 0; sub < 8; ++sub) {
            const int c = sub >> 1, i0 = (sub & 1) * 16, ja = 2*c, jb = 2*c+1;
            const bq81 * ba = &yq[kb*8 + ja]; const bq81 * bb = ba + 1;
            int ya[4], yb[4], sa = 0, sb = 0;
            for (int t = 0; t < 4; ++t) { memcpy(&ya[t], ba->qs + i0 + 4*t, 4); memcpy(&yb[t], bb->qs + i0 + 4*t, 4);
                sa = dp4a(0x01010101, ya[t], sa); sb = dp4a(0x01010101, yb[t], sb); }
            const float dya = ggml_fp16_to_fp32(ba->d), dyb = ggml_fp16_to_fp32(bb->d);
            const bq4K * bx = row + kb;
            int qv[4]; memcpy(qv, bx->qs + 16*sub, 16);
            const float d = ggml_fp16_to_fp32(bx->d), dmin = ggml_fp16_to_fp32(bx->dmin);
            const uint8_t * s = bx->scales; int sca, ma, scb, mb;
            if (c < 2) { sca = s[ja] & 63; ma = s[ja+4] & 63; scb = s[jb] & 63; mb = s[jb+4] & 63; }
            else { sca = (s[ja+4] & 0xF) | ((s[ja-4] >> 6) << 4); ma = (s[ja+4] >> 4) | ((s[ja] >> 6) << 4);
                   scb = (s[jb+4] & 0xF) | ((s[jb-4] >> 6) << 4); mb = (s[jb+4] >> 4) | ((s[jb] >> 6) << 4); }
            int da = 0, db = 0;
            for (int t = 0; t < 4; ++t) { da = dp4a(qv[t] & 0x0F0F0F0F, ya[t], da); db = dp4a((qv[t] >> 4) & 0x0F0F0F0F, yb[t], db); }
            acc += dya * (d * sca * da - dmin * ma * sa) + dyb * (d * scb * db - dmin * mb * sb);
            // the multi-token kernel: the 16-byte header as four 32-bit words, decoded with no branch per lane
            uint32_t h[4]; memcpy(h, bx, 16);
            const int hi = c >= 2, sh = 16 * (c & 1);
            const uint32_t Y = h[1] >> sh, Z = h[2] >> sh, W = h[3] >> sh;
            const int sca2 = hi ? (int) ((W & 0xF)        | (((Y >> 6) & 3) << 4))  : (int) (Y & 63);
            const int ma2  = hi ? (int) (((W >> 4) & 0xF) | (((Z >> 6) & 3) << 4))  : (int) (Z & 63);
            const int scb2 = hi ? (int) (((W >> 8) & 0xF)  | (((Y >> 14) & 3) << 4)) : (int) ((Y >> 8) & 63);
            const int mb2  = hi ? (int) (((W >> 12) & 0xF) | (((Z >> 14) & 3) << 4)) : (int) ((Z >> 8) & 63);
            if (sca2 != sca || ma2 != ma || scb2 != scb || mb2 != mb) {
                printf("header decode differs at row %d block %d lane %d\n", r, kb, sub);
                return 1;
            }
            const float dsa = d * sca2, msa = dmin * ma2, dsb = d * scb2, msb = dmin * mb2;
            acc_multi += dya * (dsa * da - msa * sa) + dyb * (dsb * db - msb * sb);
        }
        const double relm = fabs(acc_multi - ref) / (fabs(ref) + 1e-6);
        maxrel = fmax(maxrel, relm);
        const double rel = fabs(acc - ref) / (fabs(ref) + 1e-6);
        maxrel = fmax(maxrel, rel);
        printf("row %d: vector kernel %.5f, multi-token kernel %.5f, ggml %.5f, rel diff %.2e / %.2e\n", r, acc, acc_multi, ref, rel, relm);
    }
    printf("max rel diff %.2e -> %s\n", maxrel, maxrel < 1e-3 ? "MATCH" : "MISMATCH");
    return maxrel < 1e-3 ? 0 : 1;
}
