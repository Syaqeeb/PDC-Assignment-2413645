// Build: nvcc -std=c++17 -O3 mining_cuda.cu -o mining_cuda
#include "cuda_check.cuh"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

// SHA-256 BEGIN (compiled for both the GPU and the CPU check)
#define SHA_K { \
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5, \
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174, \
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da, \
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967, \
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85, \
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070, \
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3, \
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2}

__constant__ uint32_t K_DEVICE[64] = SHA_K;
static const uint32_t K_HOST[64] = SHA_K;

__host__ __device__ inline uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

// Header (23 bytes) + 8 hex digits = 31 bytes, so one 64-byte block is enough.
__host__ __device__ inline void sha256_nonce(uint32_t nonce, uint32_t h[8]) {
#ifdef __CUDA_ARCH__
    const uint32_t *k = K_DEVICE;
#else
    const uint32_t *k = K_HOST;
#endif
    const char header[] = "PDC2026-PARALLEL-MINING";
    uint8_t m[64] = {0};
    for (int i = 0; i < 23; ++i) m[i] = header[i];
    for (int i = 0; i < 8; ++i) {
        uint32_t v = (nonce >> (28 - 4 * i)) & 0xF;
        m[23 + i] = v < 10 ? '0' + v : 'a' + v - 10;
    }
    m[31] = 0x80;       // padding bit
    m[63] = 31 * 8;     // message length in bits (248)

    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t(m[4*i]) << 24) | (uint32_t(m[4*i+1]) << 16) |
               (uint32_t(m[4*i+2]) << 8) | uint32_t(m[4*i+3]);
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }

    const uint32_t init[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                              0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint32_t a = init[0], b = init[1], c = init[2], d = init[3];
    uint32_t e = init[4], f = init[5], g = init[6], z = init[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = z + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25))
                    + ((e & f) ^ (~e & g)) + k[i] + w[i];
        uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22))
                    + ((a & b) ^ (a & c) ^ (b & c));
        z = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    const uint32_t out[8] = {a, b, c, d, e, f, g, z};
    for (int i = 0; i < 8; ++i) h[i] = init[i] + out[i];
}

// Difficulty is at most 32 bits here, so the first word is all we need.
__host__ __device__ inline bool valid_hash(const uint32_t h[8], int diff) {
    return diff == 0 || (h[0] >> (32 - diff)) == 0;
}
// SHA-256 END

// One thread per nonce, as in vector_add. atomicMin keeps the smallest hit.
__global__ void mine(unsigned long long base, int n, int diff,
                     unsigned long long *best) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned long long nonce = base + i;
        uint32_t h[8];
        sha256_nonce(static_cast<uint32_t>(nonce), h);
        if (valid_hash(h, diff)) atomicMin(best, nonce);
    }
}

int main(int argc, char **argv) {
    int diff = 16, threads = 256, batch = 1 << 20;
    std::string mode = "mine";
    unsigned long long count = 262144;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--difficulty") diff = std::stoi(v);
        else if (a == "--block") threads = std::stoi(v);
        else if (a == "--batch") batch = std::stoi(v);
        else if (a == "--mode") mode = v;
        else if (a == "--count") count = std::stoull(v);
    }
    if (diff < 0 || diff > 32 || threads < 1 || threads > 1024 || batch < 1) {
        std::fprintf(stderr, "invalid argument\n");
        return EXIT_FAILURE;
    }
    const bool fixed = (mode == "fixed");
    const unsigned long long limit = fixed ? count : (1ULL << 32);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaSetDevice(0));

    unsigned long long *d_best = nullptr, best = ~0ULL, hashes = 0;
    cudaEvent_t start, stop;
    // Warm-up: create the CUDA context before timing starts.
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_best), sizeof(best)));
    CUDA_CHECK(cudaMemcpy(d_best, &best, sizeof(best), cudaMemcpyHostToDevice));
    mine<<<1, threads>>>(0, 1, 32, d_best);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaMemcpy(d_best, &best, sizeof(best), cudaMemcpyHostToDevice));

    double kernel_ms = 0.0;
    // Batches run in ascending order, so the first batch with a hit
    // contains the smallest valid nonce.
    for (unsigned long long base = 0; base < limit; base += batch) {
        const int n = static_cast<int>(
            limit - base < static_cast<unsigned long long>(batch) ? limit - base : batch);
        const int blocks = (n + threads - 1) / threads;
        CUDA_CHECK(cudaEventRecord(start));
        mine<<<blocks, threads>>>(base, n, diff, d_best);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        kernel_ms += ms;
        hashes += n;
        if (!fixed) {
            CUDA_CHECK(cudaMemcpy(&best, d_best, sizeof(best), cudaMemcpyDeviceToHost));
            if (best != ~0ULL) break;
        }
    }
    CUDA_CHECK(cudaMemcpy(&best, d_best, sizeof(best), cudaMemcpyDeviceToHost));

    // Verify on the CPU.
    const bool found = best != ~0ULL;
    uint32_t h[8] = {0};
    if (found) {
        sha256_nonce(static_cast<uint32_t>(best), h);
        if (!valid_hash(h, diff)) {
            std::fprintf(stderr, "CPU verification failed\n");
            return EXIT_FAILURE;
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_best));
    const double e2e_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    std::printf("GPU=%s mode=%s diff=%d block=%d grid=%d batch=%d found=%d nonce=%08x digest=",
                prop.name, mode.c_str(), diff, threads,
                (batch + threads - 1) / threads, batch, found,
                found ? static_cast<uint32_t>(best) : 0u);
    for (uint32_t word : h) std::printf("%08x", word);
    std::printf(" hashes=%llu kernel_ms=%.3f e2e_ms=%.3f kernel_hps=%.2f e2e_hps=%.2f\n",
                hashes, kernel_ms, e2e_ms,
                hashes / (kernel_ms / 1000.0), hashes / (e2e_ms / 1000.0));
}
