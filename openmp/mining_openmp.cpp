// Build: g++ -O3 -fopenmp mining_openmp.cpp -lcrypto -o mining_openmp
#include <omp.h>
#include <openssl/evp.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static const char *HEADER = "PDC2026-PARALLEL-MINING";

static void sha256_nonce(EVP_MD_CTX *ctx, uint32_t nonce, unsigned char d[32]) {
    char msg[64];
    int len = std::snprintf(msg, sizeof(msg), "%s%08x", HEADER, nonce);
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    EVP_DigestUpdate(ctx, msg, len);
    EVP_DigestFinal_ex(ctx, d, nullptr);
}

static bool valid_digest(const unsigned char d[32], int diff) {
    for (int i = 0; i < diff / 8; ++i)
        if (d[i] != 0) return false;
    int bits = diff % 8;
    return bits == 0 || (d[diff / 8] >> (8 - bits)) == 0;
}

int main(int argc, char **argv) {
    int diff = 16, threads = omp_get_max_threads();
    std::string sched = "static", mode = "mine";
    uint64_t count = 262144;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--difficulty") diff = std::atoi(v.c_str());
        else if (a == "--threads") threads = std::atoi(v.c_str());
        else if (a == "--schedule") sched = v;
        else if (a == "--mode") mode = v;
        else if (a == "--count") count = std::strtoull(v.c_str(), nullptr, 10);
    }
    const bool fixed = (mode == "fixed");
    const uint64_t limit = fixed ? count : (1ULL << 32);
    // Mining searches one window at a time, so it can stop after a hit.
    const uint64_t window = fixed ? limit : (1ULL << 16);

    omp_set_num_threads(threads);
    omp_set_schedule(sched == "dynamic" ? omp_sched_dynamic : omp_sched_static,
                     sched == "dynamic" ? 1024 : 0);

    std::vector<EVP_MD_CTX *> ctx(threads);
    for (auto &c : ctx) c = EVP_MD_CTX_new();

    uint64_t best = UINT64_MAX, hashes = 0;
    const double t0 = omp_get_wtime();
    for (uint64_t base = 0; base < limit && best == UINT64_MAX; base += window) {
        const uint64_t end = std::min(base + window, limit);
        #pragma omp parallel for default(none) shared(ctx, base, end, diff) \
            schedule(runtime) reduction(min:best) reduction(+:hashes)
        for (uint64_t n = base; n < end; ++n) {
            unsigned char d[32];
            sha256_nonce(ctx[omp_get_thread_num()], static_cast<uint32_t>(n), d);
            ++hashes;
            if (valid_digest(d, diff) && n < best) best = n;
        }
    }
    const double ms = (omp_get_wtime() - t0) * 1000.0;

    const bool found = best != UINT64_MAX;
    unsigned char d[32] = {0};
    if (found) sha256_nonce(ctx[0], static_cast<uint32_t>(best), d);
    for (auto c : ctx) EVP_MD_CTX_free(c);

    std::printf("mode=%s schedule=%s threads=%d diff=%d found=%d nonce=%08x digest=",
                mode.c_str(), sched.c_str(), threads, diff, found,
                found ? static_cast<uint32_t>(best) : 0u);
    for (unsigned char byte : d) std::printf("%02x", byte);
    std::printf(" hashes=%llu elapsed_ms=%.3f hps=%.2f\n",
                static_cast<unsigned long long>(hashes), ms, hashes / (ms / 1000.0));
}
