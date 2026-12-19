#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <omp.h>
#include <openssl/evp.h>

static bool valid_digest(const unsigned char d[32], int diff) {
    int bytes = diff / 8;
    int bits = diff % 8;
    for (int i = 0; i < bytes; ++i) if (d[i] != 0) return false;
    if (bits > 0 && (d[bytes] & (0xFFu << (8 - bits))) != 0) return false;
    return true;
}

int main(int argc, char** argv) {
    std::string header = "PDC2026-PARALLEL-MINING";
    int diff = 16;
    int threads = 4;
    std::string sched = "static";
    bool fixed = false;
    uint64_t count = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--difficulty" && i + 1 < argc) diff = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--schedule" && i + 1 < argc) sched = argv[++i];
        else if (a == "--mode" && i + 1 < argc) fixed = (std::string(argv[++i]) == "fixed");
        else if (a == "--count" && i + 1 < argc) count = std::strtoull(argv[++i], nullptr, 10);
    }

    uint64_t limit = fixed ? count : 4294967296ULL;
    if (limit > 4294967296ULL) limit = 4294967296ULL;

    omp_set_num_threads(threads);
    if (sched == "dynamic") omp_set_schedule(omp_sched_dynamic, 4096);
    else { sched = "static"; omp_set_schedule(omp_sched_static, 0); }

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total = 0;
    bool found = false;
    uint32_t best = 0xFFFFFFFFu;
    unsigned char best_d[32] = {0};
    int stop_flag = 0;

    #pragma omp parallel reduction(+:total)
    {
        EVP_MD_CTX* ctx = EVP_MD_CTX_new();
        uint64_t local_n = 0;
        char buf[16];
        unsigned char d[32];
        unsigned int len = 0;

        #pragma omp for schedule(runtime)
        for (uint64_t n = 0; n < limit; ++n) {
            int stopped = 0;
            uint32_t cur_best = 0xFFFFFFFFu;
            #pragma omp atomic read
            stopped = stop_flag;
            #pragma omp atomic read
            cur_best = best;
            if (!fixed && stopped && n > cur_best) continue;

            std::snprintf(buf, sizeof(buf), "%08x", static_cast<uint32_t>(n));
            std::string msg = header + buf;
            EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
            EVP_DigestUpdate(ctx, msg.data(), msg.size());
            EVP_DigestFinal_ex(ctx, d, &len);
            ++local_n;

            if (valid_digest(d, diff)) {
                uint32_t cand = static_cast<uint32_t>(n);
                #pragma omp critical
                {
                    if (!found || cand < best) {
                        found = true;
                        best = cand;
                        std::memcpy(best_d, d, 32);
                    }
                    if (!fixed) stop_flag = 1;
                }
            }
        }
        EVP_MD_CTX_free(ctx);
        total += local_n;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double hps = ms > 0 ? (total / (ms / 1000.0)) : 0.0;

    std::printf("mode=%s schedule=%s threads=%d diff=%d found=%d nonce=%08x hashes=%llu elapsed_ms=%.3f hps=%.2f\n",
                fixed ? "fixed" : "mine", sched.c_str(), threads, diff, found ? 1 : 0,
                found ? best : 0u, (unsigned long long)total, ms, hps);
    return 0;
}
