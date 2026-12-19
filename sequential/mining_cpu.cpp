#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <openssl/evp.h>

static bool has_leading_zero_bits(const uint8_t digest[32], int difficulty) {
    int full_bytes = difficulty / 8;
    int rem_bits = difficulty % 8;

    for (int i = 0; i < full_bytes; ++i) {
        if (digest[i] != 0) return false;
    }
    if (rem_bits > 0) {
        uint8_t mask = static_cast<uint8_t>(0xFFu << (8 - rem_bits));
        if ((digest[full_bytes] & mask) != 0) return false;
    }
    return true;
}

static std::string to_hex(const uint8_t* data, size_t len) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < len; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(data[i]);
    }
    return oss.str();
}

static void sha256_bytes(EVP_MD_CTX* ctx, const std::string& msg, uint8_t out[32]) {
    unsigned int out_len = 0;
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    EVP_DigestUpdate(ctx, msg.data(), msg.size());
    EVP_DigestFinal_ex(ctx, out, &out_len);
}

int main(int argc, char* argv[]) {
    std::string header = "PDC2026-PARALLEL-MINING";
    int difficulty = 16;
    std::string mode = "mine";
    uint64_t fixed_count = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--difficulty" && i + 1 < argc) {
            difficulty = std::atoi(argv[++i]);
        } else if (arg == "--header" && i + 1 < argc) {
            header = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--count" && i + 1 < argc) {
            fixed_count = std::strtoull(argv[++i], nullptr, 10);
        }
    }

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) {
        std::cerr << "Failed to create EVP_MD_CTX\n";
        return 1;
    }

    auto start = std::chrono::steady_clock::now();

    uint64_t attempts = 0;
    bool found = false;
    uint32_t best_nonce = 0;
    uint8_t best_digest[32] = {0};

    uint64_t limit = (mode == "fixed") ? fixed_count : 4294967296ULL;
    if (limit > 4294967296ULL) limit = 4294967296ULL;

    char nonce_buf[16];
    for (uint64_t n = 0; n < limit; ++n) {
        std::snprintf(nonce_buf, sizeof(nonce_buf), "%08x", static_cast<uint32_t>(n));
        std::string msg = header + nonce_buf;

        uint8_t digest[32];
        sha256_bytes(ctx, msg, digest);
        ++attempts;

        if (has_leading_zero_bits(digest, difficulty)) {
            if (!found || static_cast<uint32_t>(n) < best_nonce) {
                best_nonce = static_cast<uint32_t>(n);
                std::memcpy(best_digest, digest, 32);
                found = true;
            }
            if (mode == "mine") {
                break;
            }
        }
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double elapsed_sec = elapsed_ms / 1000.0;
    double throughput = (elapsed_sec > 0.0) ? (static_cast<double>(attempts) / elapsed_sec) : 0.0;

    EVP_MD_CTX_free(ctx);

    std::cout << "mode=" << mode
              << " difficulty=" << difficulty
              << " found=" << (found ? 1 : 0)
              << " nonce=" << std::hex << std::setw(8) << std::setfill('0') << best_nonce << std::dec
              << " nonce_dec=" << best_nonce
              << " digest=" << (found ? to_hex(best_digest, 32) : std::string(64, '0'))
              << " hashes=" << attempts
              << " elapsed_ms=" << std::fixed << std::setprecision(3) << elapsed_ms
              << " hashes_per_sec=" << std::setprecision(2) << throughput
              << "\n";

    return 0;
}
