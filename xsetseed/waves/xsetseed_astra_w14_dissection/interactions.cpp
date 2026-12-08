// Rank of all syndrome ANF coefficients whose supports contain prescribed raw variables.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using Word = std::uint64_t;

int main(int argc, char** argv) {
    if (argc != 4) throw std::runtime_error("word width, cube dimension, subset size");
    int n = std::stoi(argv[1]), d = std::stoi(argv[2]), q = std::stoi(argv[3]);
    if (d > 25 || n > 64 || q < 1 || q > d) throw std::runtime_error("range");
    unsigned count = 1u << d, full = count-1;
    std::vector<Word> anf(count);
    std::cin.read(reinterpret_cast<char*>(anf.data()), count * sizeof(Word));
    if (!std::cin || std::endian::native != std::endian::little) throw std::runtime_error("ANF input");
    std::array<unsigned,65> ranks{};
    for (unsigned subset = 0; subset < count; ++subset) {
        if (std::popcount(subset) != q) continue;
        unsigned free = full ^ subset, bits = free;
        std::array<Word,64> basis{};
        int rank = 0;
        while (true) {
            Word word = anf[subset | bits];
            while (word) {
                int pos = 63 - std::countl_zero(word);
                if (!basis[pos]) {
                    basis[pos] = word;
                    ++rank;
                    break;
                }
                word ^= basis[pos];
            }
            if (rank == n || bits == 0) break;
            bits = (bits-1) & free;
        }
        ++ranks[rank];
    }
    for (int i=0; i<=n; ++i) if (ranks[i]) std::cout << i << '=' << ranks[i] << ' ';
    std::cout << '\n';
}
