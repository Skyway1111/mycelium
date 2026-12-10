#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>

using Word = uint64_t;
using Wide = __uint128_t;
using Rows = std::array<Word, 64>;

std::string decimal(Wide n) {
    if (n < 10) return std::string(1, '0' + int(n));
    return decimal(n / 10) + char('0' + int(n % 10));
}

Word convolution(Word taps, Word input) {
    Word result = 0;
    while (input) {
        result ^= taps << std::countr_zero(input);
        input &= input - 1;
    }
    return result;
}

int rank(const Rows& rows, int height) {
    Rows pivots{};
    int dimension = 0;
    for (int j = 0; j < height; ++j) {
        Word x = rows[j];
        while (x) {
            int bit = std::countr_zero(x);
            if (!pivots[bit]) {
                pivots[bit] = x;
                ++dimension;
                break;
            }
            x ^= pivots[bit];
        }
    }
    return dimension;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    Word taps = std::stoull(argv[1], nullptr, 0);
    if (!(taps & 1)) return 2;
    Word inverse = 1;
    for (int i = 1; i < 64; ++i) {
        if ((convolution(taps, inverse) >> i) & 1) inverse ^= Word(1) << i;
    }
    auto unmixed = [&](Word x) {
        Word w = convolution(inverse, x);
        return w ^ (w >> 27) ^ (w >> 54);
    };

    for (int arg = 2; arg < argc; ++arg) {
        int s = std::stoi(argv[arg]);
        if (s < 1 || s >= 64) return 2;
        int h = 64 - s, d = std::min(s, h);
        Word mask = (Word(1) << s) - 1;
        Rows w{}, x{};
        std::array<Rows, 64> forms{};
        for (int i = 0; i < h; ++i) {
            Word y = Word(1) << (s + i);
            w[i] = y ^ (y >> 27);
            x[i] = convolution(taps, w[i]);
        }
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < h; ++j) {
                Word polar = (x[i] & x[j]) ^ convolution(taps, w[i] & w[j]);
                Word syndrome = unmixed(polar) & mask;
                if (h <= s) {
                    forms[i][j] = syndrome;
                } else {
                    while (syndrome) {
                        int bit = std::countr_zero(syndrome);
                        forms[bit][i] |= Word(1) << j;
                        syndrome &= syndrome - 1;
                    }
                }
            }
        }

        Wide count = 0;
        Rows rows{};
        for (Word index = 0; index < (Word(1) << d); ++index) {
            if (index) {
                // Gray-code order changes one argument bit or one character bit.
                const auto& delta = forms[std::countr_zero(index)];
                for (int j = 0; j < h; ++j) rows[j] ^= delta[j];
            }
            count += Wide(1) << (h - rank(rows, h));
        }
        std::cout << s << ',' << taps << ',' << decimal(count) << ',' << h + d << '\n';
    }
}
