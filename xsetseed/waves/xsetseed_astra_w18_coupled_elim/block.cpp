#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

// A block emits two adjacent XOR digits on each branch and three outgoing carries.
int main() {
    constexpr int width = 4, Q = 1 << width, M = Q - 1;
    std::vector<int> seen(8 * Q * Q * Q * Q, -1);
    int largest = 0, witness = -1;
    for (int g = 0; g < Q*Q*Q; ++g) {
        const int g0 = g & M, g1 = (g >> width) & M, g2 = g >> (2*width);
        int count = 0;
        for (int x0=0; x0<Q; ++x0) for (int x1=0; x1<Q; ++x1) for (int x2=0; x2<Q; ++x2) {
            const int y0=x0+g0, y1=x1+g1, y2=x2+g2;
            const int carries = (y0/Q) | ((y1/Q)<<1) | ((y2/Q)<<2);
            const int lowkey = (x0^x1) | ((x1^x2)<<width);
            const int highkey = ((y0^y1)&M) | (((y1^y2)&M)<<width);
            const int k = lowkey | (highkey<<(2*width)) | (carries<<(4*width));
            if (seen[k]!=g) { seen[k]=g; ++count; }
        }
        if (count>largest) { largest=count; witness=g; }
    }
    std::cout << "largest=" << largest << "/" << Q*Q*Q << " stride=" << witness << '\n';
    return largest==Q*Q*Q;
}
