"""Exact finite-group check of the middle-chunk smoothing lemma."""
import json
import sys


def check(n):
    a, b = (30*n+32)//64, (27*n+32)//64
    k = max(1, a//4)
    period, length = 1 << b, 1 << (b-k)
    stride = 1 << (n-2*b)
    allowance = ((1 << (n-a))-1)//stride
    noise = 1 << (allowance.bit_length()-1)
    positive = 0
    worst, best = length**2*noise, 0
    for multiplier in range(1, period, 2):
        hist = [0]*period
        for difference in range(1-length, length):
            hist[(multiplier*difference) % period] += length-abs(difference)
        total = sum(hist[:noise])
        minimum = total
        for start in range(1, period):
            total += hist[(start+noise-1) % period] - hist[start-1]
            minimum = min(minimum, total)
        positive += 2*period*minimum >= length**2*noise
        worst, best = min(worst, minimum), max(best, minimum)
    return dict(n=n,k=k,period=period,interval=length,noise=noise,
                probabilities_denominator=length**2*noise,
                odd_multipliers=period//2,meeting_half_uniform=positive,
                least_minimum_atom_numerator=worst,greatest_minimum_atom_numerator=best)


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        print(json.dumps(check(n)), flush=True)
