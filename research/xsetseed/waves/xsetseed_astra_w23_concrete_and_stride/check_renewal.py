"""Check the rounded, reset and unrestricted automata against exact small-word optima."""
from fractions import Fraction
from itertools import product

from renewal_upper import build
import subprocess


def catalogue_input(prices):
    rows = []
    for word, price in prices.items():
        left = sum((digit & 1) << j for j, digit in enumerate(word))
        right = sum((digit >> 1) << j for j, digit in enumerate(word))
        rows.append(f"{len(word)} {left} {right} {price} 0\n")
    return "".join(rows)


def optimal_mean(prices, horizon):
    total = 0
    for word in product(range(4), repeat=horizon):
        prefix = [0]
        for end in range(1, horizon + 1):
            gain = prefix[-1]
            for length in range(1, end + 1):
                value = prices.get(word[end - length:end], 0)
                gain = max(gain, prefix[end - length] + value)
            prefix.append(gain)
        total += prefix[-1]
    return Fraction(total, 4**horizon)


def main():
    catalogs = [
        {(0, 0): 19, (0, 0, 0): 30, (0, 1, 0): 53, (1, 0): 21,
         (1, 2, 0, 1): 75, (0, 1, 2, 0): 91, (2, 3): 17},
        {(1,): 13, (1, 1): 29, (1, 1, 1, 1): 65, (2, 1): 27,
         (1, 2, 1): 54, (2, 1, 2, 1): 77, (3, 3, 3, 2): 77},
    ]
    exe = build()
    for i, prices in enumerate(catalogs):
        horizon = 7
        exact = optimal_mean(prices, horizon)
        for tick in (1, 4):
            rounded = {word: ((p + tick - 1) // tick) * tick for word, p in prices.items()}
            exact_rounded = optimal_mean(rounded, horizon) if tick > 1 else exact
            for cap in (1, 2, 4, 1024):
                stdout = subprocess.check_output([exe, str(horizon), str(cap), str(tick)],
                                                  input=catalogue_input(prices), text=True)
                _, _, used, h, scale, root, _, hi, _ = map(int, stdout.splitlines()[-1].split(','))
                assert h == horizon
                bound = Fraction(root, scale)
                assert bound >= exact_rounded >= exact
                # Concatenating independent finite optima gives a lower rate bound.
                assert Fraction(hi, scale) >= exact_rounded / horizon
                if cap == 1024:
                    assert used < cap and bound == exact_rounded
                if cap == 1 and i == 0:
                    assert bound > exact_rounded > 0
                print(i, h, cap, used, tick, exact, exact_rounded, bound, sep=',')


if __name__ == '__main__':
    print('catalogue,horizon,cap,states,tick,exact_mean,rounded_mean,upper_mean')
    main()
