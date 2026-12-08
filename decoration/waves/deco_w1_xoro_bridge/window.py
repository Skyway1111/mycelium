"""Four truncated outputs. Constructive 65-bit decoder, with bounded-fiber checking."""

import random

from model import M, U, linear_states, pack, rank, trace, unpack

STATES = list(linear_states(4))
START = (32, 33, 32, 33)
MASKS = (U << 32, (U - 1) << 32) * 2
# order.cpp searches all prefix interleavings and can regenerate this certificate.
PATH = "33322222222222222222222111111121231231231231212111111123232323233333"
TERMINAL = 3


def decode(targets, oracle, pins=()):
    basis = {}
    branches = 0

    def equation(mask, value=None):
        nonlocal branches
        row = mask << 1
        while row >> 1 and row.bit_length() - 1 in basis:
            row ^= basis[row.bit_length() - 1]
        if row >> 1:
            if value is None:
                value = oracle("row", mask)
                branches += 1
            basis[row.bit_length() - 1] = row ^ value
        elif value is not None and row != value:
            raise ValueError("inconsistent parity")
        else:
            value = row
        return value

    def carry(a, b, c):
        return (a & b) | ((a ^ b) & c)

    for j, value in pins:
        equation(1 << j, value)
    carries = {}
    boundary = {}
    heads = list(START)
    for n, k in enumerate(list(map(int, PATH)) + [TERMINAL]):
        i = heads[k]
        heads[k] += 1
        if k not in carries:
            boundary[k] = carries[k] = (
                oracle("carry", (k, "ca", i - 18)),
                oracle("carry", (k, "cb", i - 1)),
            )
            branches += 2
        ca, cb = carries[k]
        lo, hi = STATES[k]
        a, b, c = lo[i], lo[i - 17], hi[i - 17]
        equation(a ^ b ^ c, ((targets[k] >> i) & 1) ^ ca ^ cb)
        if n < len(PATH):
            l, u, v = equation(a), equation(b), equation(c)
            carries[k] = carry(u, v, ca), carry(l, u ^ v ^ ca, cb)
    state = sum(equation(1 << j) << j for j in range(128))
    records = trace(state & M, state >> 64)
    for k, (ca, cb) in boundary.items():
        if (
            ca != (records[k]["ca"] >> (START[k] - 18)) & 1
            or cb != (records[k]["cb"] >> (START[k] - 1)) & 1
        ):
            raise ValueError("inconsistent boundary")
    if any((r["out"] ^ t) & m for r, t, m in zip(records, targets, MASKS)):
        raise ValueError("inconsistent output")
    return state, branches


def enumerate_states(a, b, pins=()):
    if not (a & b & 1):
        return
    targets = [w << 32 for v in (a, b) for w in unpack(v)]

    class Branch(Exception):
        pass

    def search(prefix):
        it = iter(prefix)

        def nextbit(kind, key):
            bit = next(it, None)
            if bit is None:
                raise Branch
            return bit

        try:
            state, _ = decode(targets, nextbit, pins)
        except Branch:
            yield from search(prefix + (0,))
            yield from search(prefix + (1,))
        except ValueError:
            return
        else:
            yield state

    yield from search(())


def main():
    rng = random.Random(123)
    for run in range(100):
        l, h = rng.getrandbits(64), rng.getrandbits(64)
        state = l | (h << 64)
        rec = trace(l, h)
        targets = [r["out"] for r in rec]

        def oracle(kind, key, state=state, rec=rec):
            if kind == "row":
                return (key & state).bit_count() & 1
            k, word, i = key
            return (rec[k][word] >> i) & 1

        found, cost = decode(targets, oracle)
        assert found == state and cost == 65
        if run < 4:
            free = rng.sample(range(128), 8)
            pins = [(j, (state >> j) & 1) for j in range(128) if j not in free]
            a, b = [pack(targets[i] >> 32, targets[i + 1] >> 32) for i in (0, 2)]
            expected = []
            for z in range(256):
                other = state ^ sum(
                    (1 << bit) for k, bit in enumerate(free) if (z >> k) & 1
                )
                if all(
                    not ((r["out"] ^ t) & m)
                    for r, t, m in zip(trace(other & M, other >> 64), targets, MASKS)
                ):
                    expected.append(other)
            assert sorted(enumerate_states(a, b, pins)) == sorted(expected)
    print(
        "100/100 native transcripts at 65 guesses; four complete 8-free-bit fibers matched exhaustive search"
    )
    for starts in ((0, 0), (32, 32, 32, 32), START):
        rows = [
            lo[i] ^ lo[(i - 17) % 64] ^ hi[(i - 17) % 64]
            for k, s in enumerate(starts)
            for lo, hi in [STATES[k]]
            for i in range(s, 64)
        ]
        print("carry-conditioned rank", starts, rank(rows))


if __name__ == "__main__":
    main()
