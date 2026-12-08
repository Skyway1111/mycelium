"""Polynomial exact mixed-difference test over the power-of-two word ring."""


def module_basis(rows, modulus):
    rows = [r for r in rows if any(r)]
    out = []
    while rows:
        # Minimum 2-adic valuation makes every remaining pivot-column entry divisible.
        _, i, j = min((v & -v, i, j) for i, r in enumerate(rows) for j, v in enumerate(r) if v)
        pivot = rows.pop(i)
        power = pivot[j] & -pivot[j]
        unit = pow(pivot[j] // power, -1, modulus)
        pivot = [x * unit % modulus for x in pivot]
        out.append(pivot)
        remain = []
        for row in rows:
            coefficient = row[j] // power
            updated = [(x - coefficient*y) % modulus for x,y in zip(row,pivot)]
            if any(updated):
                remain.append(updated)
        rows = remain
    return out


def parity_module(forms, dimension, modulus):
    rows = []
    for k in range(dimension):
        bit = [(form >> k) & 1 for form in forms]
        signed = [[(v if not b else -v) % modulus for v,b in zip(row,bit)] for row in rows]
        rows = module_basis([*rows,*signed,bit],modulus)
    return rows


def phase_checks(n, sites, A, B):
    """Rows annihilating the origin's +/- phase vector iff D is unary-additive."""
    modulus = 1 << n
    weights = [((1 if i < n else -1) << (i % n + 1)) % modulus for i in sites]
    def forms(basis):
        return [sum(((v >> i) & 1) << k for k,v in enumerate(basis)) for i in sites]
    ma = parity_module(forms(A),len(A),modulus)
    mb = parity_module(forms(B),len(B),modulus)
    rows = [[w*x*y % modulus for w,x,y in zip(weights,u,v)] for u in ma for v in mb]
    return module_basis(rows,modulus)
