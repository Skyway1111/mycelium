"""Exact supporting hyperplanes for labeled prism restrictions of deformed products."""

import sys
from collections import Counter
from functools import cache
from itertools import permutations, product
from math import gcd, lcm, prod
from pathlib import Path
from random import Random

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w13_activeedge")
)
from polytopes import determinant, span_rank, ziegler_rows


def example(sides):
    r = len(sides)
    d = 2 * r - 4
    levels = [ziegler_rows(m, r)[i] for i, m in enumerate(sides)]
    labels = tuple(product(*(range(m) for m in sides)))
    points = []
    for point in full_vertices(levels):
        projected = point[-4:]
        scale = lcm(*(x.denominator for x in projected))
        points.append(tuple(int(x * scale) for x in projected) + (scale,))
    assert len(set(points)) == len(labels) == prod(sides)

    @cache
    def certificate(normals):
        coeff = [
            (-1) ** i * determinant(normals[:i] + normals[i + 1 :])
            for i in range(d + 1)
        ]
        if min(coeff) > 0 or max(coeff) < 0:
            return tuple(abs(x) for x in coeff)
        return ()

    faces = []
    direction_counts = Counter()
    for i, j in permutations(range(r), 2):
        fixed = [h for h in range(r) if h not in (i, j)]
        for frozen in product(*(range(sides[h]) for h in fixed)):
            vals = dict(zip(fixed, frozen))
            for edge in range(sides[j]):
                actives = [
                    row
                    for h in range(r)
                    if h != i
                    for row in (
                        [levels[h][edge]]
                        if h == j
                        else [levels[h][vals[h]], levels[h][(vals[h] + 1) % sides[h]]]
                    )
                ]
                coeff = certificate(tuple(a[:d] for a in actives))
                if not coeff:
                    continue
                plane = [
                    sum(c * a[k] for c, a in zip(coeff, actives))
                    for k in range(2 * r + 1)
                ]
                assert not any(plane[:d])
                common = gcd(*plane)
                normal = tuple(x // common for x in plane[d:-1]) + (
                    -plane[-1] // common,
                )
                values = [sum(a * b for a, b in zip(normal, p)) for p in points]
                assert max(values) == 0
                members = {v for v, s in enumerate(values) if s == 0}
                expected = {
                    v
                    for v, label in enumerate(labels)
                    if all(label[h] == vals[h] for h in fixed)
                    and label[j] in (edge, (edge - 1) % sides[j])
                }
                assert (
                    members == expected and span_rank([points[v] for v in members]) == 4
                )
                faces.append(members)
                direction_counts.update((v, i) for v in members)
    assert (
        set(direction_counts.values()) == {2}
        and len(direction_counts) == len(labels) * r
    )
    assert len(set(map(frozenset, faces))) == len(faces)
    rng = Random(241)
    tests = 0
    for idx in range(101):
        keep_rows = (
            set(range(len(labels)))
            if idx == 0
            else {i for i in range(len(labels)) if rng.random() < 0.83}
        )
        keep_faces = [f & keep_rows for f in faces if idx == 0 or rng.random() < 0.87]
        row_degrees = Counter(v for f in keep_faces for v in f)
        degree = min(
            min((row_degrees[v] for v in keep_rows), default=0),
            min(map(len, keep_faces), default=0),
        )
        if degree:
            assert degree**degree <= 2**degree * len(keep_rows) ** 2
        if idx == 0:
            full_degree = degree
        tests += 1
    if sides == (4, 4, 4, 4):
        assert (
            full_degree == 8
            and full_degree**full_degree == 2**full_degree * len(labels) ** 2
        )
    print(
        "sides, vertices, supporting planes, slacks, min degree, restrictions",
        sides,
        len(labels),
        len(faces),
        len(labels) * len(faces),
        full_degree,
        tests,
    )


def full_vertices(levels):
    # A fiber's adjacent-pair solutions depend affinely on the preceding coordinates.
    from fractions import Fraction as F

    base = [()]
    for k, level in enumerate(levels):
        following = []
        for point in base:
            rhs = [a[-1] - sum(x * y for x, y in zip(a, point)) for a in level]
            for i in range(len(level)):
                j = (i + 1) % len(level)
                a, b = level[i][2 * k : 2 * k + 2], level[j][2 * k : 2 * k + 2]
                det = a[0] * b[1] - a[1] * b[0]
                x = F(rhs[i] * b[1] - rhs[j] * a[1], det)
                y = F(a[0] * rhs[j] - b[0] * rhs[i], det)
                slacks = [
                    v - row[2 * k] * x - row[2 * k + 1] * y
                    for row, v in zip(level, rhs)
                ]
                assert min(slacks) == 0 and slacks.count(0) == 2
                following.append((*point, x, y))
        base = following
    return base


if __name__ == "__main__":
    example((4, 4, 4, 4))
    example((4, 6, 8))
