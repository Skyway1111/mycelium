"""Exact supports for products and four-polytopes glued along small and large facets."""

from fractions import Fraction as F
from itertools import combinations, permutations
from math import prod


def determinant(matrix):
    n = len(matrix)
    return sum(
        (-1) ** sum(i > j for k, i in enumerate(p) for j in p[k + 1 :])
        * prod(matrix[i][p[i]] for i in range(n))
        for p in permutations(range(n))
    )


def plane(points):
    matrix = [(*v, 1) for v in points]
    return tuple(
        (-1) ** i * determinant([r[:i] + r[i + 1 :] for r in matrix]) for i in range(5)
    )


def dot(h, v):
    return sum(x * y for x, y in zip(h, (*v, 1)))


def deg(rows, cols):
    a = [set(s) for s in rows]
    b = [{i for i, s in enumerate(rows) if j in s} for j in range(cols)]
    todo = {(i, j) for i, n in enumerate([len(a), len(b)]) for j in range(n)}
    best = 0
    sides = [a, b]
    while todo:
        i, j = min(todo, key=lambda t: len(sides[t[0]][t[1]]))
        todo.remove((i, j))
        best = max(best, len(sides[i][j]))
        for u in sides[i][j]:
            sides[1 - i][u].remove(j)
    return best


def verify(vertices, faces):
    n = len(vertices)
    rows = [set() for _ in vertices]
    for j, (h, ids) in enumerate(faces):
        values = [dot(h, x) for x in vertices]
        assert min(values) == 0 and {i for i, x in enumerate(values) if x == 0} == ids
        points = [vertices[i] for i in sorted(ids)]
        assert any(any(plane(c)) for c in combinations(points, 4))
        for i in ids:
            rows[i].add(j)
    return n, len(faces), n * len(faces), deg(rows, len(faces))


def polygon(m):
    points = [(i, i * i) for i in range(m)]
    edges = [(-(2 * i + 1), 1, i * (i + 1)) for i in range(m - 1)] + [(m - 1, -1, 0)]
    for i, h in enumerate(edges):
        assert [j for j, p in enumerate(points) if dot(h, p) == 0] == sorted(
            [i, (i + 1) % m]
        )
        assert min(dot(h, p) for p in points) == 0
    return points, edges


def prism(m):
    poly, edges = polygon(m)
    base = [(x, y, 0) for x, y in poly] + [(0, 0, 1)]
    vs = [(*v, t) for t in (0, 1) for v in base]
    h3 = [(a, b, -c, c) for a, b, c in edges] + [(0, 0, 1, 0)]
    faces = []
    for h in [(a, b, c, 0, d) for a, b, c, d in h3] + [
        (0, 0, 0, 1, 0),
        (0, 0, 0, -1, 1),
    ]:
        faces.append((h, {i for i, v in enumerate(vs) if dot(h, v) == 0}))
    return verify(vs, faces)


def stack(m, steps):
    poly, edges = polygon(m)
    vs = [(x, y, 0, 0) for x, y in poly] + [(0, 0, 1, 0), (0, 0, 0, 1)]
    inequalities = [(a, b, -c, -c, c) for a, b, c in edges] + [
        (0, 0, 1, 0, 0),
        (0, 0, 0, 1, 0),
    ]
    fs = [(h, {i for i, p in enumerate(vs) if dot(h, p) == 0}) for h in inequalities]
    # Stack on a predetermined chain of simplices, always using an exact exterior point.
    idx = 0
    for _ in range(steps):
        h, ids = fs.pop(idx)
        assert len(ids) == 4
        center = tuple(sum(F(vs[i][k], 4) for i in ids) for k in range(4))
        axis = next(i for i, v in enumerate(h[:4]) if v)
        sign = 1 if h[axis] > 0 else -1
        delta = F(1)
        for other, _ in fs:
            if other[axis] * sign > 0:
                delta = min(delta, dot(other, center) / (2 * other[axis] * sign))
        new = tuple(
            x - (delta * sign if j == axis else 0) for j, x in enumerate(center)
        )
        assert dot(h, new) < 0 and all(dot(o, new) > 0 for o, _ in fs)
        idx = len(fs)
        for v in sorted(ids):
            face = ids - {v}
            normal = plane([vs[i] for i in sorted(face)] + [new])
            if dot(normal, vs[v]) < 0:
                normal = tuple(-x for x in normal)
            fs.append((normal, face | {len(vs)}))
        vs.append(new)
    return verify(vs, fs)


def glued_fan(m, blocks):
    """Glue product blocks along prism facets, all containing one common m-gon."""
    p, pe = polygon(m)
    n = 2 * blocks + 2
    q, qe = polygon(n)
    sx, sy = map(sum, zip(*p))
    centered = [(m * x - sx, m * y - sy) for x, y in p]
    supports = [(a, b, m * c + a * sx + b * sy) for a, b, c in pe]
    assert all(c > 0 for _, _, c in supports)
    cells = [{0, 2 * i + 1, 2 * i + 2, 2 * i + 3} for i in range(blocks)]
    planes = [(i * (i + 2), -i, n**4) for i in range(blocks)]
    scale = [min(dot(h, y) for h in planes) for y in q]
    assert min(scale) > 0
    vertices = [(r * x, r * y, *u) for u, r in zip(q, scale) for x, y in centered]
    faces = []
    for j, (a, b, c) in enumerate(qe):
        ids = {i + m * k for i in range(m) for k in (j, (j + 1) % n)}
        faces.append(((0, 0, a, b, c), ids))
    for cell, h in zip(cells, planes):
        assert {j for j, u in enumerate(q) if dot(h, u) == scale[j]} == cell
        for i, (a, b, c) in enumerate(supports):
            ids = {j + m * k for j in (i, (i + 1) % m) for k in cell}
            faces.append(((a, b, *(c * v for v in h)), ids))
    ridge = set(range(m))
    assert sum(ridge <= ids for _, ids in faces) == 2
    for i in range(1, blocks):
        shared = cells[i - 1] & cells[i]
        slope = 2 * i + 1
        assert shared == {0, slope}
        distances = [eta - slope * xi for _, _, xi, eta in vertices]
        cut = {j for j, v in enumerate(distances) if not v}
        assert ridge < cut and cut == {r + m * k for r in range(m) for k in shared}
        assert min(distances) < 0 < max(distances)
    return verify(vertices, faces)


def planar_counts(m):
    # Every selected vertex/face restriction of a pyramid on an m-gon.
    faces = [(1 << m) - 1] + [
        (1 << m) | (1 << i) | (1 << ((i + 1) % m)) for i in range(m)
    ]
    for v in range(1 << (m + 1)):
        for flag in range(1 << (m + 1)):
            use = [v & f for j, f in enumerate(faces) if flag >> j & 1]
            sizes = [sum(mask >> i & 1 for mask in use) for i in range(m + 1)]
            b2 = sum(d == 2 for d in sizes)
            high = [d for d in sizes if d >= 3]
            assert b2 <= 6 * len(use) and sum(d - 1 for d in high) <= 4 * len(use)
            assert sum(sizes) <= v.bit_count() + 10 * len(use)
    return 1 << (2 * (m + 1))


if __name__ == "__main__":
    for m, steps, blocks in [(5, 2, 2), (9, 4, 3), (17, 6, 5)]:
        print(
            "polygon sides, prism product, stacked double pyramid",
            m,
            prism(m),
            stack(m, steps),
        )
        print("blocks, glued fan", blocks, glued_fan(m, blocks))
    print("all planar restrictions", sum(planar_counts(m) for m in (4, 5, 6)))
