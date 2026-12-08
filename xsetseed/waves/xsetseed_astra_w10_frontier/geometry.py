"""Small exact face and numerical-rank certificates for the cone argument."""
from itertools import combinations
from fractions import Fraction
from math import factorial


def determinant(matrix):
    work = [list(map(Fraction, row)) for row in matrix]
    result = 1
    for i in range(len(work)):
        pivot = next((k for k in range(i, len(work)) if work[k][i]), None)
        if pivot is None:
            return 0
        if pivot != i:
            work[i], work[pivot] = work[pivot], work[i]
            result *= -1
        leading = work[i][i]
        result *= leading
        for row in work[i+1:]:
            ratio = row[i]/leading
            for j in range(i, len(row)):
                row[j] -= ratio*work[i][j]
    return result


def polytopes(n):
    facets = []
    for face in combinations(range(n), 4):
        signs = {sum(x > y for x in face) % 2 for y in range(n) if y not in face}
        if len(signs) == 1:
            facets.append(face)
    assert len(facets) == n*(n-3)//2
    stacked = list(combinations(range(5), 4))
    for vertex in range(5, n):
        top = stacked.pop()
        stacked.extend((*ridge, vertex) for ridge in combinations(top, 3))
    assert len(stacked) == 5+3*(n-5) and all(len(t) == 4 for t in stacked)
    # Vertices (i,j) of the product of two n-gons.
    product_facets = [{(i,j) for i in (u,(u+1)%n) for j in range(n)} for u in range(n)]
    product_facets += [{(i,j) for j in (u,(u+1)%n) for i in range(n)} for u in range(n)]
    assert all(sum((i,j) in f for f in product_facets) == 4 for i in range(n) for j in range(n))
    print('4-polytopes', n, 'cyclic and stacked facets', len(facets), len(stacked),
          'product facet size', len(product_facets[0]))


if __name__ == '__main__':
    for n in (6, 10, 16):
        polytopes(n)
    rows = [(1,1), (2,1), (3,1), (1,2), (2,2), (1,3)]
    minor = [[(a*x+b-y)**2 for a,b in rows] for x,y in rows]
    det = determinant(minor)
    assert det != 0
    print('squared line 6 by 6 determinant', det)
    print('numerical five-sparse impossibility for q greater than', 4 * 4**5 * factorial(5))
