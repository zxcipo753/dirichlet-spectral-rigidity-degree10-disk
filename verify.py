"""Exact finite certificates for degree-ten Dirichlet rigidity. Python >=3.8 and NumPy."""

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product, zip_longest
from math import comb, factorial, gcd, isqrt, prod

import numpy as np


PRIME = 65537
IMAG = 256
LIMIT = 460
PROFILE = {2: (3, 4), 3: (2, 1), 4: (5, 7), 5: (11, -3), 6: (6, 5),
           7: (13, 1), 8: (7, 8), 9: (4, 3), 10: (2, -9)}
INVERSE = [0] + [pow(value, -1, PRIME) for value in range(1, PRIME)]
MINOR_ROWS = (0, 6, 7, 12, 13, 18, 19, 24, 25, 30, 31, 36, 37, 42, 43, 48, 49,
              54, 55, 60, 61, 21, 26, 32, 33, 38, 39, 44, 45, 46, 50, 51, 52,
              56, 57, 58, 59, 62, 63, 64)


def split_profile(sign):
    return {mode: (real + sign * IMAG * imag) % PRIME
            for mode, (real, imag) in PROFILE.items()}


def rank_mod(matrix, prime=PRIME):
    rows = [[int(value) % prime for value in row] for row in matrix]
    rank = 0
    for column in range(len(rows[0])):
        pivot = next((index for index in range(rank, len(rows)) if rows[index][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inverse = pow(rows[rank][column], -1, prime)
        for index in range(rank + 1, len(rows)):
            factor = rows[index][column] * inverse % prime
            rows[index] = [(value - factor * base) % prime
                           for value, base in zip(rows[index], rows[rank])]
        rank += 1
    return rank


def exact_det(matrix):
    """Bareiss elimination on an ordered square minor, not on the pivot trace."""
    rows = [list(map(int, row)) for row in matrix]
    size = len(rows)
    assert all(len(row) == size for row in rows)
    sign = previous = 1
    for column in range(size - 1):
        pivot = next((index for index in range(column, size) if rows[index][column]), None)
        if pivot is None:
            return 0
        if pivot != column:
            rows[pivot], rows[column] = rows[column], rows[pivot]
            sign *= -1
        lead = rows[column][column]
        for row in rows[column + 1:]:
            for index in range(column + 1, size):
                row[index], remainder = divmod(lead * row[index] - row[column] * rows[column][index], previous)
                assert remainder == 0
        previous = lead
    return sign * rows[-1][-1]


def ratios(angular, node, depth, outside=False):
    direction = 1 if outside else -1
    fraction = 0
    result = [0]
    for distance in range(1, depth + 1):
        mode = angular + direction * distance
        result.append((direction * (fraction - mode)) % PRIME)
        if distance != depth:
            denominator = (2 * mode - fraction) % PRIME
            if not denominator:
                return None
            fraction = node * INVERSE[denominator] % PRIME
    return result


def samples(angular, count, outer_depth=0):
    nodes, inside, outside = [], [], []
    for node in range(11, 4000):
        inner = ratios(angular, node, angular)
        outer = ratios(angular, node, outer_depth, True)
        if inner and outer:
            nodes.append(node)
            inside.append(inner)
            outside.append(outer)
            if len(nodes) == count:
                return tuple(np.array(data, dtype=np.int64).T.copy()
                             for data in (nodes, inside, outside))
    raise ArithmeticError('not enough regular nodes')


@lru_cache(None)
def weights(size):
    powers = np.zeros((2, LIMIT + 2, size), dtype=np.int64)
    powers[:, 0, 0] = 1
    for channel, sign in enumerate((1, -1)):
        profile = split_profile(sign)
        series = [profile[10 - index] for index in range(size)]
        for degree in range(1, LIMIT + 2):
            powers[channel, degree] = np.convolve(
                powers[channel, degree - 1], series)[:size] % PRIME
    table = np.zeros((2, size, LIMIT + 1, size), dtype=np.int64)
    for target in range(size):
        table[:, target, :, :target + 1] = powers[:, :0:-1, target::-1]
    return table.reshape(2, size, -1)


def minimal(gap, count):
    angular = gap // 2
    length = (gap + 9) // 10
    size = 10 * length - gap + 1
    assert gap % 2 == 0 and 1 <= size <= 9 and length <= LIMIT + 1
    nodes, inside, unused = samples(angular, count)
    shift = 10 * np.arange(length)[:, None] - np.arange(size)[None, :]
    shift[0] = 0
    distance = np.minimum(shift, gap - shift)
    assert distance[1:].min() >= 2
    squared = ((angular - distance) ** 2)[:, :, None]
    deriv = np.empty((length + 1, length, size, count), dtype=np.int64)
    deriv[0] = 1
    deriv[1] = inside[distance]
    deriv[0, 0] = 0
    deriv[1, 0] = 1
    for order in range(length - 1):
        stop = length - order - 1
        total = ((order + 1) * (2 * order + 1) * deriv[order + 1, :stop]
                 + (order ** 2 + nodes - squared[:stop]) * deriv[order, :stop])
        if order:
            total += (2 * nodes) * deriv[order - 1, :stop]
        if order >= 2:
            total += nodes * deriv[order - 2, :stop]
        factor = INVERSE[(order + 1) * (order + 2) % PRIME]
        deriv[order + 2, :stop] = (-total % PRIME) * factor % PRIME
    amplitudes = np.zeros((2, length + 1, size, count), dtype=np.int64)
    amplitudes[:, 0, 0] = 1
    table = weights(size)
    indices = np.arange(length)
    for degree in range(1, length + 1):
        sources = indices[:degree]
        terms = amplitudes[:, :degree] * deriv[degree - sources, sources] % PRIME
        result = table[:, :, -degree * size:] @ terms.reshape(2, degree * size, count)
        amplitudes[:, degree] = -result % PRIME
    return -amplitudes[:, length, -1] % PRIME, inside, nodes


def doublet_case(gap):
    for count in (7, 12, 20, 32):
        (plus, minus), inside, nodes = minimal(gap, count)
        base = [np.ones_like(nodes), plus, minus]
        real = (plus + minus) * INVERSE[2] % PRIME
        imag = (plus - minus) * INVERSE[2 * IMAG] % PRIME
        assert np.array_equal((real + IMAG * imag) % PRIME, plus)
        assert np.array_equal((real - IMAG * imag) % PRIME, minus)
        if gap < 20:
            if rank_mod(zip(*base)) == 3:
                return gap, count, 3, 0
            continue
        ninth = inside[9]
        common = [plus, minus, ninth * plus, ninth * minus]
        first = rank_mod(zip(*common, base[0], ninth, ninth ** 2))
        h7, h8, h9 = (-INVERSE[2] - inside[7:10]) % PRIME
        literal = [real, imag, h9 * real, h9 * imag]
        first_matrix = list(zip(base[0], h9, h9 ** 2, *literal))
        assert first == rank_mod(first_matrix)
        second = 0
        if gap % 10 == 8:
            def special(sign):
                profile = split_profile(sign)
                return profile[8] * pow(profile[10], gap // 10, PRIME) % PRIME
            cross = (special(-1) * plus - special(1) * minus) % PRIME
            second = rank_mod(zip(*common, inside[8] * cross, inside[7] * plus, inside[7] * minus))
            real_part = (special(1) + special(-1)) * INVERSE[2] % PRIME
            imag_part = (special(1) - special(-1)) * INVERSE[2 * IMAG] % PRIME
            projection = (real_part * imag - imag_part * real) % PRIME
            assert np.array_equal(2 * IMAG * projection % PRIME, cross)
            second_matrix = list(zip(*literal, h8 * projection, h7 * real, h7 * imag))
            assert second == rank_mod(second_matrix)
        if first == 7 and second == (7 if gap % 10 == 8 else 0):
            assert count == 7
            first_det = exact_det(first_matrix) % PRIME
            second_det = exact_det(second_matrix) % PRIME if second else 0
            assert first_det and bool(second_det) == (gap % 10 == 8)
            return gap, count, first, second, first_det, second_det
    raise ArithmeticError(('rank failure', gap))


def check_doublets(limit, jobs):
    assert (LIMIT + 1) * 9 * (PRIME - 1) ** 2 < 2 ** 63
    assert ((5 * LIMIT + 4) ** 2 + 4 * PRIME + 4 * (LIMIT + 1) ** 2) * PRIME < 2 ** 63
    assert 2 <= limit <= LIMIT
    gaps = [10 * block + tail for block in range(limit, 1, -1) for tail in (2, 4, 6, 8)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = []
        for result in pool.map(doublet_case, gaps):
            results.append(result)
            if len(results) % 200 == 0:
                print('Doublet gaps:', len(results), 'of', len(gaps), flush=True)
    assert [entry[0] for entry in results] == gaps
    assert all(first == 7 and second == (7 if gap % 10 == 8 else 0)
               for gap, count, first, second, *_ in results)
    if limit == LIMIT:
        first_dets = [entry[4] for entry in results]
        second_dets = [entry[5] for entry in results if entry[0] % 10 == 8]
        assert first_dets[:4] == [45648, 57548, 17090, 11612] and second_dets[0] == 19954
        for values, expected in ((first_dets, (1836, 60198, 29019)), (second_dets, (459, 62471, 37796))):
            assert (len(values), sum(values) % PRIME, prod(values) % PRIME) == expected
        print('Literal determinant sums/products mod 65537: T1 60198/29019; T2 62471/37796')
    print('T1:', len(results), 'T2:', len(results) // 4, 'all rank 7, max nodes:',
          max(entry[1] for entry in results), flush=True)


RETURNS = range(1, 7)
SMALL = Fraction(1, 1024)


def disk_branches(length):
    """Once q divides the integer length, find the order by the cosine recurrence."""
    branches = []
    for links in range(2, length + 1):
        chord = Fraction(length, links)
        cosine = 2 - chord**2
        previous, current = 2, cosine
        first_hit = None
        for step in range(1, links + 1):
            if current == 2 and first_hit is None:
                first_hit = step
            previous, current = current, cosine * current - previous
        if previous == 2:
            assert length % links == 0 and first_hit in (2, 6)
            for winding in range(1, links):
                if links // gcd(winding, links) == first_hit:
                    branches.append((winding, links))
    return sorted(branches)


def check_windows():
    windows = {6: [(1, 6), (5, 6)]}
    for repeat in RETURNS:
        length = 4 * repeat
        windows[length] = [(repeat, 2 * repeat)]
        if repeat % 3 == 0:
            copies = 2 * repeat // 3
            assert Fraction(repeat, copies) == Fraction(3, 2)
            windows[length].extend([(copies, length), (5 * copies, length)])
    for length, expected in sorted(windows.items()):
        assert disk_branches(length) == sorted(expected)
        print('disk length', length, 'oriented (p,q):', sorted(expected))
    return windows


def add(*polynomials):
    return tuple(map(sum, zip_longest(*polynomials, fillvalue=0)))


def multiply(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for degree, value in enumerate(left):
        for offset, factor in enumerate(right):
            result[degree + offset] += value * factor
    return tuple(result)


def evaluate(polynomial, argument):
    return sum(value * argument**degree for degree, value in enumerate(polynomial))


def check_iterates():
    """Cayley-Hamilton, with polynomials in delta in ascending order."""
    determinants = [(0,), (0, 1)]
    for repeat in range(2, 37):
        determinants.append(add((0, 2), multiply((2, -1), determinants[-1]),
                                multiply((-1,), determinants[-2])))
        polynomial = determinants[repeat]
        assert polynomial[:2] == (0, repeat**2)
        tail = evaluate(tuple(map(abs, polynomial[2:])), SMALL) * SMALL
        assert tail < repeat**2
    assert determinants[2] == (0, 4, -1)
    assert determinants[6] == (0, 36, -105, 112, -54, 12, -1)
    print('iterate polynomials: same nonzero sign through 36 for 0 < |delta| <=', SMALL)
    return determinants


def compose(left, right):
    return tuple(tuple(sum(first * second for first, second in zip(row, column))
                       for column in zip(*right)) for row in left)


def determinant(matrix):
    return matrix[0][0] * matrix[1][1] - matrix[1][0] * matrix[0][1]


def check_path(links):
    """Compare successive Schur complements with the product of twist maps."""
    transfer = ((1, 0), (0, 1))
    for source, twist, target in links:
        assert twist > 0
        local = ((-source / twist, -1 / twist),
                 (twist - source * target / twist, -target / twist))
        assert determinant(local) == 1
        transfer = compose(local, transfer)
    head, cross, tail = links[0]
    pivots = []
    for source, twist, target in links[1:]:
        pivot = tail + source
        assert pivot < 0
        pivots.append(-pivot)
        head, cross, tail = (head - cross**2 / pivot, -cross * twist / pivot,
                             target - twist**2 / pivot)
    assert cross == prod(link[1] for link in links) / prod(pivots)
    delta = determinant(((1 - transfer[0][0], -transfer[0][1]),
                         (-transfer[1][0], 1 - transfer[1][1])))
    assert head + 2 * cross + tail == cross * delta
    phase = (4 * len(links) - len(links) - len(pivots)) % 8
    return delta, cross, phase


def check_hessians(windows, determinants):
    for length, branches in windows.items():
        phases = set()
        for winding, count in branches:
            twist = Fraction(length, 4 * count)
            delta, cross, phase = check_path([(-twist, twist, -twist)] * count)
            assert delta == 0 and cross == twist / count
            assert phase == (4 * count - (2 * count - 1)) % 8
            phases.add((count, phase))
            assert length == count * (2 if 2 * winding == count else 1)
        assert len(phases) == len({count for _, count in branches})
    for sign in (-1, 1):
        twist = Fraction(1, 2)
        curvatures = [1 - Fraction(sign * scale, 65536) for scale in (1, 3)]
        first, second = (twist - curvature for curvature in curvatures)
        links = [(first, twist, second), (second, twist, first)]
        primitive = 4 * (1 - prod(1 - 2 * curvature for curvature in curvatures))
        assert 0 < sign * primitive <= SMALL
        for repeat in RETURNS:
            delta, _, phase = check_path(links * repeat)
            assert delta == evaluate(determinants[repeat], primitive)
            assert delta * sign > 0
            assert check_path(links[::-1] * repeat)[0] == delta
            if sign == 1:
                assert (phase + sign) % 8 == (4 * repeat + 2) % 8
    print('Sample Schur pivots, phase counts, F" / S_uv and unequal-curvature returns: OK')


def check_weights():
    """Squared principal weights, including unequal endpoint normal components."""
    normals = [Fraction(1, 2) + Fraction(offset, 512) for offset in range(-3, 4)]
    distances = [Fraction(512 + offset, 512) for offset in range(6)]
    links = []
    amplitude = 1
    for source, target, distance in zip(normals, normals[1:], distances):
        links.append((source**2 / distance - source, source * target / distance,
                      target**2 / distance - target))
        amplitude *= source**2 / distance
    _, twist, _ = check_path(links)
    transverse = prod(link[1] for link in links) / twist
    assert amplitude * normals[-1]**2 / transverse == normals[0] * normals[-1] * twist
    support = (Fraction(7, 11), Fraction(13, 11))
    period = 2 * sum(support)
    for repeat in RETURNS:
        assert -2 * sum(support) == -Fraction(1, repeat) * (repeat * period)
    print('squared DtN weights and primitive-period factor: OK')


def check_auxiliary_identities():
    for growth, order in ((-1, 2), (0, 3)):
        decay = min(1, Fraction(1, 2) - growth)
        assert decay > Fraction(1, order)
    assert determinant(((1, 1), (1, -1))) == -2
    grid = (Fraction(3, 2), Fraction(5, 3), Fraction(7, 2))
    for sign in (-1, 1):
        for total, part in product(grid, repeat=2):
            numerator = part**2 * (4 * total**2 - sign) - total**2 * (4 * part**2 - sign)
            assert numerator == sign * (total - part) * (total + part)
        assert 4 - sign > 0
    print('Illustrative only: exponent inequalities, a 2x2 determinant and a polynomial on a rational grid: OK')


def cyclic(word):
    return min(word[offset:] + word[:offset] for offset in range(len(word)))


def check_trace_words(repeat):
    """Formal noncommuting words; the response uses powers of B, not T."""
    count = 2 * repeat
    derivatives = []
    response = defaultdict(int)
    for start in ('A', 'B'):
        derivative = defaultdict(int)
        vertices = (start, 'B' if start == 'A' else 'A') * repeat + (start,)
        word = tuple(letter for target, source in zip(vertices, vertices[1:])
                     for letter in ('E+' + target, 'invE-' + source))
        for position in range(count):
            for side, direction in (('+', 1), ('-', -1)):
                site = position if direction == 1 else position + 1
                cap = vertices[site]
                for coefficient, insertion in ((Fraction(1, 2), ()), (1, ('tangent' + cap,)),
                                               (1, ('h' + cap, 'Q' + side + cap))):
                    offset = 2 * site
                    key = cyclic(word[:offset] + insertion + word[offset:])
                    derivative[key] += (-1)**count * direction * coefficient
        response[cyclic(('h' + start, 'Q-' + start) + word)] += (-1)**count
        response[cyclic(('h' + start, 'Q+' + start) + word)] += (-1)**(count - 1)
        derivatives.append({key: value for key, value in derivative.items() if value})
    assert len(derivatives[0]) == 4
    assert derivatives[0] == derivatives[1] == {key: -repeat * value for key, value in response.items()}
    forward = ('S1-', 'F', 'invS2+', 'S2-', 'F', 'invS1+')
    conjugate = {'F': 'invF', 'S1-': 'S1+', 'invS2+': 'invS2-',
                 'S2-': 'S2+', 'invS1+': 'invS1-'}
    backward = ('invF', 'invS2-', 'S2+', 'invF', 'invS1-', 'S1+')
    assert cyclic(tuple(conjugate[letter] for letter in forward) * repeat) == cyclic(backward * repeat)


def check_profiles():
    powers = [(1, 0)]
    for _ in range(6):
        real, linear = powers[-1]
        powers.append((-linear, real + linear))
    assert powers.pop() == (1, 0)
    for mode in range(-10, 11):
        diameter = 1 + (-1)**abs(mode)
        terms = [powers[mode * index % 6] for index in range(6)]
        hexagon = tuple(map(sum, zip(*terms)))
        assert hexagon == (6 if mode % 6 == 0 else 0, 0)
        assert hexagon == tuple(diameter * sum(column) for column in zip(*terms[:3]))
    sine, cosine, denominator = (0, 2), (1, 0, -1), (1, 0, 1)
    jacobian = add(multiply(multiply((-4,), sine), multiply((-8,), sine)),
                   multiply(multiply((-4,), cosine), multiply((-8,), cosine)))
    assert jacobian == multiply((32,), multiply(denominator, denominator))
    order_bound = 201 + 2 * sum(range(19)) + 19 + 20
    assert order_bound == 582 and 2 * 293 - 4 <= order_bound < 2 * 294 - 4
    assert 2 * 460 - 4 == 916
    print('Profile filters, determinant 32 in cosine/sine coordinates (a2,b2), conditional alignment thresholds: OK')


def check_pencil_distinction():
    """A quadratic pencil with unit derivative, NOT an isospectral-domain example."""
    parameter = Fraction(1, 100)
    scale = 1 + parameter**2
    upper = 2 * parameter * (1 + parameter) / scale
    lower = -2 * parameter * (1 - parameter) / scale
    entry = 2 * parameter * (1 - parameter**2) / scale**2
    assert upper - upper**2 / 2 == entry
    assert lower - lower**2 / 2 == -entry
    assert (upper - lower) / 2 - entry == 4 * parameter**3 / scale**2 > 0
    print('toy pencil: half-gap', (upper - lower) / 2, '!= fixed-root entry', entry)


def heat_identities():
    """Values are scaled by sqrt(pi); half-integral beta values by 1/pi."""
    beta = Fraction(1, 8)
    for degree in range(2, LIMIT + 3):
        half_gamma = Fraction(factorial(2 * degree - 2), 4 ** (degree - 1) * factorial(degree - 1))
        assert beta == half_gamma ** 2 / factorial(2 * degree - 2)
        coefficient = (-1) ** degree * beta / (16 * factorial(degree))
        if degree in (2, 3):
            assert coefficient == {2: Fraction(1, 256), 3: -Fraction(1, 4096)}[degree]
        assert coefficient and Fraction(factorial(2 * degree), factorial(degree)) == (
            2 ** degree * prod(range(1, 2 * degree, 2)))
        beta *= Fraction(2 * degree - 1, 8 * degree)
    for frequency in range(2, 11):
        for degree in range(4):
            value = frequency ** (2 * degree) - int(degree == 0) - frequency ** 2 * int(degree > 0)
            assert (value == 0) == (degree < 2)
    assert rank_mod([[mode ** (2 * degree) - 1 for degree in range(1, 10)]
                     for mode in range(2, 11)]) == 9
    print('Gaussian moments, beta/heat coefficients, disk Hessian interpolation: OK')


def low_identities():
    for angular in range(1, 5):
        nodes, inside, outside = samples(angular, 14, 11 - 2 * angular)
        columns = [nodes ** 0, *inside[3:], *outside[2:]]
        assert rank_mod(zip(*columns)) == len(columns) == (9, 7, 6, 5)[angular - 1]
    for gap in range(12, 20, 2):
        assert doublet_case(gap)[2] == 3
    triples = ((4, 6, 2), (6, 8, 2), (3, 5, 2), (5, 7, 2))
    for signs in product((-1, 1), repeat=7):
        compatible = all(len({signs[mode - 2] for mode in triple}) == 1 for triple in triples)
        assert compatible == (len(set(signs)) == 1)
    phases = np.eye(11, dtype=np.int64)
    beta = {mode: phases[2] + phases[mode] - phases[mode + 2] for mode in range(2, 9)}
    for mode in range(2, 7):
        assert np.array_equal(phases[4] + phases[mode] - phases[mode + 4],
                              beta[mode] + beta[mode + 2] - beta[2])
    assert np.array_equal(phases[3] - phases[5] - phases[6] + phases[8], beta[3] - beta[6])
    assert rank_mod([vector[2:] for vector in [*beta.values(), 2 * phases[3] - phases[6], phases[2]]]) == 9
    plus, minus = split_profile(1), split_profile(-1)
    assert (plus[2] * plus[9] * minus[4] * minus[7] - minus[2] * minus[9] * plus[4] * plus[7]) % PRIME
    print('Rank certificates: low channels 9,7,6,5; gaps 12,14,16,18 all rank 3. Phase and sign checks: OK')


def check_selection():
    for length in range(2, LIMIT + 2):
        for deficit in range(0, 10, 2):
            gap = 10 * length - deficit
            assert gap > 10 * (length - 1) and 10 - deficit >= 2
            for consumed in range(1, length):
                assert 0 < 10 * consumed - deficit <= 10 * consumed < gap
        assert (length - 1) // 2 < length - 1 and (length + 1) // 2 < length
    for block in range(2, LIMIT + 1):
        top = 10 * block
        def slots(gap, removed):
            return {(source, gap - source) for source in range(-10, 11) if abs(source) >= 2
                    and 2 <= gap - source <= top and gap - source not in removed
                    and ((gap - source) % 2 or (gap - source) % 10 == 0 or gap - source <= 10)}
        removed = set()
        for tail in (8, 6, 4, 2):
            expected = {(9, top + tail - 9)}
            if tail == 8:
                expected.add((8, top))
            assert slots(top + tail, removed) == expected
            removed.update(index for source, index in expected)
        if block >= 3:
            assert slots(top - 2, removed) == {(7, top - 9), (8, top - 10), (9, top - 11)}
    print('Minimal degree selection, infinity degrees and high-block masks: OK')


def check_quadratic():
    """Compare the projected matrix equation and Schur form as polynomials."""
    for angular in range(1, 5 * LIMIT + 5):
        for row, column in ((angular, -angular), (-angular, angular)):
            polynomial = defaultdict(int)
            support = set(range(-10, 11))
            for step in support | {row - column - mode for mode in support}:
                other = row - column - step
                pair = tuple(sorted((step, other)))
                intermediate = column + step
                polynomial['unit', pair] -= 1
                if abs(intermediate) == angular:
                    polynomial['unit', pair] += -2 + 2 - 1
                    polynomial['frame', step == 0, pair] -= 2
                    polynomial['frame', other == 0, pair] += 2
                else:
                    polynomial['rho', abs(intermediate), pair] -= 2
                    polynomial['unit', pair] += 1
                    polynomial['rho', abs(row - other), pair] += 2
            polynomial['unit', tuple(sorted((0, row - column)))] += 4
            assert not any(polynomial.values())
        if angular > 10:
            continue
        for node in (11, 17, 113):
            for side in (-1, 1):
                depth = angular if side < 0 else 10
                computed = ratios(angular, node, depth, side > 0)
                if computed is None:
                    continue
                previous, current = 0, 1
                for distance in range(1, depth + 1):
                    mode = angular + side * distance
                    following = (2 * mode * current - node * previous) % PRIME
                    assert (current * computed[distance] - side * (mode * current - following)) % PRIME == 0
                    previous, current = current, following
    print('Quadratic matrix-pencil, frame, mean and internal/external ratios: OK')


def bessel_polynomials():
    """Falling factorials in the Euler operator, with and without the r^2 shift."""
    falling = [(1,)]
    shifted = (1,)
    for order in range(LIMIT + 2):
        falling.append(multiply(falling[-1], (-order, 1)))
    for order in range(LIMIT):
        original = falling[order]
        identity = add(falling[order + 2], multiply((2 * order + 1,), falling[order + 1]),
                       multiply((order ** 2,), original))
        assert identity == multiply((0, 0, 1), original)
        expected = original
        if order:
            expected = add(expected, multiply((2 * order,), falling[order - 1]))
        if order >= 2:
            expected = add(expected, multiply((order * (order - 1),), falling[order - 2]))
        assert shifted == expected
        shifted = multiply(shifted, (2 - order, 1))
    print('Two Euler polynomial identities for all Bessel derivative orders through 461: OK')


def continuant_ratio(angular, mode, node):
    """Unnormalized Bessel ladder, independent of the continued-fraction table."""
    direction = 1 if mode > angular else -1
    previous, current = 0, 1
    for index in range(angular + direction, mode, direction):
        previous, current = current, (2 * index * current - node * previous) % PRIME
    return direction * (node * previous * pow(current, -1, PRIME) - mode) % PRIME


def check_scalar_roots():
    """Independently move the even and odd scalar roots of reflection-symmetric test shapes."""
    for angular in range(1, 11):
        gap = 2 * angular
        nodes, inside, outside = samples(angular, 3, 20)
        for sample, node in enumerate(map(int, nodes)):
            shape = defaultdict(int, {mode: (abs(mode) + 3) ** (sample + 2) for mode in range(-20, 21)})

            def displacement(parity):
                first = -shape[0] - parity * shape[gap]
                trace = {angular: 1, -angular: parity}
                shifted = shape.copy()
                shifted[0] += first
                forcing = {mode: sum(weight * shifted[mode - source] for source, weight in trace.items())
                           for mode in range(-20 - angular, 21 + angular)}
                assert forcing[angular] == forcing[-angular] == 0
                residual = -first ** 2
                for mode, value in forcing.items():
                    if value:
                        slope = continuant_ratio(angular, abs(mode), node)
                        residual -= (INVERSE[2] + slope) * shifted[angular - mode] * value
                return -residual % PRIME

            predicted = -2 * shape[0] * shape[gap]
            for step in range(gap - 20, 21):
                if step not in (0, gap):
                    distance = abs(angular - step) - angular
                    slope = (outside if distance > 0 else inside)[abs(distance), sample]
                    predicted -= (INVERSE[2] + int(slope)) * shape[step] * shape[gap - step]
            assert (2 * predicted + displacement(1) - displacement(-1)) % PRIME == 0
    print('Independent scalar second derivatives of moving frequency roots: OK')


def path_check(gap):
    """Check via derivatives in log radius and ordered compositions."""
    leading, _, nodes = minimal(gap, 2)
    angular = gap // 2
    length = (gap + 9) // 10
    for sample, node in enumerate(map(int, nodes)):
        @lru_cache(None)
        def column(shift, order):
            mode = abs(angular - shift)
            euler = [1, continuant_ratio(angular, mode, node)] if shift else [0, 1]
            for degree in range(order - 1):
                value = sum(comb(degree, index) * 2 ** (degree - index) * euler[index]
                            for index in range(degree + 1))
                euler.append(mode ** 2 * euler[degree] - node * value)
            for factor in range(order):
                euler = [upper - factor * lower for lower, upper in zip(euler, euler[1:])]
            return euler[0] * INVERSE[factorial(order)] % PRIME
        for channel, sign in enumerate((1, -1)):
            profile = split_profile(sign)
            def visit(shift, left):
                if not left:
                    return int(shift == gap)
                value = 0
                for size in range(1, left + 1):
                    for steps in product(range(2, 11), repeat=size):
                        destination = shift + sum(steps)
                        if gap - destination > 10 * (left - size):
                            continue
                        if gap - destination < 2 * (left - size):
                            continue
                        value -= (column(shift, size) * prod(profile[step] for step in steps)
                                  * visit(destination, left - size))
                return value % PRIME
            assert -visit(0, length) % PRIME == leading[channel, sample]


def cubic_equation():
    """Cramer's rule on homogeneous cubics, degree <=54 after clearing denominators."""
    signs = {perm: (-1) ** sum(perm[left] > perm[right] for left in range(4)
                              for right in range(left + 1, 4))
             for perm in permutations(range(4))}
    def det4(columns):
        return sum(sign * prod(columns[col][row] for col, row in enumerate(perm))
                   for perm, sign in signs.items())
    for parameter in range(2, 57):
        denominator = 1 + parameter ** 2
        cosine, sine = parameter ** 2 - 1, 2 * parameter
        assert cosine ** 2 + sine ** 2 == denominator ** 2
        double_cos, double_sin = cosine ** 2 - sine ** 2, 2 * cosine * sine
        columns = []
        for power in range(4):
            column = multiply(
                tuple(comb(3 - power, index) * double_cos ** (3 - power - index) * (-double_sin) ** index
                      for index in range(4 - power)),
                tuple(comb(power, index) * double_sin ** (power - index) * double_cos ** index
                      for index in range(power + 1)))
            columns.append([value - int(index == power) * denominator ** 6
                            for index, value in enumerate(column)])
        base = det4(columns)
        assert base
        for own, other in ((1, 0), (0, 1)):
            forcing = [2 * (own * int(index == 0) * denominator ** 6 + other * denominator ** 3
                            * comb(3, index) * cosine ** (3 - index) * (-sine) ** index)
                       for index in range(4)]
            cubic = det4(columns[:3] + [forcing])
            expected = 2 * cosine ** 3 * own + (3 * cosine ** 2 - denominator ** 2) * denominator * other
            assert cubic * sine * (4 * cosine ** 2 - denominator ** 2) == base * expected


def oscillator_identities():
    """Clear cubic denominators in the cosine variable before interpolation."""
    cubic_equation()
    for cosine in range(-4, 5):
        third = 4 * cosine ** 3 - 3 * cosine
        factor = 4 * cosine ** 2 - 1
        for own, other in ((1, 0), (0, 1)):
            numerator = 2 * cosine ** 3 * own + (3 * cosine ** 2 - 1) * other
            assert 3 * factor * (cosine * own + other) - (third * own + other) == 4 * numerator
        for sign in (-1, 1):
            assert 2 * cosine ** 3 + sign * (3 * cosine ** 2 - 1) == (cosine + sign) ** 2 * (2 * cosine - sign)
    assert 2 * Fraction(1, 2) ** 3 == Fraction(1, 4)
    for degree in range(2, 23):
        for steps in range(4):
            if degree >= 3 * steps:
                assert prod(comb(degree - 3 * index, 3) * 6 for index in range(steps)) == (
                    factorial(degree) // factorial(degree - 3 * steps))
    for extra in range(4):
        assert {extra - 4 * index for index in range(extra + 1)} == set(range(-3 * extra, extra + 1, 4))
    assert all(order + 2 < 3 * order for order in range(2, 21))
    assert 5 + (3 * 20 + 2) // 2 == 36
    assert 2 * sum(range(19)) + 19 + 20 == 381
    dimensions = [len(range(degree + 1, -1, -2)) for degree in range(11)]
    assert sum(dimensions) == 41 and max(dimensions) == 6
    def moment(level, degree):
        return sum(Fraction(comb(level, split) * factorial(2 * degree),
                            factorial(split) * 2 ** split * 4 ** (degree - split) * factorial(degree - split))
                   for split in range(min(level, degree) + 1))
    for level in range(6):
        state = {level: Fraction(1)}
        for degree in range(23):
            assert state.get(level, 0) == (0 if degree % 2 else moment(level, degree // 2))
            updated = defaultdict(Fraction)
            for index, coefficient in state.items():
                updated[index + 1] += coefficient
                if index:
                    updated[index - 1] += coefficient * Fraction(index, 2)
            state = updated
    for degree in range(11):
        rows = [[moment(level, order) for order in range(degree + 1, -1, -2)] for level in range(6)]
        assert rank_mod([[value.numerator * pow(value.denominator, -1, PRIME) for value in row]
                         for row in rows]) == dimensions[degree]
    for degree in range(12):
        for power in range(degree + 2):
            numerator = sum((-1) ** split * comb(degree + 1, split) * moment(power - split, degree)
                            for split in range(power + 1))
            assert numerator == Fraction(prod(range(1, 2 * degree, 2)) * comb(degree, power), 2 ** degree)
    for left, right in product(RETURNS, repeat=2):
        assert left + right <= 36 and abs(left - right) <= 36
    for first, second in product(range(5), repeat=2):
        assert determinant(((first, second), (first ** 3, second ** 3))) == (
            first * second * (second ** 2 - first ** 2))
        assert determinant(((1, 1), (first ** 2, second ** 2))) == second ** 2 - first ** 2
    print('Cubic normalizer, contractions, oscillator moments, dimensions and bandwidth: OK')


def check_algebra():
    check_hessians(check_windows(), check_iterates())
    check_weights()
    check_auxiliary_identities()
    for repeat in RETURNS:
        check_trace_words(repeat)
    check_profiles()
    check_pencil_distinction()
    oscillator_identities()
    assert all(all(prime % factor for factor in range(2, isqrt(prime) + 1)) for prime in (257, PRIME))
    assert (IMAG ** 2 + 1) % PRIME == 0 and (16 ** 2 + 1) % 257 == 0
    heat_identities()
    low_identities()
    check_selection()
    check_quadratic()
    check_scalar_roots()
    bessel_polynomials()
    for gap in range(12, 41, 2):
        path_check(gap)
    print('Independent grouped Bessel paths and Euler derivatives through gap 40: OK')


def lagrange_cap(sign):
    """Second construction of the axial jet at zeta = 3/4 by Lagrange inversion."""
    cosine = (0, 0, 61 * INVERSE[12], 29 * INVERSE[2], -133 * INVERSE[12],
              -35 * INVERSE[2], 3, -2, 7, 5, -4)
    sine = (0, 0, -20, -109 * INVERSE[3], 1, 3, 2, 7, -2, 5, 4)
    orders = range(23)
    shape = [sum(sign ** mode * (sine if degree % 2 else cosine)[mode] * mode ** degree
                 for mode in range(2, 11)) * (-1) ** (degree // 2) % PRIME for degree in orders]
    assert shape[:3] == [0, 0, 1] and shape[3] == (-8752 if sign == 1 else 2128) % PRIME
    terms = np.array([(-1) ** (degree // 2) * pow(factorial(degree), -1, PRIME) % PRIME
                      for degree in orders], dtype=np.int64)
    radius = np.zeros_like(terms)
    for degree in orders:
        radius[degree] = shape[degree] * 9 * INVERSE[25] * pow(factorial(degree), -1, PRIME) % PRIME
    radius[0] += 1
    transverse = sign * np.convolve(radius, terms * (np.arange(23) % 2))[1:23] % PRIME
    derivative = -np.arange(1, 23) * np.convolve(radius, terms * (1 - np.arange(23) % 2))[1:23] % PRIME
    inverse = np.zeros(22, dtype=np.int64)
    inverse[0] = sign
    for degree in range(1, 22):
        inverse[degree] = -sign * (inverse[:degree] @ transverse[degree:0:-1]) % PRIME
    jets = [0]
    for degree in range(1, 23):
        derivative = np.convolve(derivative, inverse)[:22] % PRIME
        jets.append(int(derivative[degree - 1]) * INVERSE[degree] % PRIME)
    return jets


def check_moving_derivatives(reference):
    """Dense forward differentials of the lifted product in moving gauges; right recursion only."""
    size, levels, lanes, order = 38, 6, 41, 20
    zeta = 3 * INVERSE[4] % PRIME
    identity = np.eye(size, dtype=np.int64)

    def constant(value):
        result = np.zeros((lanes, 1, 1), dtype=np.int64)
        result[0] = value % PRIME
        return result

    def times(left, right):
        result = left * right[0]
        result[1:] += left[0] * right[1:]
        return result % PRIME

    def dot(left, right):
        result = left @ right[0]
        result[1:] += left[0] @ right[1:]
        return result % PRIME

    def reciprocal(value):
        base = np.array(INVERSE, dtype=np.int64)[value[0] % PRIME]
        result = -value * (base ** 2 % PRIME)
        result[0] = base
        return result % PRIME

    def root(value, base):
        assert (base * base - value[0, 0, 0]) % PRIME == 0
        result = value * INVERSE[2 * base % PRIME] % PRIME
        result[0] = base
        return result

    def convolution(left, right, degree, start=0):
        return sum(dot(left[index], right[degree - index]) for index in range(start, degree + 1)) % PRIME

    jets = [[constant(term) for term in lagrange_cap(sign)] for sign in (1, -1)]
    for lane, (cap, degree) in enumerate([(0, index) for index in range(2, 23)] +
                                         [(1, index) for index in range(2, 21)], 1):
        jets[cap][degree][lane] = pow(zeta, 4 - degree, PRIME)
    one = constant(1)
    parameters = [one - 4 * cap[2] for cap in jets]
    cosine = root(times(*parameters), -7 * INVERSE[25] % PRIME)
    sine = root(one - times(cosine, cosine), 24 * INVERSE[25] % PRIME)
    rotation = (cosine + IMAG * sine) % PRIME
    powers = [one]
    for index in range(1, size):
        powers.append(times(powers[-1], rotation))
    diagonal = np.concatenate(powers, axis=1)
    raising = np.eye(size, k=-1, dtype=np.int64)
    lowering = raising.T * np.arange(size) * INVERSE[2] % PRIME
    unit = one * identity
    zero = np.zeros_like(unit)

    def flight(cap, parameter):
        scale = root(2 * zeta * times(cosine, reciprocal(times(parameter, sine))) % PRIME,
                     5 * INVERSE[4] % PRIME)
        position = scale * (raising + lowering) % PRIME
        momentum = reciprocal(scale) * (IMAG * zeta * (raising - lowering) % PRIME) % PRIME
        height = []
        power = position
        for degree in range(order + 1):
            power = dot(power, position)
            height.append(times(power, cap[degree + 2]) * pow(zeta, degree, PRIME) % PRIME)
        beta = [zero] + [term * INVERSE[zeta] % PRIME for term in height[1:]]

        def restriction(sign):
            shifted = (momentum - 2 * sign * times(cap[2], position)) % PRIME
            square = dot(shifted, shifted)
            wave = [zero for index in range(order + 3)]
            wave[2] = -square * zeta * INVERSE[2] % PRIME
            for degree in range(4, order + 3, 2):
                wave[degree] = (-zeta * convolution(wave, wave, degree) % PRIME) * INVERSE[2] % PRIME
            series = [unit]
            height_series = [height[0]]
            euler_height = [zero]
            for degree in range(1, order + 1):
                total = sum(index * dot(beta[index], series[degree - index]) for index in range(1, degree + 1))
                for index in range(2, degree + 1, 2):
                    origin = degree - index
                    total += dot(euler_height[origin] + index * height_series[origin], wave[index])
                series.append((total % PRIME) * (IMAG * sign * INVERSE[degree] % PRIME) % PRIME)
                if degree <= order - 2:
                    parts = [dot(height[index], series[degree - index]) for index in range(degree + 1)]
                    height_series.append(sum(parts) % PRIME)
                    euler_height.append(sum(index * part for index, part in enumerate(parts)) % PRIME)
            return series, wave

        incoming, _ = restriction(1)
        outgoing, wave = restriction(-1)
        reflected = [unit]
        free = [unit]
        for degree in range(1, order + 1):
            reflected.append((incoming[degree] - convolution(outgoing, reflected, degree, 1)) % PRIME)
            total = sum(index * dot(wave[index + 2], free[degree - index])
                        for index in range(2, degree + 1, 2))
            factor = -2 * IMAG * pow(zeta, -2, PRIME) * INVERSE[degree] % PRIME
            free.append((total % PRIME) * factor % PRIME if degree % 2 == 0 else zero)
        return [times(diagonal, convolution(free, reflected, degree)) for degree in range(order + 1)]

    first, second = [flight(cap, parameter) for cap, parameter in zip(jets, parameters)]
    lifted = [times(rotation, convolution(second, first, degree)) for degree in range(order + 1)]
    indices = np.arange(levels)
    spectrum = lifted[0].diagonal(axis1=1, axis2=2)
    assert len(set(spectrum[0])) == size
    gaps = reciprocal(spectrum[:, None, :levels] - spectrum[:, :, None])
    vectors = [unit[:, :, :levels]]
    values = [spectrum[:, None, :levels]]
    for degree in range(1, order + 1):
        residual = convolution(lifted, vectors, degree, 1)
        for index in range(1, degree):
            residual -= times(values[index], vectors[degree - index])
        values.append(residual[:, indices, indices][:, None, :] % PRIME)
        vectors.append(times(residual, gaps))
    logarithmic = []
    for degree in range(order + 1):
        term = values[degree][1:, 0].copy()
        for index in range(1, degree + 1):
            term -= values[index][0, 0] * logarithmic[degree - index]
        logarithmic.append(term % PRIME * reciprocal(values[0])[0, 0] % PRIME)
        if degree % 2:
            assert not logarithmic[-1].any()
    actual = np.concatenate(logarithmic[::2], axis=1).T * pow(IMAG * zeta, -1, PRIME) % PRIME
    assert actual.size == 2640
    np.testing.assert_array_equal(actual, reference)
    print('All 2640 axial derivatives agree with the moving-gauge calculation.', flush=True)


def check_moment_span(matrix, modulus):
    """Test the moment-space constraints on all 40 columns over the working ring."""
    def moment_value(level, degree):
        return sum(comb(level, split) * factorial(2 * degree) *
                   pow(factorial(split) * 2 ** split * 4 ** (degree - split) *
                       factorial(degree - split), -1, modulus)
                   for split in range(min(level, degree) + 1)) % modulus

    excess = 0
    for block in range(11):
        degrees = range(block + 1, -1, -2)
        system = [[moment_value(level, degree) for degree in degrees] + matrix[6 * block + level]
                  for level in range(6)]
        for column in range(len(degrees)):
            pivot = next(index for index in range(column, 6) if gcd(system[index][column], modulus) == 1)
            system[column], system[pivot] = system[pivot], system[column]
            inverse = pow(system[column][column], -1, modulus)
            for index in range(column + 1, 6):
                factor = inverse * system[index][column] % modulus
                system[index] = [(value - factor * entry) % modulus
                                 for value, entry in zip(system[index], system[column])]
        assert not any(any(row) for row in system[len(degrees):])
        excess += 6 - len(degrees)
    assert excess == 25


def diameter(mode):
    """Fixed-gauge Jacobian, with valuation and lift checks."""
    assert mode in ("caps", "axis", "bound")

    valuation_mode = mode == "bound"

    prime = 257 if valuation_mode else 65537
    precision = 202 if valuation_mode else 1

    modulus = prime ** (precision + 1) if valuation_mode else prime

    max_order = 20
    states = 37
    NC = 6

    def inv(argument):
        return pow(argument % modulus, -1, modulus)

    def frac(first, second):
        return (first * inv(second)) % modulus

    def root_lift(first, argument):

        assert (argument*argument - first) % prime == 0
        for iteration in range(12):
            argument = (argument + first * inv(argument)) * inv(2) % modulus
        assert (argument*argument-first) % modulus == 0
        return argument

    if valuation_mode:
        imaginary = root_lift(-1, 16)
    else:
        imaginary = 256

    assert (imaginary*imaginary + 1) % modulus == 0

    def conv(first, second, trunc=max_order):
        return [
            sum(first[split] * second[degree-split] for split in range(degree+1)) % modulus
            for degree in range(trunc+1)
        ]

    def spowers(first, trunc):
        accum = [[1] + [0]*max_order]
        for iteration in range(trunc):
            accum.append(conv(accum[-1], first))
        return accum

    def scalar_div(first, second):
        assert second[0] % modulus == 1
        cosine = [0]*(max_order+1)
        for degree in range(max_order+1):
            cosine[degree] = (
                first[degree] - sum(second[column]*cosine[degree-column] for column in range(1,degree+1))
            ) % modulus
        return cosine

    def zero():
        return [{} for iteration in range(states)]

    def diag(values):
        return [
            {degree: value % modulus} if value % modulus else {}
            for degree, value in enumerate(values)
        ]

    ID = diag([1]*states)

    def ax(matrix_a, factor, source):

        factor %= modulus
        if not factor:
            return
        for index, row in enumerate(source):
            if not row:
                continue
            entries = matrix_a[index]
            for column, value in row.items():
                item = (entries.get(column,0) + factor*value) % modulus
                if item:
                    entries[column] = item
                elif column in entries:
                    del entries[column]

    def scale(matrix_a, factor):
        output = zero()
        ax(output, factor, matrix_a)
        return output

    def lin(first, matrix_a, second, matrix_b):
        output = zero()
        ax(output, first, matrix_a)
        ax(output, second, matrix_b)
        return output

    def mm(matrix_a, matrix_b):
        result = zero()
        for index, ar in enumerate(matrix_a):
            tmp = {}
            for degree, value in ar.items():
                for column, item in matrix_b[degree].items():
                    tmp[column] = tmp.get(column,0) + value*item
            result[index] = {
                column: value % modulus
                for column, value in tmp.items()
                if value % modulus
            }
        return result

    def trans(matrix_a):
        subtotal = zero()
        for index, row in enumerate(matrix_a):
            for column, value in row.items():
                subtotal[column][index] = value
        return subtotal

    def mpowers(matrix_a, trunc):
        out = [ID]
        for iteration in range(trunc):
            out.append(mm(out[-1], matrix_a))
        return out

    def zseries():
        return [zero() for iteration in range(max_order+1)]

    def prod(matrix_a, matrix_b):
        result = zseries()
        for accum in range(max_order+1):
            for offset in range(max_order+1-accum):
                ax(result[accum+offset], 1, mm(matrix_a[accum], matrix_b[offset]))
        return result

    def plus(matrix_a, matrix_b):
        result = zseries()
        for degree in range(max_order+1):
            ax(result[degree], 1, matrix_a[degree])
            ax(result[degree], 1, matrix_b[degree])
        return result

    def solve_left(matrix_a, result):

        assert matrix_a[0] == ID
        matrix_b = zseries()
        for degree in range(max_order+1):
            ax(matrix_b[degree], 1, result[degree])
            for column in range(1,degree+1):
                ax(matrix_b[degree], -1, mm(matrix_a[column], matrix_b[degree-column]))
        return matrix_b

    def exp_comm(matrix_a):

        assert matrix_a[0] == zero()
        result = zseries()
        result[0] = ID
        for degree in range(1,max_order+1):
            output = zero()
            for column in range(1,degree+1):
                ax(output, column, mm(matrix_a[column], result[degree-column]))
            result[degree] = scale(output, inv(degree))
        return result

    position = zero()
    P0 = zero()

    for branch in range(states):
        if branch+1 < states:
            position[branch+1][branch] = 1
            P0[branch+1][branch] = imaginary
        if branch > 0:
            position[branch-1][branch] = frac(branch,2)
            P0[branch-1][branch] = -imaginary*frac(branch,2) % modulus

    def profile_coefficients():

        cosine_terms = [0]*11
        sine_terms = [0]*11

        cosine_terms[6], cosine_terms[7], cosine_terms[8], cosine_terms[9], cosine_terms[10] = 3,-2,7,5,-4

        sine_terms[4], sine_terms[5], sine_terms[6], sine_terms[7] = 1,3,2,7
        sine_terms[8], sine_terms[9], sine_terms[10] = -2,5,4

        subtotal = sum(cosine_terms[column] for column in (6,8,10))
        weighted_sum = sum(column*column*cosine_terms[column] for column in (6,8,10))

        cosine_terms[4] = frac(-1-weighted_sum+4*subtotal, 12)
        cosine_terms[2] = (-subtotal-cosine_terms[4]) % modulus

        subtotal = sum(cosine_terms[column] for column in (7,9))
        weighted_sum = sum(column*column*cosine_terms[column] for column in (7,9))

        cosine_terms[5] = frac(-weighted_sum+9*subtotal,16)
        cosine_terms[3] = (-subtotal-cosine_terms[5]) % modulus

        sine_terms[2] = frac(
            -sum(column*sine_terms[column] for column in (4,6,8,10)), 2
        )
        sine_terms[3] = frac(
            -sum(column*sine_terms[column] for column in (5,7,9)), 3
        )

        return (
            [value % modulus for value in cosine_terms],
            [value % modulus for value in sine_terms]
        )

    def axial_cap(sign, epsilon):
        trunc = 22
        first, second = profile_coefficients()

        cf = [inv(factorial(column)) for column in range(trunc+1)]

        def coscoef(column, degree):
            if degree % 2:
                return 0
            return (
                (-1)**(degree//2) * pow(column,degree,modulus) * cf[degree]
            ) % modulus

        def sincoef(column, degree):
            if not (degree % 2):
                return 0
            return (
                (-1)**((degree-1)//2) * pow(column,degree,modulus) * cf[degree]
            ) % modulus

        profile = []
        for degree in range(trunc+1):
            profile.append(sum(
                sign**column *
                (first[column]*coscoef(column,degree) + second[column]*sincoef(column,degree))
                for column in range(2,11)
            ) % modulus)

        assert profile[0] == 0
        assert profile[1] == 0
        assert 2*profile[2] % modulus == 1

        accum = [epsilon*value % modulus for value in profile]
        accum[0] = (accum[0]+1) % modulus

        result = [coscoef(1,degree) for degree in range(trunc+1)]
        sine_series = [sincoef(1,degree) for degree in range(trunc+1)]

        argument = [sign*value % modulus for value in conv(accum,sine_series,trunc)]
        coefficient = [-value % modulus for value in conv(accum,result,trunc)]
        coefficient[0] = (coefficient[0]+1) % modulus

        xp = [[1]+[0]*trunc]
        for iteration in range(trunc):
            xp.append(conv(xp[-1],argument,trunc))

        caps = [0]*(trunc+1)

        for power_idx in range(2,trunc+1):
            rem = coefficient[power_idx] - sum(
                caps[column]*xp[column][power_idx] for column in range(2,power_idx)
            )
            caps[power_idx] = rem*inv(xp[power_idx][power_idx]) % modulus

        assert caps[2] == (1-epsilon)*inv(2) % modulus
        return caps

    if mode == "caps":
        zeta = 1
        length = frac(8,5)
        cosine = frac(-3,5)
        sine = frac(4,5)

        scales = [1,2]

        caps = [[0]*23 for iteration in range(2)]
        caps[0][2] = frac(11,16)
        caps[1][2] = frac(13,32)

        for power_idx in range(3,23):
            caps[0][power_idx] = frac(
                17*power_idx*power_idx+31*power_idx+19, 2*power_idx+1
            )
            caps[1][power_idx] = frac(
                11*power_idx**3+7*power_idx+23, 3*power_idx+2
            )

    else:
        zeta = prime if valuation_mode else frac(3,4)

        w0 = inv(1+zeta*zeta)
        epsilon = zeta*zeta*w0 % modulus

        length = 2
        cosine = (zeta*zeta-1)*w0 % modulus
        sine = 2*zeta*w0 % modulus

        if valuation_mode:
            ds = root_lift(1+zeta*zeta,1)
        else:
            ds = frac(5,4)

        scales = [ds,ds]
        caps = [axial_cap(1,epsilon),axial_cap(-1,epsilon)]

    assert (cosine*cosine+sine*sine-1) % modulus == 0
    for cap in (0,1):
        assert ((1-2*length*caps[cap][2])*scales[cap]-cosine*scales[1-cap]) % modulus == 0
    assert (scales[0]*scales[1]*sine-zeta*length) % modulus == 0
    if not valuation_mode:
        cubic = [scales[cap]**3*caps[cap][3] % modulus for cap in (0,1)]
        constants = [(2*cosine**3*cubic[cap]+(3*cosine*cosine-1)*cubic[1-cap]) % modulus for cap in (0,1)]
        assert sine*(4*cosine*cosine-1)*constants[0]*constants[1]*(constants[0]**2-constants[1]**2) % modulus

    rho = (cosine+imaginary*sine) % modulus
    ROT = diag([pow(rho,branch,modulus) for branch in range(states)])

    if not valuation_mode:
        assert len({
            pow(rho,2*branch,modulus) for branch in range(states)
        }) == states

    nu = [0]*(max_order//2+2)
    nu[1] = inv(2)

    for column in range(2,len(nu)):
        nu[column] = nu[column-1]*(2*column-3)*inv(2*column) % modulus

    ifac = [inv(factorial(degree)) for degree in range(max_order+1)]

    def cap_operators(caps, dilation):
        second = caps[2]

        scaled_position = scale(position,dilation)
        XP = mpowers(scaled_position,3*max_order+2)

        VP = {}

        for sig in (-1,1):
            momentum = lin(
                zeta*inv(dilation), P0,
                -2*sig*second, scaled_position
            )
            VP[sig] = mpowers(momentum,max_order+2)

        height = [
            pow(zeta,first,modulus)*caps[first+2] % modulus
            for first in range(max_order+1)
        ]

        beta = [0] + [
            pow(zeta,first-1,modulus)*caps[first+2] % modulus
            for first in range(1,max_order+1)
        ]

        rc = [0]*(max_order+1)

        for column in range(1,max_order//2+1):
            rc[2*column] = (
                -nu[column]*pow(zeta,2*column-1,modulus)
            ) % modulus

        GP = spowers(height,max_order//2)
        BP = spowers(beta,max_order)
        RP = spowers(rc,max_order//2)

        def make_E(sig):

            generator = [
                {second:zero() for second in range(0,first+1,2)}
                for first in range(max_order+1)
            ]

            for degree in range(max_order//2+1):
                for ell in range(max_order-2*degree+1):
                    bg = conv(GP[degree],BP[ell])

                    factor = (
                        pow(sig*imaginary,degree+ell,modulus)
                        * ifac[degree] * ifac[ell]
                    ) % modulus

                    for b0 in range(2*degree,max_order+1,2):
                        accum = RP[degree][b0]
                        if not accum:
                            continue

                        for a0 in range(ell,max_order-b0+1):
                            if not bg[a0]:
                                continue

                            xpower = a0+2*(degree+ell)

                            ax(
                                generator[a0+b0][b0],
                                factor*accum*bg[a0],
                                XP[xpower]
                            )

            restriction = zseries()

            for a0 in range(max_order+1):
                for b0,matrix_a in generator[a0].items():
                    ax(restriction[a0],1,mm(matrix_a,VP[sig][b0]))

            assert restriction[0] == ID
            return restriction

        Ep = make_E(1)
        Em = make_E(-1)

        phi = solve_left(Em,Ep)

        def make_q(sig):
            entries = zseries()
            entries[0] = ID
            for column in range(1,max_order//2+1):
                entries[2*column] = scale(
                    VP[sig][2*column],
                    -nu[column]*pow(zeta,2*column,modulus)
                )
            return entries

        qp = make_q(1)
        qm = make_q(-1)

        RHS = plus(
            prod(Ep,qp),
            prod(Em,prod(qm,phi))
        )

        matrix_a = zseries()

        for column in range(2,max_order//2+2):
            matrix_a[2*column-2] = scale(
                VP[-1][2*column],
                imaginary*length*nu[column]*pow(zeta,2*column-3,modulus)
            )

        free = exp_comm(matrix_a)
        flight = prod(free,phi)

        for a0 in range(max_order+1):
            flight[a0] = mm(ROT,flight[a0])

        return scaled_position, Ep, RHS, flight

    def mv(matrix_a,value):
        return [
            sum(argument*value[column] for column,argument in row.items()) % modulus
            for row in matrix_a
        ]

    def vecprod(matrix_a,value):
        out = []
        for degree in range(max_order+1):
            accum = [0]*states
            for first in range(degree+1):
                coefficient = mv(matrix_a[first],value[degree-first])
                for column in range(states):
                    accum[column] += coefficient[column]
            out.append([argument % modulus for argument in accum])
        return out

    def vecsolve(matrix_a,value):

        assert matrix_a[0] == ID
        out = []

        for degree in range(max_order+1):
            accum = value[degree][:]
            for first in range(1,degree+1):
                coefficient = mv(matrix_a[first],out[degree-first])
                for column in range(states):
                    accum[column] -= coefficient[column]
            out.append([argument % modulus for argument in accum])
        return out

    def eigvec(generator,branch):

        spectrum = [generator[0][index].get(index,0) for index in range(states)]

        gapinv = [
            inv(spectrum[branch]-spectrum[column]) if column != branch else 0
            for column in range(states)
        ]

        value = [[int(column == branch) for column in range(states)]]
        lam = [spectrum[branch]]

        for first in range(1,max_order+1):
            rhs = [0]*states

            for second in range(1,first+1):
                argument = mv(generator[second],value[first-second])
                for column in range(states):
                    rhs[column] += argument[column]

            for second in range(1,first):
                for column in range(states):
                    rhs[column] -= lam[second]*value[first-second][column]

            rhs = [argument % modulus for argument in rhs]
            lam.append(rhs[branch])

            value.append([
                rhs[column]*gapinv[column] % modulus if column != branch else 0
                for column in range(states)
            ])

        return value

    def pair(value,item):
        return [
            sum(
                value[first][column]*item[degree-first][column]
                for first in range(degree+1)
                for column in range(states)
            ) % modulus
            for degree in range(max_order+1)
        ]

    def regularize(return_op):
        generator = zseries()

        for first in range(max_order+1):
            matrix_a = zero()
            ax(matrix_a,1,return_op[first])

            if first == 0:
                ax(matrix_a,-1,ID)

            if valuation_mode:

                for row in matrix_a:
                    for argument in row.values():
                        assert argument % prime == 0

                generator[first] = [
                    {
                        column: argument//prime
                        for column,argument in row.items()
                        if argument//prime
                    }
                    for row in matrix_a
                ]
            else:
                generator[first] = scale(matrix_a,inv(zeta))

        spectrum = [generator[0][index].get(index,0) % prime for index in range(states)]
        assert len(set(spectrum)) == states

        return generator

    def jacobian():
        data = [
            cap_operators(caps[index],scales[index])
            for index in range(2)
        ]

        matrix_a = [[0]*40 for iteration in range(66)]

        for cap in range(2):
            scaled_position, Ep, RHS, flight = data[cap]
            Wother = data[1-cap][3]

            return_op = prod(Wother,flight)
            generator = regularize(return_op)

            HT = [trans(argument) for argument in generator]
            ET = [trans(argument) for argument in Ep]

            lastm = 22 if cap == 0 else 20
            offset = 0 if cap == 0 else 21

            for branch in range(NC):
                vr = eigvec(generator,branch)
                vl = eigvec(HT,branch)

                norm = pair(vl,vr)
                left = vecsolve(ET,vl)

                right = vecprod(RHS,vr)

                for power_idx in range(1,lastm+1):
                    right = [mv(scaled_position,value) for value in right]

                    if power_idx < 2:
                        continue

                    coeff = scalar_div(
                        pair(left,right),
                        norm
                    )

                    col = offset+power_idx-2

                    for first in range(0,max_order+1,2):
                        degree = first-(power_idx-2)
                        if degree >= 0:
                            matrix_a[6*(first//2)+branch][col] = coeff[degree]

        return matrix_a

    def valuation(argument):
        argument %= modulus

        if argument == 0:
            return precision

        value = 0

        while value < precision and argument % prime == 0:
            value += 1
            argument //= prime

        return value

    def minor_certificate(matrix_a):
        matrix_a = [row[:] for row in matrix_a]
        labels = list(range(len(matrix_a)))
        total = 0
        vals = []

        for column in range(40):
            degree = min(
                range(column,len(matrix_a)),
                key=lambda index: valuation(matrix_a[index][column])
            )

            value = valuation(matrix_a[degree][column])

            if value >= precision:
                return False,total,vals,labels[:column]

            matrix_a[column],matrix_a[degree] = matrix_a[degree],matrix_a[column]
            labels[column],labels[degree] = labels[degree],labels[column]

            power = prime**value
            unit = matrix_a[column][column]//power
            iu = inv(unit)

            for degree in range(column+1,len(matrix_a)):
                assert matrix_a[degree][column] % power == 0

                profile = (matrix_a[degree][column]//power)*iu % modulus

                if not profile:
                    continue

                for coordinate in range(column,40):
                    matrix_a[degree][coordinate] = (
                        matrix_a[degree][coordinate]-profile*matrix_a[column][coordinate]
                    ) % modulus

            vals.append(value)
            total += value

            if total >= precision:
                return False,total,vals,labels[:column+1]

        return True,total,vals,labels[:40]

    matrix = jacobian()
    assert len(matrix) == 66 and all(len(row) == 40 for row in matrix)
    assert all(matrix[branch][col] == (2*branch+1)*scales[cap]**2 % modulus for branch in range(6) for cap,col in enumerate((0,21)))
    check_moment_span(matrix, prime ** precision)
    ok, order, pivots, rows = minor_certificate(matrix)
    assert ok and tuple(rows) == MINOR_ROWS and order == (201 if valuation_mode else 0)
    residue = exact_det(matrix[index] for index in MINOR_ROWS) % (prime ** precision)
    if valuation_mode:
        assert rank_mod(matrix, 257) == 11
        assert residue == 236 * 257 ** 201
        omitted = sum(range(21)) + sum(range(19))
        assert omitted == 381 and order + omitted == 582 < 2 * LIMIT - 4
        print('bound: rank mod 257 = 11; determinant = 236 * 257^201 mod 257^202; valuation 201')
        print('Characteristic-zero rank 40; Taylor vanishing order <= 582')
    else:
        assert residue == {'caps': 35903, 'axis': 58960}[mode]
        label = 'caps (auxiliary unequal germs)' if mode == 'caps' else 'axis (radial jets)'
        print(label, 'rank 40, selected determinant mod 65537:', residue, flush=True)
        if mode == 'axis':
            check_moving_derivatives(matrix)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument('--limit', type=int, default=LIMIT, help='Last T1/T2 block (2 through 460).')
    parser.add_argument('--only', choices=('doublets', 'diameter', 'identities'),
                        help='Partial run. Gaps 12, 14, 16, 18 are in identities; doublets runs T1/T2.')
    options = parser.parse_args()
    if options.only in (None, 'identities'):
        check_algebra()
    if options.only in (None, 'doublets'):
        check_doublets(options.limit, options.jobs)
    if options.only in (None, 'diameter'):
        for geometry in ('caps', 'axis', 'bound'):
            diameter(geometry)
    if options.only is None and options.limit == LIMIT:
        print('Full finite verification passed. The analytic arguments are not machine-checked.')
