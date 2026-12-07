"""Facelet permutations in URFDLB notation, with clockwise turns viewed face-on."""
from itertools import product
from operator import itemgetter

FACES = "URFDLB"
NORMALS = ((0, 1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (-1, 0, 0), (0, 0, -1))
RIGHT = ((1, 0, 0), (0, 0, -1), (1, 0, 0), (1, 0, 0), (0, 0, 1), (-1, 0, 0))
DOWN = ((0, 0, 1), (0, -1, 0), (0, -1, 0), (0, 0, -1), (0, -1, 0), (0, -1, 0))
SOLVED = bytes(i // 9 for i in range(54))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


FACELETS = [
    (tuple(n[i] + col*r[i] + row*d[i] for i in range(3)), n)
    for n, r, d in zip(NORMALS, RIGHT, DOWN)
    for row, col in product(range(-1, 2), repeat=2)
]
INDEX = {v: i for i, v in enumerate(FACELETS)}


def clockwise(v, axis):
    return tuple(dot(v, axis)*a - b for a, b in zip(axis, cross(axis, v)))


PERMS = {}
for face, axis in zip(FACES, NORMALS):
    quarter = list(range(54))
    for src, (pos, normal) in enumerate(FACELETS):
        if dot(pos, axis) == 1:
            quarter[INDEX[(clockwise(pos, axis), clockwise(normal, axis))]] = src
    perm = list(range(54))
    for suffix in ("", "2", "'"):
        perm = [perm[i] for i in quarter]
        PERMS[face + suffix] = tuple(perm)
GETTERS = {move: itemgetter(*p) for move, p in PERMS.items()}


def turn(state, move):
    return bytes(GETTERS[move](state))


def apply(moves, state=SOLVED):
    for move in moves:
        state = turn(state, move)
    return state


def inverse(move):
    return move if move.endswith("2") else move[0] if move.endswith("'") else move + "'"


# Each camera pose maps the projected top/front/right grids into canonical facelets.
VIEWS = {}
for up in NORMALS:
    for front in NORMALS:
        if dot(up, front):
            continue
        right = cross(up, front)

        def orient(v):
            return tuple(v[0]*right[i] + v[1]*up[i] + v[2]*front[i] for i in range(3))

        ids = [INDEX[(orient(pos), orient(n))] for start in (0, 18, 9)
               for pos, n in FACELETS[start:start + 9]]
        VIEWS[tuple(NORMALS.index(n) for n in (up, front, right))] = ids


def shortest_recovery(state, target, known_return, cancelled=lambda: False):
    """Exact HTM search. Meet a reverse BFS in an iterative-deepening forward search."""
    if state == target:
        return []
    # A one-turn error is by far the common case.
    for m in PERMS:
        if turn(state, m) == target:
            return [m]
    back = {target: ()}
    frontier = [target]
    for _ in range(min(3, len(known_return))):
        following = []
        for node in frontier:
            if cancelled():
                return None
            for m in PERMS:
                nxt = turn(node, m)
                if nxt not in back:
                    back[nxt] = (inverse(m),) + back[node]
                    following.append(nxt)
        if state in back:
            return list(back[state])
        frontier = following

    def search(node, depth, last):
        if cancelled():
            raise InterruptedError
        if node in back and len(back[node]) <= depth:
            return list(back[node])
        # Every node within three turns is in the reverse table.
        if depth <= 3 or sum(a != b for a, b in zip(node, target)) > 20*depth:
            return None
        for m in PERMS:
            if m[0] == last:
                continue
            suffix = search(turn(node, m), depth - 1, m[0])
            if suffix is not None:
                return [m] + suffix
        return None

    try:
        for length in range(4, len(known_return)):
            path = search(state, length, "")
            if path is not None:
                return path
    except InterruptedError:
        return None
    return list(known_return)
