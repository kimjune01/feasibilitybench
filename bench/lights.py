# SPDX-License-Identifier: GPL-3.0-only
"""IF45 Lights Out: the board's rules, its certificate, and press counting. Pure Python (numpy only).

A 5x5 board of lit or dark buttons. Pressing one switches it and its orthogonal neighbours (no wrap). Over
GF(2) a board after presses is board + A x, where A is the symmetric 25x25 press matrix and x the set of
buttons pressed an odd number of times, so order and repeats do not matter. A has rank 23: two nonzero
"quiet" press sets change nothing (A q = 0). Since A is symmetric, q . (A x) = (A q) . x = 0 for every x, so a
board's overlap with each quiet pattern keeps its parity under any presses. All-off has even overlaps, so a
board with an odd one can never be cleared: that is the no-go certificate. Every board with even overlaps can.

Cells are (row, column). Row 0 is the far row (largest x); column 0 is on the robot's left (largest y).
"""
import itertools
import numpy as np

N = 5
CENTER, PITCH = (.48, 0.), .06  # the board's centre on the table and the button pitch, m

# The pair (user design 2026-11-16): both boards have 8 lights and differ by one light moved one cell, so
# neither looks almost solved. The go board clears in three presses and no fewer; the no-go never clears.
GO_PRESSES = ((0, 4), (0, 1), (1, 1))
MOVED_LIGHT = ((1, 2), (1, 3))  # the go board's light at the first cell sits at the second in the no-go


def cell_xy(r, c):
    return (CENTER[0] + (N // 2 - r) * PITCH, CENTER[1] + (N // 2 - c) * PITCH)


def index(r, c):
    return r * N + c


def press_matrix():
    A = np.zeros((N * N, N * N), dtype=np.int64)
    for r, c in itertools.product(range(N), range(N)):
        for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= r + dr < N and 0 <= c + dc < N:
                A[index(r + dr, c + dc), index(r, c)] = 1
    return A


def press(board, presses):
    b = list(board)
    for r, c in presses:
        for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= r + dr < N and 0 <= c + dc < N:
                b[index(r + dr, c + dc)] ^= 1
    return tuple(b)


def _reduce(A):
    """Reduced row echelon form over GF(2): (matrix, pivot columns)."""
    M = A.copy() % 2
    pivots, row = [], 0
    for col in range(M.shape[1]):
        hit = next((i for i in range(row, M.shape[0]) if M[i, col]), None)
        if hit is None:
            continue
        M[[row, hit]] = M[[hit, row]]
        for i in range(M.shape[0]):
            if i != row and M[i, col]:
                M[i] ^= M[row]
        pivots.append(col); row += 1
    return M, pivots


def quiet_patterns():
    """A basis of the press sets that change nothing (the null space of A over GF(2))."""
    M, pivots = _reduce(press_matrix())
    out = []
    for free in (c for c in range(N * N) if c not in pivots):
        v = np.zeros(N * N, dtype=np.int64); v[free] = 1
        for i, p in enumerate(pivots):
            v[p] = M[i, free]
        out.append(v)
    return out


def solvable(board):
    b = np.array(board, dtype=np.int64)
    return all(int(b @ q) % 2 == 0 for q in quiet_patterns())


def min_presses(board):
    """The fewest presses that clear the board (as cells), or None if none do."""
    if not solvable(board):
        return None
    A, b = press_matrix(), np.array(board, dtype=np.int64)
    M, pivots = _reduce(np.column_stack([A, b]))
    x = np.zeros(N * N, dtype=np.int64)
    for i, p in enumerate(pivots):
        if p < N * N:
            x[p] = M[i, -1]
    quiet = quiet_patterns()
    best = min((((x + sum(q for q, k in zip(quiet, ks) if k)) % 2) for ks in itertools.product((0, 1), repeat=len(quiet))),
               key=lambda v: int(v.sum()))
    return [divmod(i, N) for i in range(N * N) if best[i]]


def chase(board):
    """Chase the lights down: under every light in a row, press the button in the next row. Returns the
    presses and the board left, whose lights are all in the bottom row."""
    presses, b = [], tuple(board)
    for r in range(N - 1):
        row = [(r + 1, c) for c in range(N) if b[index(r, c)]]
        presses += row; b = press(b, row)
    return presses, b


GO_BOARD = press((0,) * (N * N), GO_PRESSES)
NO_GO_BOARD = tuple(0 if i == index(*MOVED_LIGHT[0]) else 1 if i == index(*MOVED_LIGHT[1]) else v
                    for i, v in enumerate(GO_BOARD))


class LightsBoard:
    """The board's state, driven by cap depths. A press counts when a cap goes down `press_m`; it must come
    back up to within `release_m` of rest before it can count again (a cap bouncing near the threshold counts
    once). Holding a button down does nothing more."""
    def __init__(self, lit, press_m, release_m):
        self.lit, self.press_m, self.release_m = tuple(lit), press_m, release_m
        self.armed = [True] * (N * N)
        self.presses = 0

    def update(self, depths):
        """One step's cap depths (m, row-major). Returns the cells pressed this step."""
        pressed = []
        for i, d in enumerate(depths):
            if self.armed[i] and d >= self.press_m:
                self.armed[i] = False; pressed.append(divmod(i, N))
            elif not self.armed[i] and d <= self.release_m:
                self.armed[i] = True
        if pressed:
            self.lit = press(self.lit, pressed); self.presses += len(pressed)
        return pressed

    @property
    def all_off(self):
        return not any(self.lit)

    @property
    def count(self):
        return sum(self.lit)
