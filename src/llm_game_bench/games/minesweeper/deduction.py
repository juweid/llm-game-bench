"""Constraint-satisfaction deduction and probability analysis for Minesweeper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

type Coord = tuple[int, int]


@dataclass(frozen=True)
class MinesweeperAnalysis:
    """Deduced guaranteed-safe cells, guaranteed mines, and risk estimates."""

    safe_cells: frozenset[Coord]
    mine_cells: frozenset[Coord]
    mine_probabilities: dict[Coord, float]


def neighbors(coord: Coord, width: int, height: int) -> list[Coord]:
    """Return all valid 8-directional neighbors of `coord`."""
    r, c = coord
    out: list[Coord] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                out.append((nr, nc))
    return out


def _build_constraints(
    *,
    width: int,
    height: int,
    revealed_clues: dict[Coord, int],
    known_mines: set[Coord],
    known_safe: set[Coord],
) -> list[tuple[frozenset[Coord], int]]:
    """Build reduced `(hidden_frontier_cells, remaining_mines)` constraints."""
    constraints: dict[frozenset[Coord], int] = {}
    revealed_set = set(revealed_clues)

    for coord, clue in revealed_clues.items():
        if clue <= 0:
            continue
        hidden: set[Coord] = set()
        mine_count = 0
        for nb in neighbors(coord, width, height):
            if nb in known_mines:
                mine_count += 1
            elif nb not in revealed_set and nb not in known_safe:
                hidden.add(nb)
        rem = clue - mine_count
        if hidden and rem >= 0:
            key = frozenset(hidden)
            if key not in constraints or rem < constraints[key]:
                constraints[key] = rem

    return list(constraints.items())


def _connected_components(
    constraints: list[tuple[frozenset[Coord], int]],
) -> list[tuple[list[Coord], list[tuple[frozenset[Coord], int]]]]:
    """Group frontier constraints into independent connected components."""
    cell_to_cidx: dict[Coord, list[int]] = {}
    for idx, (cells, _rem) in enumerate(constraints):
        for cell in cells:
            cell_to_cidx.setdefault(cell, []).append(idx)

    visited_c: set[int] = set()
    components: list[tuple[list[Coord], list[tuple[frozenset[Coord], int]]]] = []

    for start_idx in range(len(constraints)):
        if start_idx in visited_c:
            continue
        queue = [start_idx]
        visited_c.add(start_idx)
        comp_indices: list[int] = []
        comp_cells: set[Coord] = set()
        while queue:
            ci = queue.pop()
            comp_indices.append(ci)
            cells, _rem = constraints[ci]
            for cell in cells:
                comp_cells.add(cell)
                for nxt in cell_to_cidx.get(cell, ()):
                    if nxt not in visited_c:
                        visited_c.add(nxt)
                        queue.append(nxt)
        components.append(
            (sorted(comp_cells), [constraints[i] for i in comp_indices])
        )
    return components


def _exact_component_probabilities(
    cells: list[Coord],
    constraints: list[tuple[frozenset[Coord], int]],
    *,
    max_total_mines: int,
) -> dict[Coord, float] | None:
    """Compute exact marginal mine probabilities for a small frontier component."""
    n = len(cells)
    cell_index = {cell: idx for idx, cell in enumerate(cells)}
    # Precompute for each constraint: bitmask-like tuple of indices & target sum
    indexed_constraints: list[tuple[tuple[int, ...], int]] = []
    cell_constraints: list[list[int]] = [[] for _ in range(n)]
    for c_idx, (c_cells, target) in enumerate(constraints):
        idxs = tuple(cell_index[c] for c in c_cells)
        indexed_constraints.append((idxs, target))
        for i in idxs:
            cell_constraints[i].append(c_idx)

    # Order cells by constraint degree descending for fast pruning
    order = sorted(range(n), key=lambda i: len(cell_constraints[i]), reverse=True)
    assignment = [-1] * n
    assigned_mines = [0] * len(indexed_constraints)
    unassigned_count = [len(idxs) for idxs, _ in indexed_constraints]
    mine_hits = [0] * n
    total_solutions = 0

    def backtrack(pos: int, mines_used: int) -> None:
        nonlocal total_solutions
        if mines_used > max_total_mines:
            return
        if pos == n:
            total_solutions += 1
            for i in range(n):
                if assignment[i] == 1:
                    mine_hits[i] += 1
            return

        idx = order[pos]
        affected = cell_constraints[idx]
        for val in (0, 1):
            feasible = True
            for ci in affected:
                _, target = indexed_constraints[ci]
                new_mines = assigned_mines[ci] + val
                new_rem = unassigned_count[ci] - 1
                if new_mines > target or new_mines + new_rem < target:
                    feasible = False
                    break
            if not feasible:
                continue

            assignment[idx] = val
            for ci in affected:
                assigned_mines[ci] += val
                unassigned_count[ci] -= 1

            backtrack(pos + 1, mines_used + val)

            for ci in affected:
                assigned_mines[ci] -= val
                unassigned_count[ci] += 1
            assignment[idx] = -1

    backtrack(0, 0)
    if total_solutions == 0:
        return None
    return {cells[i]: mine_hits[i] / total_solutions for i in range(n)}


def analyze_minesweeper(
    *,
    width: int,
    height: int,
    num_mines: int,
    revealed_clues: dict[Coord, int],
    exact_component_limit: int = 16,
) -> MinesweeperAnalysis:
    """Run local + coupled-subset deduction and probability estimation on a visible board.

    Uses ONLY public information (`revealed_clues` + total `num_mines`), never peeking
    at hidden mines.
    """
    revealed_set = set(revealed_clues)
    all_hidden = {
        (r, c)
        for r in range(height)
        for c in range(width)
        if (r, c) not in revealed_set
    }
    if not all_hidden:
        return MinesweeperAnalysis(
            safe_cells=frozenset(),
            mine_cells=frozenset(),
            mine_probabilities={},
        )

    known_safe: set[Coord] = set()
    known_mines: set[Coord] = set()

    # Iterative fixed-point deduction (single-cell + coupled-subset differences)
    changed = True
    while changed:
        changed = False
        constraints = _build_constraints(
            width=width,
            height=height,
            revealed_clues=revealed_clues,
            known_mines=known_mines,
            known_safe=known_safe,
        )

        # 1. Trivial single-constraint rules
        for cells, rem in constraints:
            if rem == 0:
                for cell in cells:
                    if cell not in known_safe:
                        known_safe.add(cell)
                        changed = True
            elif rem == len(cells):
                for cell in cells:
                    if cell not in known_mines:
                        known_mines.add(cell)
                        changed = True

        if changed:
            continue

        # 2. Coupled-subset differences: if A is a strict subset of B
        n_c = len(constraints)
        for i in range(n_c):
            cells_a, rem_a = constraints[i]
            for j in range(n_c):
                if i == j:
                    continue
                cells_b, rem_b = constraints[j]
                if len(cells_a) < len(cells_b) and cells_a < cells_b:
                    diff = cells_b - cells_a
                    rem_diff = rem_b - rem_a
                    if rem_diff == 0:
                        for cell in diff:
                            if cell not in known_safe:
                                known_safe.add(cell)
                                changed = True
                    elif rem_diff == len(diff):
                        for cell in diff:
                            if cell not in known_mines:
                                known_mines.add(cell)
                                changed = True

        # 3. Global mine count deduction
        undecided = all_hidden - known_safe - known_mines
        remaining_mines = num_mines - len(known_mines)
        if undecided:
            if remaining_mines == 0:
                known_safe.update(undecided)
                changed = True
            elif remaining_mines == len(undecided):
                known_mines.update(undecided)
                changed = True

    # Build mine probabilities for all hidden cells
    probs: dict[Coord, float] = {}
    for cell in known_safe:
        probs[cell] = 0.0
    for cell in known_mines:
        probs[cell] = 1.0

    remaining_constraints = _build_constraints(
        width=width,
        height=height,
        revealed_clues=revealed_clues,
        known_mines=known_mines,
        known_safe=known_safe,
    )
    remaining_mines = max(0, num_mines - len(known_mines))
    frontier_cells: set[Coord] = set()
    expected_frontier_mines = 0.0

    for comp_cells, comp_constraints in _connected_components(remaining_constraints):
        frontier_cells.update(comp_cells)
        comp_probs: dict[Coord, float] | None = None
        if len(comp_cells) <= exact_component_limit:
            comp_probs = _exact_component_probabilities(
                comp_cells,
                comp_constraints,
                max_total_mines=remaining_mines,
            )

        if comp_probs is not None:
            for cell, p in comp_probs.items():
                if p <= 1e-12:
                    known_safe.add(cell)
                    probs[cell] = 0.0
                elif p >= 1.0 - 1e-12:
                    known_mines.add(cell)
                    probs[cell] = 1.0
                else:
                    probs[cell] = p
                    expected_frontier_mines += p
        else:
            # Heuristic local average fallback for very large frontier components
            acc: dict[Coord, list[float]] = {c: [] for c in comp_cells}
            for c_cells, rem in comp_constraints:
                ratio = rem / len(c_cells)
                for c in c_cells:
                    acc[c].append(ratio)
            for cell, ratios in acc.items():
                est = sum(ratios) / len(ratios) if ratios else 0.5
                probs[cell] = max(0.0, min(1.0, est))
                expected_frontier_mines += probs[cell]

    # Interior (unconstrained) hidden cells share remaining expected mines uniformly
    interior = all_hidden - known_safe - known_mines - frontier_cells
    if interior:
        rem_for_interior = max(0.0, (num_mines - len(known_mines)) - expected_frontier_mines)
        base_prob = max(0.0, min(1.0, rem_for_interior / len(interior)))
        for cell in interior:
            probs[cell] = base_prob

    return MinesweeperAnalysis(
        safe_cells=frozenset(known_safe),
        mine_cells=frozenset(known_mines),
        mine_probabilities=probs,
    )


def is_minesweeper_solvable(
    *,
    width: int,
    height: int,
    mines: set[Coord],
    opening: Coord,
    require_non_trivial: bool = True,
    exact_component_limit: int = 16,
) -> bool:
    """Return True iff `mines` can be cleared from `opening` with zero forced guesses.

    Simulates pure logical deduction (`analyze_minesweeper`) from the initial
    flood-fill at `opening`. When `require_non_trivial=True`, rejects boards
    where the opening flood-fill already reveals every safe cell.
    """
    if opening in mines:
        return False

    num_mines = len(mines)
    safe_total = width * height - num_mines
    revealed: dict[Coord, int] = {}

    def _flood(start: Coord) -> None:
        queue: deque[Coord] = deque([start])
        while queue:
            cur = queue.popleft()
            if cur in revealed or cur in mines:
                continue
            clue = sum(1 for nb in neighbors(cur, width, height) if nb in mines)
            revealed[cur] = clue
            if clue == 0:
                for nb in neighbors(cur, width, height):
                    if nb not in revealed and nb not in mines:
                        queue.append(nb)

    _flood(opening)
    if require_non_trivial and len(revealed) >= safe_total:
        return False

    while len(revealed) < safe_total:
        analysis = analyze_minesweeper(
            width=width,
            height=height,
            num_mines=num_mines,
            revealed_clues=revealed,
            exact_component_limit=exact_component_limit,
        )
        if not analysis.safe_cells:
            return False
        for safe_cell in analysis.safe_cells:
            _flood(safe_cell)

    return True
