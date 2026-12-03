"""Bounded ARC transformations; no eval, Python execution, lookup tables or I/O.

Every proposal runs the same straight-line program on each demonstration and
test input. Example consistency is evidence about those examples only.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, StrictInt

from evo_blackboard.benchmarks.arc_agi import Grid, _assert_grid
from evo_blackboard.genomes.cooperation import StrictModel


class ArcOperation(StrictModel):
    op: Literal["rotate", "flip", "transpose", "recolor", "crop", "component",
                "scale", "tile", "translate", "fill_holes", "mirror"]
    args: list[StrictInt] = Field(max_length=10, strict=True)


def _arguments(operation: ArcOperation, count: int) -> list[int]:
    if len(operation.args) != count or any(type(x) is not int for x in operation.args):
        raise ValueError(f"{operation.op} requires {count} integer arguments")
    return operation.args


def _color(color: int) -> None:
    if not 0 <= color <= 9:
        raise ValueError("color must lie in 0..9")


def _components(grid: Grid, background: int) -> list[list[tuple[int, int]]]:
    """4-connected monochromatic non-background objects; row-major ties."""
    seen: set[tuple[int, int]] = set()
    objects: list[list[tuple[int, int]]] = []
    height, width = len(grid), len(grid[0])
    for r in range(height):
        for c in range(width):
            if (r, c) in seen or grid[r][c] == background:
                continue
            queue = [(r, c)]
            seen.add((r, c))
            cells: list[tuple[int, int]] = []
            while queue:
                y, x = queue.pop()
                cells.append((y, x))
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if (0 <= yy < height and 0 <= xx < width and (yy, xx) not in seen
                            and grid[yy][xx] == grid[r][c]):
                        seen.add((yy, xx))
                        queue.append((yy, xx))
            objects.append(sorted(cells))
    return objects


def _crop(grid: Grid, cells: list[tuple[int, int]]) -> Grid:
    if not cells:
        raise ValueError("cannot crop empty foreground")
    top, bottom = min(r for r, _ in cells), max(r for r, _ in cells)
    left, right = min(c for _, c in cells), max(c for _, c in cells)
    return [row[left:right + 1] for row in grid[top:bottom + 1]]


def apply_operation(grid: Grid, operation: ArcOperation) -> Grid:
    op = operation.op
    height, width = len(grid), len(grid[0])
    if op == "rotate":
        turns, = _arguments(operation, 1)
        if turns not in (0, 1, 2, 3):
            raise ValueError("rotate turns must lie in 0..3")
        for _ in range(turns):
            grid = [list(row) for row in zip(*grid[::-1])]
        return grid
    if op in {"flip", "mirror"}:
        axis, = _arguments(operation, 1)
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (rows) or 1 (columns)")
        reflected = grid[::-1] if axis == 0 else [row[::-1] for row in grid]
        if op == "flip":
            return reflected
        if (height if axis == 0 else width) * 2 > 30:
            raise ValueError("mirror exceeds 30 cells")
        return grid + reflected if axis == 0 else [a + b for a, b in zip(grid, reflected)]
    if op == "transpose":
        _arguments(operation, 0)
        return [list(row) for row in zip(*grid)]
    if op == "recolor":
        mapping = _arguments(operation, 10)
        for color in mapping:
            _color(color)
        return [[mapping[cell] for cell in row] for row in grid]
    if op == "crop":
        background, = _arguments(operation, 1)
        _color(background)
        return _crop(grid, [(r, c) for r in range(height) for c in range(width)
                            if grid[r][c] != background])
    if op == "component":
        background, selection = _arguments(operation, 2)
        _color(background)
        if selection not in (0, 1):
            raise ValueError("component selector must be 0 (largest) or 1 (smallest)")
        objects = _components(grid, background)
        if not objects:
            raise ValueError("no foreground component")
        objects.sort(key=lambda cells: ((-1 if selection == 0 else 1) * len(cells), cells[0]))
        cells = objects[0]
        masked = [[background] * width for _ in range(height)]
        for r, c in cells:
            masked[r][c] = grid[r][c]
        return _crop(masked, cells)
    if op in {"scale", "tile"}:
        rows, columns = _arguments(operation, 2)
        if not (1 <= rows <= 4 and 1 <= columns <= 4):
            raise ValueError("scale/tile factors must lie in 1..4")
        if height * rows > 30 or width * columns > 30:
            raise ValueError("scale/tile exceeds 30 cells")
        if op == "tile":
            return [row * columns for row in grid] * rows
        return [[cell for cell in row for _ in range(columns)]
                for row in grid for _ in range(rows)]
    if op == "translate":
        dy, dx, background = _arguments(operation, 3)
        _color(background)
        if not (-30 <= dx <= 30 and -30 <= dy <= 30):
            raise ValueError("translation exceeds bounds")
        return [[grid[r - dy][c - dx] if 0 <= r - dy < height and 0 <= c - dx < width
                 else background for c in range(width)] for r in range(height)]
    if op == "fill_holes":
        background, fill = _arguments(operation, 2)
        _color(background)
        _color(fill)
        reachable = {(r, c) for r in range(height) for c in range(width)
                     if (r in (0, height - 1) or c in (0, width - 1)) and grid[r][c] == background}
        queue = list(reachable)
        while queue:
            r, c = queue.pop()
            for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (0 <= y < height and 0 <= x < width and (y, x) not in reachable
                        and grid[y][x] == background):
                    reachable.add((y, x))
                    queue.append((y, x))
        return [[fill if cell == background and (r, c) not in reachable else cell
                 for c, cell in enumerate(row)] for r, row in enumerate(grid)]
    raise ValueError("unknown operation")


def execute_arc_program(program: list[dict], grid: Grid, *, seed: int) -> Grid:
    """Seed is explicit; the interpreter itself has no stochastic operations."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if not isinstance(program, list) or len(program) > 8:
        raise ValueError("program must contain at most eight operations")
    _assert_grid(grid, "input")
    current = [list(row) for row in grid]
    for payload in program:
        operation = ArcOperation.model_validate(payload)
        current = apply_operation(current, operation)
        _assert_grid(current, "intermediate output")
    return [list(row) for row in current]
