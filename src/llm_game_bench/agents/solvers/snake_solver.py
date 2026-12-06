"""Classical BFS + tail-safety Snake solver baseline."""

from __future__ import annotations

import time
from collections import deque

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse
from llm_game_bench.games.snake.engine import DELTAS, Coord, GameSnake


def _neighbors(coord: Coord, width: int, height: int) -> list[tuple[str, Coord]]:
    r, c = coord
    out: list[tuple[str, Coord]] = []
    for action, (dr, dc) in DELTAS.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < height and 0 <= nc < width:
            out.append((action, (nr, nc)))
    return out


def _bfs_path(
    start: Coord,
    goal: Coord,
    *,
    blocked: set[Coord],
    width: int,
    height: int,
    allowed_first_actions: set[str] | None = None,
) -> list[str] | None:
    """Return shortest action sequence from `start` to `goal` avoiding `blocked`."""
    if start == goal:
        return []
    queue: deque[tuple[Coord, list[str]]] = deque([(start, [])])
    visited: set[Coord] = {start}
    while queue:
        curr, path = queue.popleft()
        for action, nxt in _neighbors(curr, width, height):
            if not path and allowed_first_actions is not None and action not in allowed_first_actions:
                continue
            if nxt == goal:
                return [*path, action]
            if nxt in visited or nxt in blocked:
                continue
            visited.add(nxt)
            queue.append((nxt, [*path, action]))
    return None


def _reachable_area(
    start: Coord,
    *,
    blocked: set[Coord],
    width: int,
    height: int,
) -> int:
    """Count cells reachable from `start` via flood-fill."""
    queue: deque[Coord] = deque([start])
    visited: set[Coord] = {start}
    while queue:
        curr = queue.popleft()
        for _act, nxt in _neighbors(curr, width, height):
            if nxt in visited or nxt in blocked:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return len(visited) - 1


def _simulate_path(
    snake: list[Coord],
    path: list[str],
    *,
    grows_on_last: bool,
) -> list[Coord]:
    """Simulate a head-to-tail snake walking `path`."""
    body = deque(snake)
    for idx, action in enumerate(path):
        dr, dc = DELTAS[action]
        hr, hc = body[0]
        body.appendleft((hr + dr, hc + dc))
        if not (grows_on_last and idx == len(path) - 1):
            body.pop()
    return list(body)


def _can_reach_tail(snake: list[Coord], *, width: int, height: int) -> bool:
    """Return True if the snake head can reach its tail cell (or board is full)."""
    if len(snake) >= width * height:
        return True
    head = snake[0]
    tail = snake[-1]
    blocked = set(snake[:-1])  # tail itself is the goal and vacates as snake moves
    path = _bfs_path(head, tail, blocked=blocked, width=width, height=height)
    return path is not None and len(path) >= 1


class SafeBFSSnakeAgent(Agent):
    """Strong classical Snake baseline using BFS-to-food with tail-reachability check."""

    name = "bfs-snake"
    display_name = "Safe BFS (Snake Solver)"

    def select_action(self, game: Game) -> AgentResponse:
        if not isinstance(game, GameSnake):
            raise TypeError(f"SafeBFSSnakeAgent only supports GameSnake, got {type(game).__name__}.")

        t0 = time.perf_counter()
        legal = game.legal_actions()
        if not legal:
            return AgentResponse(action=None, forfeit=True, reasoning="No legal actions.")

        snake = game.snake
        head = snake[0]
        tail = snake[-1]
        food = game.food
        w, h = game.width, game.height
        legal_set = set(legal)

        # 1. Try shortest path to food if post-eat state keeps tail reachable
        if food is not None:
            blocked_for_food = set(snake[:-1])  # current tail vacates on step 1
            path_to_food = _bfs_path(
                head,
                food,
                blocked=blocked_for_food,
                width=w,
                height=h,
                allowed_first_actions=legal_set,
            )
            if path_to_food:
                virtual_snake = _simulate_path(snake, path_to_food, grows_on_last=True)
                if _can_reach_tail(virtual_snake, width=w, height=h):
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    return AgentResponse(
                        action=path_to_food[0],
                        latency_ms=round(elapsed, 3),
                        reasoning=f"safe_bfs_food(dist={len(path_to_food)})",
                    )

        # 2. Otherwise pick the safest survival move (prefer tail reachability + open area)
        best_action: str | None = None
        best_key: tuple[int, int, int] = (-1, -1, -1)
        occupied = set(snake)

        for action in legal:
            dr, dc = DELTAS[action]
            nxt = (head[0] + dr, head[1] + dc)
            if not (0 <= nxt[0] < h and 0 <= nxt[1] < w):
                continue
            ate = food is not None and nxt == food
            if nxt in occupied and (ate or nxt != tail):
                continue

            next_snake = _simulate_path(snake, [action], grows_on_last=ate)
            tail_ok = 1 if _can_reach_tail(next_snake, width=w, height=h) else 0
            area = _reachable_area(
                next_snake[0],
                blocked=set(next_snake[:-1]),
                width=w,
                height=h,
            )
            food_dist = (
                abs(nxt[0] - food[0]) + abs(nxt[1] - food[1]) if food is not None else 0
            )
            key = (tail_ok, area, food_dist)
            if key > best_key:
                best_key = key
                best_action = action

        elapsed = (time.perf_counter() - t0) * 1000.0
        if best_action is None:
            return AgentResponse(
                action=legal[0],
                latency_ms=round(elapsed, 3),
                reasoning="no_safe_move_fallback",
            )

        mode = "chase_tail" if best_key[0] == 1 else "max_space"
        return AgentResponse(
            action=best_action,
            latency_ms=round(elapsed, 3),
            reasoning=f"{mode}(area={best_key[1]})",
        )
