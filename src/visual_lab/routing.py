"""Transit routing algorithms comparing Dijkstra, A*, and transfer-penalized pathfinding."""

from dataclasses import dataclass
import heapq
import math


@dataclass(frozen=True)
class Station:
    """Transit station with planar coordinates (km) for A* heuristic lower bounds."""

    station_id: str
    name: str
    x: float
    y: float


@dataclass(frozen=True)
class TransitEdge:
    """Undirected transit segment belonging to a specific transit line."""

    u: str
    v: str
    line: str
    minutes: float


@dataclass(frozen=True)
class RouteResult:
    """Optimal route, generalized cost breakdown, and search work metrics."""

    algorithm: str
    origin: str
    destination: str
    path: tuple[str, ...]
    lines_used: tuple[str, ...]
    travel_minutes: float
    transfers: int
    generalized_cost: float
    nodes_expanded: int


class TransitNetwork:
    """Multi-line urban transit network supporting transfer-aware state search."""

    def __init__(self, stations: list[Station], edges: list[TransitEdge]) -> None:
        self.stations = {s.station_id: s for s in stations}
        self.edges = edges
        self.adj: dict[str, list[TransitEdge]] = {sid: [] for sid in self.stations}
        for e in edges:
            self.adj[e.u].append(e)
            self.adj[e.v].append(TransitEdge(e.v, e.u, e.line, e.minutes))

    def heuristic_minutes(self, a: str, b: str, max_speed_km_per_min: float = 1.4) -> float:
        """Admissible Euclidean lower-bound travel time (minutes)."""
        sa, sb = self.stations[a], self.stations[b]
        dist = math.hypot(sa.x - sb.x, sa.y - sb.y)
        return dist / max_speed_km_per_min


def build_city_network() -> TransitNetwork:
    """Construct a deterministic 16-station, 4-line benchmark transit network."""
    stations = [
        Station("S01", "Westgate", 0.0, 4.0),
        Station("S02", "Harbor", 2.0, 4.2),
        Station("S03", "Midtown", 4.5, 4.0),
        Station("S04", "Civic Center", 7.0, 4.1),
        Station("S05", "East Terminal", 9.8, 4.0),
        Station("S06", "North Park", 2.2, 7.0),
        Station("S07", "Tech Campus", 4.6, 6.9),
        Station("S08", "Observatory", 7.3, 6.8),
        Station("S09", "University", 9.6, 6.5),
        Station("S10", "Old Town", 2.1, 1.5),
        Station("S11", "Riverfront", 4.7, 1.4),
        Station("S12", "Market Sq", 7.1, 1.6),
        Station("S13", "Airport Hub", 9.9, 1.3),
        Station("S14", "Science Lab", 5.8, 5.4),
        Station("S15", "Central Yard", 5.9, 2.7),
        Station("S16", "Innovation Bay", 11.5, 3.8),
    ]
    edges = [
        # Blue Line (East-West express spine)
        TransitEdge("S01", "S02", "Blue", 3.0),
        TransitEdge("S02", "S03", "Blue", 4.0),
        TransitEdge("S03", "S04", "Blue", 4.0),
        TransitEdge("S04", "S05", "Blue", 4.0),
        TransitEdge("S05", "S16", "Blue", 3.5),
        # Emerald Line (North-South fast loop with tempting shortcuts)
        TransitEdge("S06", "S02", "Emerald", 4.0),
        TransitEdge("S02", "S10", "Emerald", 4.0),
        TransitEdge("S07", "S03", "Emerald", 3.5),
        TransitEdge("S03", "S11", "Emerald", 3.8),
        TransitEdge("S08", "S04", "Emerald", 3.5),
        TransitEdge("S04", "S12", "Emerald", 3.5),
        # Amber Line (Diagonal commuter bypass connecting West -> North -> East)
        TransitEdge("S01", "S06", "Amber", 5.2),
        TransitEdge("S06", "S07", "Amber", 3.5),
        TransitEdge("S07", "S14", "Amber", 3.0),
        TransitEdge("S14", "S08", "Amber", 3.0),
        TransitEdge("S08", "S09", "Amber", 3.4),
        TransitEdge("S09", "S16", "Amber", 4.5),
        # Violet Line (Southern corridor & airport link)
        TransitEdge("S01", "S10", "Violet", 4.8),
        TransitEdge("S10", "S11", "Violet", 3.8),
        TransitEdge("S11", "S15", "Violet", 2.8),
        TransitEdge("S15", "S12", "Violet", 2.7),
        TransitEdge("S12", "S13", "Violet", 4.0),
        TransitEdge("S13", "S16", "Violet", 4.8),
        TransitEdge("S14", "S04", "Violet", 2.5),
    ]
    return TransitNetwork(stations, edges)


def find_route(
    network: TransitNetwork,
    origin: str,
    destination: str,
    transfer_penalty: float = 0.0,
    use_astar: bool = False,
) -> RouteResult:
    """Run Dijkstra, A*, or transfer-penalized state search between two stations."""
    # State is (station_id, current_line_or_None)
    start_state = (origin, None)
    pq: list[tuple[float, float, str, str | None]] = [(0.0, 0.0, origin, None)]
    best_cost: dict[tuple[str, str | None], float] = {start_state: 0.0}
    parent: dict[tuple[str, str | None], tuple[tuple[str, str | None], str, float]] = {}
    expanded = 0
    goal_state: tuple[str, str | None] | None = None

    while pq:
        _, g_cost, u, cur_line = heapq.heappop(pq)
        state = (u, cur_line)
        if g_cost > best_cost.get(state, float("inf")) + 1e-9:
            continue
        expanded += 1
        if u == destination:
            goal_state = state
            break

        for edge in network.adj[u]:
            switch_cost = transfer_penalty if (cur_line is not None and cur_line != edge.line) else 0.0
            nxt_state = (edge.v, edge.line)
            nxt_g = g_cost + edge.minutes + switch_cost
            if nxt_g + 1e-9 < best_cost.get(nxt_state, float("inf")):
                best_cost[nxt_state] = nxt_g
                parent[nxt_state] = (state, edge.line, edge.minutes)
                h = network.heuristic_minutes(edge.v, destination) if use_astar else 0.0
                heapq.heappush(pq, (nxt_g + h, nxt_g, edge.v, edge.line))

    if goal_state is None:
        raise ValueError(f"No route from {origin} to {destination}")

    stations_rev: list[str] = [goal_state[0]]
    lines_rev: list[str] = []
    travel_min = 0.0
    cur = goal_state
    while cur in parent:
        prev_state, line_name, mins = parent[cur]
        travel_min += mins
        lines_rev.append(line_name)
        stations_rev.append(prev_state[0])
        cur = prev_state

    path = tuple(reversed(stations_rev))
    lines = tuple(reversed(lines_rev))
    transfers = sum(1 for i in range(1, len(lines)) if lines[i] != lines[i - 1])
    algo_name = (
        f"Transfer-Aware (penalty={transfer_penalty:g}m)"
        if transfer_penalty > 0
        else ("A* (Euclidean Heuristic)" if use_astar else "Dijkstra (Time-Optimal)")
    )

    return RouteResult(
        algorithm=algo_name,
        origin=origin,
        destination=destination,
        path=path,
        lines_used=lines,
        travel_minutes=round(travel_min, 2),
        transfers=transfers,
        generalized_cost=round(best_cost[goal_state], 2),
        nodes_expanded=expanded,
    )


def benchmark_routing(network: TransitNetwork | None = None) -> list[dict[str, object]]:
    """Benchmark Dijkstra, A*, and Transfer-Aware routing across key OD pairs."""
    net = network or build_city_network()
    pairs = [("S06", "S13"), ("S01", "S16"), ("S10", "S09"), ("S02", "S13")]
    summary: list[dict[str, object]] = []
    for orig, dest in pairs:
        for use_astar, penalty in [(False, 0.0), (True, 0.0), (True, 7.0)]:
            r = find_route(net, orig, dest, transfer_penalty=penalty, use_astar=use_astar)
            summary.append(
                {
                    "pair": f"{orig}->{dest}",
                    "algorithm": r.algorithm,
                    "path": list(r.path),
                    "lines": list(r.lines_used),
                    "travel_minutes": r.travel_minutes,
                    "transfers": r.transfers,
                    "generalized_cost": r.generalized_cost,
                    "nodes_expanded": r.nodes_expanded,
                }
            )
    return summary
