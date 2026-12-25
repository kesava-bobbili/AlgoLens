# Weighted Shortest Paths: Dijkstra, Bellman-Ford, and Floyd-Warshall

## Algorithm Selection Matrix
- **Unweighted edges**: Standard BFS (`O(V + E)`).
- **Binary edge weights (`0` or `1`)**: **0-1 BFS** using a deque (`appendleft` for weight-0 edges, `append` for weight-1 edges) in **O(V + E)** time.
- **Non-negative edge weights**: **Dijkstra's algorithm** with a min-heap in **O((V + E) log V)** time. In Python `heapq`, use **lazy deletion**: push `(new_dist, v)` on relaxation and discard popped pairs where `dist > best[u]`. Negative edges violate Dijkstra's greedy finality assumption and produce wrong answers!
- **Negative edge weights (no negative cycles reachable)**: **Bellman-Ford** relaxes all `E` edges `V - 1` times in **O(V * E)** time. Running one extra `V`-th relaxation pass detects a **negative-weight cycle** if any distance still decreases.
- **All-pairs shortest paths (small dense graphs, `V <= 400`)**: **Floyd-Warshall** DP over intermediate vertices `k` (`dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])`) in **O(V^3)** time and **O(V^2)** space. A negative diagonal entry `dist[v][v] < 0` indicates a negative cycle.

## A* Heuristic Search
A* extends Dijkstra by ordering nodes with `f(n) = g(n) + h(n)`. Optimality is preserved when the heuristic `h(n)` is **admissible** (never overestimates true remaining cost), and no node needs re-expansion when `h` is **consistent** (satisfies the triangle inequality).
