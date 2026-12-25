# Graph Traversal: BFS, DFS, and Topological Sort

## Breadth-First Search (BFS)
BFS uses a FIFO queue (`collections.deque`) to explore vertices level by level. Because nodes are visited in non-decreasing distance order from the source, BFS guarantees the **shortest path in unweighted graphs** and runs in **O(V + E)** time and **O(V)** space. Mark nodes as visited when **enqueuing** (not when dequeuing) to prevent duplicate queue entries and memory blowup. Multi-source BFS initializes the queue with all starting cells simultaneously (e.g., Rotting Oranges, distance to nearest zero in a grid).

## Depth-First Search (DFS) and Cycle Detection
DFS explores recursively or via an explicit stack in **O(V + E)** time.
- **Undirected graphs**: Track the immediate `parent` node; encountering a visited neighbor that is not `parent` reveals a cycle.
- **Directed graphs (3-color DFS)**: Maintain states `0 = unvisited`, `1 = visiting (on current recursion stack)`, and `2 = visited (finished)`. Seeing a neighbor in state `1` proves a back-edge and therefore a directed cycle.

## Topological Ordering
A DAG admits a linear ordering where every edge `u -> v` places `u` before `v`. **Kahn's algorithm** repeatedly pops zero-indegree nodes from a queue and decrements neighbors' indegrees. If fewer than `V` nodes are emitted, the graph contains a cycle.

## Grid Problems and Disconnected Graphs
Always loop over all vertices (or grid cells) to cover disconnected components (Number of Islands). Check grid bounds before indexing. For weighted non-negative graphs use Dijkstra's algorithm (`O((V + E) log V)`) with a min-heap instead of plain BFS.
