# Union-Find (Disjoint Set Union) and Minimum Spanning Trees

## Core Operations and Amortized Bound
Disjoint Set Union (DSU) maintains a partition of elements into disjoint sets supporting `find(x)` and `union(a, b)`. Combining **path compression** (flattening parent pointers during `find`) with **union by rank or size** (attaching the shorter/smaller tree under the taller/larger root) yields **O(alpha(n))** amortized time per operation, where `alpha` is the inverse Ackermann function (`alpha(n) <= 4` for all practical `n`). Space complexity is **O(n)**.

## Graph Connectivity Patterns
- **Connected Components & Redundant Connection**: Iterate over undirected edges; if `find(u) == find(v)` before unioning, edge `(u, v)` closes an undirected cycle.
- **Accounts Merge / Dynamic Equivalence**: Map emails or entity IDs to representative indices and union items sharing an attribute.
- **Offline Reverse Processing**: Standard DSU does not support edge deletions cleanly; process deletion queries in reverse order as edge insertions.

## Minimum Spanning Tree (MST)
- **Kruskal's Algorithm**: Sort edges by weight (**O(E log E)**), then greedily add each edge if `union(u, v)` succeeds (no cycle). Preferred for **sparse graphs**.
- **Prim's Algorithm**: Grow a single tree from a start vertex using a min-heap of crossing edges (**O((V + E) log V)**). Preferred for **dense graphs**.

## Limitations
DSU tracks **undirected** reachability only; do not use DSU to detect cycles in **directed** graphs (use 3-color DFS or Kahn's topological sort instead).
