"""Reference Python algorithm templates indexed for code-search RAG evaluation."""

from collections import deque


def kahn_topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:
    """Return a topological ordering of a DAG, or [] if a cycle exists."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    indegree = [0] * num_nodes
    for src, dst in edges:
        adj[src].append(dst)
        indegree[dst] += 1

    queue = deque(node for node in range(num_nodes) if indegree[node] == 0)
    order: list[int] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in adj[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return order if len(order) == num_nodes else []


class DisjointSetUnion:
    """Union-Find with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def longest_subarray_at_most_k_zeros(nums: list[int], k: int) -> int:
    """Variable sliding window finding the longest binary subarray with <= k zeros."""
    left = 0
    zeros = 0
    best = 0
    for right, val in enumerate(nums):
        if val == 0:
            zeros += 1
        while zeros > k:
            if nums[left] == 0:
                zeros -= 1
            left += 1
        best = max(best, right - left + 1)
    return best


def lower_bound_feasible(lo: int, hi: int, feasible) -> int:
    """Binary search for the minimal integer x in [lo, hi] with feasible(x) True."""
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
