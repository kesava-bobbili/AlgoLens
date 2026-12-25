# Dynamic Programming (DP)

## When to Apply DP
Dynamic programming solves optimization and counting problems exhibiting two properties:
1. **Optimal substructure**: An optimal solution is built from optimal solutions to smaller subproblems.
2. **Overlapping subproblems**: Naive recursion recomputes identical states exponentially many times.

## Top-Down Memoization vs Bottom-Up Tabulation
- **Memoization (top-down)**: Write the recurrence recursively and cache results by state key (`functools.lru_cache` or a dict). Easier to derive and computes only reachable states, but risks Python recursion-limit overhead for deep chains (`n > 1000`).
- **Tabulation (bottom-up)**: Iteratively fill a DP array/table in topological dependency order. Avoids call-stack overhead and enables **rolling-array space optimization** (e.g., Fibonacci or 0/1 knapsack compressed from `O(n * W)` to `O(W)` by iterating capacity in reverse).

## Classic State Formulations
- **0/1 Knapsack**: `dp[i][w] = max(dp[i-1][w], val[i] + dp[i-1][w - wt[i]])`. Reverse capacity loop when compressing to 1D so each item is used at most once.
- **Unbounded Knapsack / Coin Change**: Iterate capacity forward so coins can be reused arbitrarily many times.
- **Longest Common Subsequence (LCS)**: 2D grid matching characters of two strings in `O(m * n)` time and space.
- **Longest Increasing Subsequence (LIS)**: `O(n^2)` DP or `O(n log n)` patience sorting with binary search (`bisect_left`).

## Edge Cases
- Unreachable states initialized to `float('inf')` (minimization) or `-inf` (maximization).
- Empty strings, zero capacity, negative weights, and integer modulo `10^9 + 7` for counting problems.
