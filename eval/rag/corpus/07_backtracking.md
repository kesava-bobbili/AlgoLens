# Recursion and Backtracking

## Conceptual Framework
Backtracking performs depth-first search over an implicit decision tree of partial candidates. At each node, it checks constraints, makes a choice, recurses to extend the candidate, and **undoes (backtracks)** the choice upon return so sibling branches reuse a clean state without copying the entire collection every call.

## Choose → Explore → Unchoose Template
1. **Base case**: If the partial solution is complete (or target sum reached), append a **copy** (`path.copy()`) to `results` and return. Appending the mutable list directly causes all recorded entries to end up empty after backtracking!
2. **Pruning**: Reject invalid branches immediately (e.g., remaining sum `< 0`, column or diagonal already occupied in N-Queens, or duplicate branch at the same recursion depth after sorting).
3. **State restoration**: Pop the last element or restore boolean sets (`cols`, `diag1 = r - c`, `diag2 = r + c`).

## Complexity
Backtracking typically exhibits exponential or factorial worst-case complexity:
- Subsets: **O(n * 2^n)** (there are `2^n` subsets, each copied in up to `O(n)` time).
- Permutations: **O(n * n!)**.
- N-Queens: bounded below **O(n!)** with constraint-set pruning.
- Space complexity is **O(n)** recursion stack depth (excluding output storage).

## Duplicate Handling
For Subsets II or Combination Sum II with duplicate input numbers, sort first and skip `if i > start and nums[i] == nums[i - 1]: continue` so identical values are not chosen at the same tree level while still allowing duplicates across deeper levels.
