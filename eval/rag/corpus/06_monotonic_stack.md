# Stack, Queue, and Monotonic Stack

## Standard Stack and Queue Uses
- **LIFO Stack**: Balanced parentheses/brackets validation, expression evaluation, iterative DFS, and undo history.
- **FIFO Queue / Deque**: Level-order tree traversal, sliding-window maximum (monotonic deque), and task buffering.

## Monotonic Stack Pattern
A monotonic stack keeps indices whose values are strictly increasing or decreasing from bottom to top. Whenever a new element violates monotonicity, pop elements until the invariant holds and record the popping element as their **next greater** (or next smaller) neighbor.

Classic problems:
- **Next Greater Element / Daily Temperatures**: Store indices in a decreasing stack; when `temp[i] > temp[stack[-1]]`, pop `idx` and record wait `i - idx`.
- **Largest Rectangle in Histogram**: Maintain an increasing stack of bar heights. When a shorter bar arrives at `i`, the popped bar's height extends from the new stack top + 1 to `i - 1`. Append a sentinel `0` height to flush remaining bars.
- **Trapping Rain Water**: Can be solved with a decreasing stack summing horizontal water layers, or with O(1)-space opposite-end two pointers.

## Amortized Complexity
Although there is a `while` loop nested inside a `for` loop, each index is pushed once and popped at most once. Therefore total runtime is **O(n)** with **O(n)** worst-case auxiliary space.

## Edge Cases
- Storing values instead of indices loses span distance information.
- Unpopped elements remaining after the scan need sentinel flushing or explicit default values (e.g., `-1`).
