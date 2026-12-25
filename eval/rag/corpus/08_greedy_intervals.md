# Greedy Algorithms and Intervals

## When Greedy Works
A greedy algorithm commits to the locally optimal choice at each step without revising previous decisions. Correctness requires the **greedy-choice property** and **optimal substructure**, usually proven via an **exchange argument** (showing any optimal solution can swap in the greedy pick without becoming worse).

## Interval Patterns
- **Merge Intervals**: Sort intervals by start time `interval[0]`. Extend the last merged interval's end `max(end, cur_end)` if `cur_start <= last_end`, otherwise append a new interval. Time: **O(n log n)**.
- **Non-overlapping Intervals / Activity Selection**: Sort intervals by **end time** `interval[1]` (earliest finish time first). Greedily keep the interval finishing earliest because it leaves maximum room for remaining intervals. Sorting by start time or duration fails on counterexamples.
- **Meeting Rooms II (minimum concurrent rooms)**: Use a min-heap of active end times or sweep-line start/end events sorted by timestamp.

## Classic Non-Interval Examples
- **Jump Game**: Track farthest reachable index `max_reach`; fail early if current index `i > max_reach`.
- **Gas Station**: Reset starting station to `i + 1` whenever running tank drops below zero (total gas >= total cost guarantees a unique tour exists).

## When Greedy Fails
Canonical counterexample: Coin Change with arbitrary denominations such as `[1, 3, 4]` and target `6`. Greedy selects `4 + 1 + 1` (3 coins) instead of optimal `3 + 3` (2 coins). Use DP whenever local choices couple globally.
