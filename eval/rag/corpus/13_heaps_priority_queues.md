# Heaps and Priority Queues

## Core Properties
A binary heap is a complete binary tree stored compactly inside an array, where parent `i` relates to children `2*i + 1` and `2*i + 2` (and child `j` has parent `(j - 1) // 2`). Python's `heapq` module implements a **min-heap** only; simulate a max-heap by storing negated keys `(-priority, value)` or custom comparison wrappers.

## Complexity Trade-Offs
- **Build heap (`heapq.heapify`)**: **O(n)** bottom-up using sift-down, strictly faster than inserting `n` elements individually (**O(n log n)**).
- **Push / Pop (`heappush`, `heappop`)**: **O(log n)** time; peek minimum at `heap[0]` in **O(1)**.
- **Top-K elements**: Maintain a min-heap of size `k` in **O(n log k)** time and **O(k)** space — preferred over full sorting (**O(n log n)**) when `k << n`.

## Classic Patterns
- **K-Way Merge (Merge K Sorted Lists)**: Seed a min-heap with the head element of each list `(val, list_idx, node_idx)` in **O(N log k)** total time.
- **Median from Data Stream (Two Heaps)**: Balance a max-heap for the lower half and a min-heap for the upper half so sizes differ by at most 1; query median in **O(1)** and insert in **O(log n)**.
- **Task Scheduler / Lazy Deletion**: Because `heapq` lacks O(log n) arbitrary removal, push updated tuples and skip stale entries upon popping (or track frequencies with a hash map).

## Edge Cases
- Tuple tie-breaking crash in Python: if priorities tie, `heapq` compares the next element; include a monotonic counter `(priority, seq, payload)` when payloads are uncomparable (e.g., dicts or nodes).
- Empty heap access (`IndexError`), `k == 0`, and negated `-inf`/float NaN keys.
