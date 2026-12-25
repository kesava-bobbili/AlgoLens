# Binary Search Pattern

## Core Requirement
Binary search halves a search space each iteration in **O(log n)** time and **O(1)** extra space. It applies whenever a predicate `feasible(x)` is **monotonic** (`False, False, ..., True, True`), not only on explicitly sorted arrays.

## Boundary Templates
- **Exact target**: Loop `while left <= right`, inspect `mid = left + (right - left) // 2` (prevents 32-bit overflow in C++/Java). Return `mid` on match, move `left = mid + 1` or `right = mid - 1`.
- **Lower bound (first index where `feasible(mid)` is True)**: Loop `while left < right`; if `feasible(mid)` set `right = mid`, else set `left = mid + 1`. When the loop terminates, `left == right` points to the minimal valid answer.
- **Search on the answer space**: Apply lower-bound binary search over candidate numeric answers such as minimum ship capacity, Koko Eating Bananas eating speed, or minimum days to make bouquets, where feasibility is checked in `O(n)` greedy time for **O(n log R)** total complexity.

## Rotated Sorted Arrays and Peak Finding
In a rotated sorted array with distinct elements, at least one half (`[left, mid]` or `[mid, right]`) is always sorted; compare `nums[mid]` with `nums[left]` to decide which half holds the target. When duplicates exist and `nums[left] == nums[mid] == nums[right]`, shrink both ends (`left += 1`, `right -= 1`), degrading worst-case time to **O(n)**.

## Edge Cases
- Infinite loops caused by setting `left = mid` with floor midpoint; prefer `mid = left + (right - left + 1) // 2` for upper-bound loops.
- Target smaller than minimum or larger than maximum element; empty arrays.
