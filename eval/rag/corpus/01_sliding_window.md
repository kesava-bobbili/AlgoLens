# Sliding Window Pattern

## Core Concept
The sliding window technique maintains a dynamic contiguous slice `[left, right]` over an array or string. Instead of recomputing an aggregate from scratch for every possible starting index in O(n^2) time, the window expands on the right and shrinks from the left as needed, updating running state incrementally in O(1) per element move.

## Fixed-Size vs Variable-Size Windows
- **Fixed-size window**: Window length `k` is constant. Slide one element forward by adding `nums[right]` and removing `nums[right - k]`. Common tasks include maximum sum subarray of size `k`, moving average, and finding all anagrams in a string.
- **Variable-size window**: Expand `right` to include new elements until a constraint is violated (or satisfied), then advance `left` until the invariant is restored. Examples include longest substring without repeating characters, minimum window substring, and longest subarray with at most `k` distinct elements.

## Invariant and Complexity
Every element is visited by the `right` pointer at most once and by the `left` pointer at most once, giving amortized **O(n)** time complexity. Auxiliary space is **O(1)** for pure numeric running sums or **O(alphabet)** / **O(k)** when tracking character counts in a hash map or frequency array.

## Common Pitfalls and Edge Cases
- Sliding window fails when negative numbers break monotonicity for sum-threshold problems (prefer prefix sums plus a hash map or a monotonic deque instead).
- Off-by-one window length bugs: the inclusive length is `right - left + 1`, not `right - left`.
- Empty inputs, `k > len(nums)`, and strings containing repeated or Unicode characters.
- In minimum-window problems, decrement `matched` only when a required character's count drops strictly below its target frequency.
