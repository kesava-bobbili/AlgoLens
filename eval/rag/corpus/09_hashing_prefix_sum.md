# Hashing, Frequency Maps, and Prefix Sums

## Hash Map Lookup Tradeoffs
Hash tables trade **O(n)** extra space for expected **O(1)** lookup, insert, and delete time. They turn nested quadratic scans into linear passes for membership checks, frequency counting, deduplication, and complement lookup (unsorted Two Sum).

## Core Patterns
- **Grouping Anagrams**: Map canonical signature (either sorted string `O(L log L)` or 26-letter frequency tuple `O(L)`) to list of words.
- **Prefix Sum + Hash Map (Subarray Sum Equals K)**: Let `prefix` be the running sum up to index `i`. Any subarray `(j, i]` sums to `k` iff `prefix[i] - prefix[j] == k`, so add `seen[prefix - k]` to the answer. Initialize `seen = {0: 1}` to count subarrays starting at index `0`. Works even with **negative numbers and zeros**, unlike sliding window!
- **Longest Consecutive Sequence**: Store all numbers in a `set`, and begin counting streak length **only** when `num - 1` is not in the set so every element is scanned at most twice (**O(n)** total).

## Edge Cases and Collisions
- Unhashable keys (lists, dicts, sets) must be converted to immutable tuples or frozensets.
- Worst-case hash collision degradation is `O(n)` per op (mitigated by randomized hashing in Python).
- Forgetting `{0: 1}` initialization misses valid prefix subarrays; updating `seen[prefix]` before querying `prefix - k` incorrectly counts empty subarrays when `k == 0`.
