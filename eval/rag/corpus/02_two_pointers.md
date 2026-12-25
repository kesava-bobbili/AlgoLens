# Two Pointers Pattern

## Overview
Two pointers traverse a linear structure (array, string, or linked list) with two indices that move toward each other, in the same direction, or at different speeds. It eliminates redundant nested loops and keeps auxiliary memory constant.

## Primary Variants
1. **Opposite-end converging pointers**: Start `left = 0` and `right = n - 1` on a sorted array or string. Used in Two Sum II (sorted input), Container With Most Water, valid palindrome checking, and 3Sum (after sorting and fixing one element).
2. **Same-direction read/write pointers**: One index scans every item while a slow write index tracks the next unique or non-zero slot, enabling in-place deduplication and partitioning without extra allocation.
3. **Floyd's fast and slow pointers (tortoise and hare)**: Advance `slow` by 1 step and `fast` by 2 steps to detect cycles in a linked list, locate the middle node, or find the cycle entry point.

## Complexity and Guarantees
- Time complexity is typically **O(n)** after any required preprocessing (sorting raises 3Sum to **O(n^2)** including the initial **O(n log n)** sort).
- Space complexity is **O(1)** extra space (excluding output lists).

## Edge Cases
- Duplicate values when enumerating unique triplets or quadruplets require explicit skipping after recording a valid match.
- Input must actually be sorted before moving opposite-end pointers based on sum comparison; unsorted Two Sum should use a hash map instead.
- Empty or single-element linked lists and null-checks before `fast.next.next`.
