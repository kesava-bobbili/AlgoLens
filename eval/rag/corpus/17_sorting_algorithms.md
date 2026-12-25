# Sorting Algorithms and Selection Trade-Offs

## Comparison Sorts
- **Merge Sort**: Divide-and-conquer, guaranteed **O(n log n)** worst-case time, **O(n)** auxiliary space, **stable**. Excels on linked lists (`O(1)` extra space for pointer merging), external disk sorting, and **counting inversions** during the merge step.
- **Quicksort**: In-place average **O(n log n)** time, **O(log n)** stack space, **not stable**. Deterministic pivots degrade to **O(n^2)** on already-sorted input; use **randomized pivot selection** or median-of-three, and Hoare/3-way Dutch National Flag partitioning when many duplicates exist.
- **Heapsort**: Guaranteed **O(n log n)** worst-case and **O(1)** extra space, **not stable**, poorer CPU cache locality than quicksort.
- **Timsort (Python `sorted` / `list.sort`)**: Hybrid merge + insertion sort that exploits pre-sorted runs (**O(n)** best case, **O(n log n)** worst case, **stable**).

## Non-Comparison Linear Sorts
- **Counting Sort**: **O(n + K)** time and space for bounded integers in `[0, K]`.
- **Radix Sort**: Processes digits from least significant to most significant using stable counting sort in **O(d * (n + b))**.

## Quickselect (Kth Largest/Smallest)
Quickselect partitions like quicksort but recurses into **only one side**, yielding **O(n)** expected time and **O(1)** space (worst-case **O(n^2)** without median-of-medians or randomization). For streaming data or fixed small `k`, prefer a min-heap of size `k` instead.
