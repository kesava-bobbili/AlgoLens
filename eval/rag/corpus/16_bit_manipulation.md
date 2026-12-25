# Bit Manipulation and Bitmask Techniques

## Essential Bitwise Identities
- **XOR self-cancellation**: `a ^ a == 0` and `a ^ 0 == a`. XORing an array where every element appears twice except one isolates the unique element in **O(n)** time and **O(1)** space.
- **Clear lowest set bit (Brian Kernighan's trick)**: `n & (n - 1)` strips the rightmost `1` bit; looping until `n == 0` counts set bits (popcount) in **O(number of 1-bits)**.
- **Power-of-two test**: `n > 0 and (n & (n - 1)) == 0`.
- **Isolate lowest set bit**: `n & -n` extracts the rightmost `1` bit (used heavily in Fenwick / Binary Indexed Trees).

## Bitmask Enumeration and DP
For small sets (`n <= 20`), encode subset membership as an integer bitmask `mask` in `[0, 2^n)`.
- Test bit `i`: `(mask >> i) & 1`
- Set bit `i`: `mask | (1 << i)`
- Toggle bit `i`: `mask ^ (1 << i)`
- Enumerate all non-empty submasks of `mask`: `sub = mask; while sub: ...; sub = (sub - 1) & mask` (total work across all masks is **O(3^n)**).
Classic applications include Traveling Salesperson DP (`dp[mask][i]`) and partitioning into `k` equal-sum subsets.

## Python-Specific Pitfall
Python integers have **arbitrary precision** (infinite leading sign bits for negative numbers in two's complement). Unlike 32-bit C++/Java ints, looping `while n != 0` after right-shifting a negative int can run indefinitely, and `~x` equals `-(x + 1)`. Apply an explicit mask such as `MASK = 0xFFFFFFFF` when emulating 32-bit arithmetic.
