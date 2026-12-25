# Tries (Prefix Trees) and String Prefix Search

## Structure and Operations
A trie is a rooted k-ary tree where each edge represents a character and each node stores a children map (or fixed 26-slot array for lowercase ASCII) plus an `is_end` boolean flag.
- **Insert / Exact Search / Prefix Check (`startsWith`)**: **O(L)** time where `L` is word length, independent of the total number of stored words `N`.
- **Space**: Worst-case **O(total characters)**, though shared prefixes compress storage compared to storing duplicate full strings.

## High-Value Interview Patterns
- **Autocomplete and Dictionary Filtering**: Traverse to the prefix node in `O(P)`, then DFS only within that subtree instead of scanning every word in the dictionary.
- **Word Search II (Grid + Backtracking)**: Build a trie from the target word list and prune DFS branches immediately when the current cell character is absent from `node.children`; remove matched leaf nodes lazily to prevent duplicate work.
- **Bitwise Binary Trie (Maximum XOR Pair)**: Insert integers from MSB to LSB into a 2-child trie (`0` and `1`), greedily choosing the opposite bit at each level to maximize XOR in **O(n * B)** time where `B` is bit width.
- **Wildcard Search (`.` matching any character)**: Branch across all children on `.` while matching exact edges otherwise.

## Trade-Offs vs Hash Sets and Radix Trees
Hash sets support faster constant-factor exact lookups but cannot answer arbitrary prefix queries (`startsWith`) efficiently without enumerating all prefixes. A **compressed trie (radix / Patricia tree)** merges chains of single-child nodes to reduce pointer overhead and improve cache locality.
