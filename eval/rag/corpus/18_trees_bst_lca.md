# Binary Trees, BSTs, and Lowest Common Ancestor

## Traversals and Recursion Patterns
- **Depth-first traversals**: Preorder (root-left-right), inorder (left-root-right — yields **sorted order** for a valid BST), and postorder (left-right-root — ideal for computing subtree aggregates like height or diameter).
- **Morris Traversal**: Temporarily threads rightmost predecessor pointers to achieve **O(n)** time and **O(1)** auxiliary space (must restore links before returning).
- **Level-order traversal (BFS)**: Uses a FIFO queue, processing `len(queue)` nodes per level snapshot.

## Binary Search Tree (BST) Validation Pitfall
Checking only `node.left.val < node.val < node.right.val` is **incorrect** because a deep descendant can still violate an ancestor's bound! Pass explicit open range bounds `(lo, hi)` down the recursion (or verify strictly increasing inorder values). Balanced BSTs (AVL, Red-Black) guarantee **O(log n)** search, insert, and delete; unbalanced BSTs degenerate to **O(n)** linked lists.

## Lowest Common Ancestor (LCA)
- **General binary tree**: Postorder recursion returns `node` if it matches `p` or `q`, else propagates the non-null child; if both left and right return non-null, current `node` is the LCA (**O(n)** time).
- **BST**: Walk down from root in **O(h)** time until `p` and `q` split across `node.val`.
- **Static tree with many queries**: Preprocess `up[node][j]` (2^j-th ancestor) via **binary lifting** in **O(n log n)** time to answer each LCA query in **O(log n)**.
