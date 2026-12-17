"""Futoshiki solver: bitmask domains with inequality bound pruning.

Input is a batch: T cases, each N K, then N*N givens (0 = blank), then
K constraints r1 c1 r2 c2 meaning cell (r1,c1) < cell (r2,c2).
Each cell holds a bitmask of candidate values. Longest inequality chains
bound every domain before search; propagation clears assigned values from
row/column peers and trims inequality endpoints, and branching always
takes the smallest remaining domain (MRV). Solutions are unique.
"""

import os
import sys

sys.setrecursionlimit(10000)


def chain_lengths(size, adjacency):
    """Longest path ending at each node of a DAG (memoised DFS)."""
    memo = {}

    def depth(node):
        if node not in memo:
            memo[node] = 0
            memo[node] = max(
                (depth(nxt) + 1 for nxt in adjacency[node]), default=0
            )
        return memo[node]

    return [depth(i) for i in range(size)]


def initial_domains(n, grid, cons):
    cells = n * n
    smaller = [[] for _ in range(cells)]   # must hold a smaller value
    bigger = [[] for _ in range(cells)]    # must hold a bigger value
    for a, b in cons:
        smaller[b].append(a)
        bigger[a].append(b)
    below = chain_lengths(cells, smaller)
    above = chain_lengths(cells, bigger)
    full = (1 << n) - 1
    domains = []
    for i in range(cells):
        # at least `below[i]` distinct smaller values must fit under it,
        # and at least `above[i]` distinct bigger values above it
        allowed = 0
        for v in range(below[i], n - above[i]):
            allowed |= 1 << v
        domains.append(full & allowed)
    for i, v in enumerate(grid):
        if v:
            # givens still respect the chain bounds computed above
            domains[i] &= 1 << (v - 1)
    return domains


def peer_table(n):
    peers = []
    for r in range(n):
        for c in range(n):
            row = [r * n + k for k in range(n) if k != c]
            col = [k * n + c for k in range(n) if k != r]
            peers.append(row + col)
    return peers


def propagate(domains, peers, cons):
    """Prune to a fixpoint; return None on contradiction."""
    changed = True
    while changed:
        changed = False
        for i, d in enumerate(domains):
            if d == 0:
                return None
            if d & (d - 1):
                continue
            for p in peers[i]:
                if domains[p] & d:
                    if domains[p] == d:
                        return None
                    domains[p] &= ~d
                    changed = True
        for a, b in cons:
            # a < b: a keeps values below max(b), b keeps values above min(a)
            max_b = domains[b].bit_length() - 1
            min_a = (domains[a] & -domains[a]).bit_length() - 1
            trimmed_a = domains[a] & ((1 << max_b) - 1)
            trimmed_b = domains[b] & ~((1 << (min_a + 1)) - 1)
            if trimmed_a != domains[a]:
                if trimmed_a == 0:
                    return None
                domains[a] = trimmed_a
                changed = True
            if trimmed_b != domains[b]:
                if trimmed_b == 0:
                    return None
                domains[b] = trimmed_b
                changed = True
    return domains


def search(domains, peers, cons):
    domains = propagate(domains, peers, cons)
    if domains is None:
        return None
    pick, fewest = -1, 99
    for i, d in enumerate(domains):
        count = d.bit_count()
        if 1 < count < fewest:
            pick, fewest = i, count
    if pick < 0:
        return domains
    remaining = domains[pick]
    while remaining:
        bit = remaining & -remaining
        remaining ^= bit
        child = domains[:]
        child[pick] = bit
        solved = search(child, peers, cons)
        if solved is not None:
            return solved
    return None


def solve_one(n, grid, cons):
    domains = initial_domains(n, grid, cons)
    solved = search(domains, peer_table(n), cons)
    return [d.bit_length() for d in solved]


def read_batch():
    ident = (sys.argv[1] if len(sys.argv) > 1 else "").removesuffix(".in")
    if ident and os.path.exists(f"/input/{ident}.in"):
        return ident, open(f"/input/{ident}.in", "rb").read()
    return ident, sys.stdin.buffer.read()


def main() -> None:
    ident, data = read_batch()
    nums = list(map(int, data.split()))
    if not nums:
        return
    pos = 1
    lines = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(lines) + "\n"
    if ident:
        os.makedirs("/output", exist_ok=True)
        with open(f"/output/{ident}.out", "w") as fh:
            fh.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
