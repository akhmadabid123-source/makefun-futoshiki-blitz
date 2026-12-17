"""Futoshiki solver: bitmask domains, inequality bound propagation, MRV.

Reads a batch from /input/<id>.in, writes solved grids to /output/<id>.out.
Each cell keeps a domain bitmask; row/column peers lose assigned values,
inequalities prune by longest-chain bounds (a cell that must sit below k
others cannot exceed N-k, and vice versa), propagated to a fixpoint.
Search picks the smallest domain > 1 (MRV). Unique solution guaranteed.
"""

import os
import sys
sys.setrecursionlimit(10000)


def solve_one(n, grid, cons):
    full = (1 << n) - 1
    dom = [full] * (n * n)
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
    # longest chain below/above each cell in the inequality DAG
    less = [[] for _ in range(n * n)]   # cells that must be smaller
    greater = [[] for _ in range(n * n)]
    for a, b in cons:
        less[b].append(a)
        greater[a].append(b)
    memo = {}

    def chain(i, adj):
        if i in memo:
            return memo[i]
        memo[i] = 0
        best = 0
        for j in adj[i]:
            best = max(best, chain(j, adj) + 1)
        memo[i] = best
        return best

    for i in range(n * n):
        lo = chain(i, less)          # values <= lo impossible
        memo.clear()
        hi = n - 1 - chain(i, greater)
        memo.clear()
        mask = 0
        for v in range(lo, hi + 1):
            mask |= 1 << v
        dom[i] &= mask
    peers = []
    for r in range(n):
        for c in range(n):
            i = r * n + c
            peers.append([r * n + k for k in range(n) if k != c] +
                         [k * n + c for k in range(n) if k != r])

    def propagate(dom):
        changed = True
        while changed:
            changed = False
            for i in range(n * n):
                d = dom[i]
                if d == 0:
                    return None
                if d & (d - 1) == 0:  # assigned: clear from peers
                    for p in peers[i]:
                        if dom[p] & d:
                            if dom[p] == d:
                                return None
                            dom[p] &= ~d
                            changed = True
            for a, b in cons:
                # a < b: a loses values >= max(b), b loses values <= min(a)
                maxb = dom[b].bit_length() - 1
                mina = (dom[a] & -dom[a]).bit_length() - 1
                na = dom[a] & ((1 << maxb) - 1)
                nb = dom[b] & ~((1 << (mina + 1)) - 1)
                if na != dom[a]:
                    if na == 0:
                        return None
                    dom[a] = na
                    changed = True
                if nb != dom[b]:
                    if nb == 0:
                        return None
                    dom[b] = nb
                    changed = True
        return dom

    def search(dom):
        dom = propagate(dom)
        if dom is None:
            return None
        pick, best = -1, 99
        for i, d in enumerate(dom):
            cnt = bin(d).count("1")
            if 1 < cnt < best:
                pick, best = i, cnt
        if pick < 0:
            return dom
        d = dom[pick]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[pick] = bit
            got = search(child)
            if got is not None:
                return got
        return None

    sol = search(dom)
    return [d.bit_length() for d in sol]


def main() -> None:
    ident = (sys.argv[1] if len(sys.argv) > 1 else "").removesuffix(".in")
    if ident and os.path.exists(f"/input/{ident}.in"):
        data = open(f"/input/{ident}.in", "rb").read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    t, i, out = nums[0], 1, []
    for _ in range(t):
        n, k = nums[i], nums[i + 1]
        i += 2
        grid = nums[i:i + n * n]
        i += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[i:i + 4]
            i += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            out.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out) + "\n"
    if ident:
        os.makedirs("/output", exist_ok=True)
        with open(f"/output/{ident}.out", "w") as fh:
            fh.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
