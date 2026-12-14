import os

def solve_graph(n, adj_list):
    adj = tuple(adj_list)
    bc = int.bit_count
    bl = int.bit_length

    def components(avail):
        comps = []
        rest = avail
        while rest:
            b = rest & -rest
            rest ^= b
            stack = [bl(b) - 1]
            comp = b
            while stack:
                v = stack.pop()
                nbrs = adj[v] & rest
                if not nbrs:
                    continue
                rest &= ~nbrs
                comp |= nbrs
                while nbrs:
                    bb = nbrs & -nbrs
                    nbrs ^= bb
                    stack.append(bl(bb) - 1)
            comps.append(comp)
        return comps

    def reduce_and_scan(avail):
        taken = 0
        while avail:
            m = avail
            max_v = -1
            max_d = -1
            leaf = -1
            tri = -1
            isolates = 0
            while m:
                b = m & -m
                m ^= b
                v = bl(b) - 1
                nbrs = adj[v] & avail
                d = bc(nbrs)
                if d == 0:
                    isolates |= b
                elif d == 1:
                    if leaf < 0:
                        leaf = v
                else:
                    if d > max_d:
                        max_d = d
                        max_v = v
                    if d == 2 and tri < 0:
                        b1 = nbrs & -nbrs
                        wbit = nbrs ^ b1
                        if adj[bl(b1) - 1] & wbit:
                            tri = v
            if isolates:
                taken += bc(isolates)
                avail &= ~isolates
                continue
            if leaf >= 0:
                avail &= ~((1 << leaf) | (adj[leaf] & avail))
                taken += 1
                continue
            if tri >= 0:
                # Neighbours form an edge, so some maximum independent set contains tri.
                avail &= ~((1 << tri) | adj[tri])
                taken += 1
                continue
            return taken, avail, max_v, max_d
        return taken, 0, -1, 0

    def clique_ub(avail):
        items = []
        m = avail
        while m:
            b = m & -m
            m ^= b
            v = bl(b) - 1
            items.append((bc(adj[v] & avail), v))
        items.sort(reverse=True)
        cliques = []
        for _d, v in items:
            vb = 1 << v
            av = adj[v]
            placed = False
            for i, c in enumerate(cliques):
                if av & c == c:
                    cliques[i] = c | vb
                    placed = True
                    break
            if not placed:
                cliques.append(vb)
        return len(cliques)

    def greedy(avail):
        # Min-degree construction, several tie breaks. Valid independent sets only.
        best = 0
        for salt in (0, 17, 3, 29):
            taken = 0
            rest = avail
            while rest:
                m = rest
                pick = -1
                best_key = 1 << 30
                while m:
                    b = m & -m
                    m ^= b
                    v = bl(b) - 1
                    d = bc(adj[v] & rest)
                    key = d * n + ((v + salt) % n)
                    if key < best_key:
                        best_key = key
                        pick = v
                        if d == 0:
                            break
                bit = 1 << pick
                rest &= ~bit & ~adj[pick]
                taken += 1
            if taken > best:
                best = taken
        return best

    def bipartite_mis(avail):
        color = [-1] * n
        left = []
        m = avail
        while m:
            b = m & -m
            m ^= b
            start = bl(b) - 1
            if color[start] != -1:
                continue
            color[start] = 0
            left.append(start)
            stack = [start]
            while stack:
                v = stack.pop()
                c = color[v] ^ 1
                nbrs = adj[v] & avail
                while nbrs:
                    bb = nbrs & -nbrs
                    nbrs ^= bb
                    u = bl(bb) - 1
                    cu = color[u]
                    if cu < 0:
                        color[u] = c
                        if c == 0:
                            left.append(u)
                        stack.append(u)
                    elif cu != c:
                        return None
        match_to = [-1] * n
        seen = [0] * n
        stamp = 0

        def dfs(v):
            nbrs = adj[v] & avail
            while nbrs:
                bb = nbrs & -nbrs
                nbrs ^= bb
                u = bl(bb) - 1
                if seen[u] == stamp:
                    continue
                seen[u] = stamp
                w = match_to[u]
                if w < 0 or dfs(w):
                    match_to[u] = v
                    return True
            return False

        matching = 0
        for v in left:
            stamp += 1
            if dfs(v):
                matching += 1
        return bc(avail) - matching

    def mis(avail):
        taken, avail, _max_v, max_d = reduce_and_scan(avail)
        if avail == 0:
            return taken
        comps = components(avail)
        if len(comps) > 1:
            total = taken
            for c in comps:
                total += mis(c)
            return total
        if max_d <= 2:
            return taken + (bc(avail) >> 1)
        bip = bipartite_mis(avail)
        if bip is not None:
            return taken + bip
        best = greedy(avail)
        ub0 = clique_ub(avail)
        if best >= ub0:
            return taken + best

        def search(P, size, adj=adj, bc=bc, bl=bl, n=n, components=components):
            nonlocal best
            while True:
                if size > best:
                    best = size
                if P == 0 or size + bc(P) <= best:
                    return
                m = P
                leaf = -1
                tri = -1
                iso = 0
                min_d = 99
                max_d = -1
                while m:
                    b = m & -m
                    m ^= b
                    v = bl(b) - 1
                    nbrs = adj[v] & P
                    d = bc(nbrs)
                    if d < min_d:
                        min_d = d
                    if d > max_d:
                        max_d = d
                    if d == 0:
                        iso |= b
                    elif d == 1:
                        if leaf < 0:
                            leaf = v
                    elif d == 2 and tri < 0:
                        b1 = nbrs & -nbrs
                        if adj[bl(b1) - 1] & (nbrs ^ b1):
                            tri = v
                if iso:
                    size += bc(iso)
                    P &= ~iso
                    continue
                if leaf >= 0:
                    P &= ~((1 << leaf) | adj[leaf])
                    size += 1
                    continue
                if tri >= 0:
                    P &= ~((1 << tri) | adj[tri])
                    size += 1
                    continue
                break
            if max_d <= 2:
                val = size
                for c in components(P):
                    val += bc(c) >> 1
                if val > best:
                    best = val
                return
            # Clique cover of P is a proper colouring of the complement.
            # Sorting by that colour makes colour(v) an upper bound on the
            # independent-set size of v plus the vertices still to exclude.
            packed = []
            colmask = []
            kmask = 0
            m = P
            while m:
                b = m & -m
                m ^= b
                v = bl(b) - 1
                av = adj[v]
                c = 0
                while c < kmask and (av & colmask[c]) != colmask[c]:
                    c += 1
                if c == kmask:
                    colmask.append(b)
                    kmask += 1
                else:
                    colmask[c] |= b
                packed.append((c + 1) * n + v)
            if size + len(colmask) <= best:
                return
            packed.sort()
            prefs = [0]
            for key in packed:
                prefs.append(prefs[-1] | (1 << (key % n)))
            i = len(packed) - 1
            while i >= 0:
                key = packed[i]
                c = key // n
                if size + c <= best:
                    return
                newP = prefs[i] & ~adj[key % n]
                if newP == 0:
                    if size + 1 > best:
                        best = size + 1
                else:
                    search(newP, size + 1)
                i -= 1

        search(avail, 0)
        return taken + best

    if n <= 0:
        return 0
    return n - mis((1 << n) - 1)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        tokens = fh.read().split()
    it = iter(tokens)
    t = int(next(it))
    answers = []
    for _ in range(t):
        n = int(next(it))
        m = int(next(it))
        adj = [0] * n
        for _e in range(m):
            u = int(next(it))
            v = int(next(it))
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        for i in range(n):
            adj[i] &= ~(1 << i)
        answers.append(str(solve_graph(n, adj)))
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
