"""Channel routing, two-layer Manhattan (H-V) model: same four algorithms as channel.html.

  python channel.py                         the assignment: TOP = [0,1,6,1,2,3,5], BOT = [6,3,5,4,0,2,4]
  python channel.py --top "1,2,0" --bot "2,0,1"     your own netlist
  python channel.py --n 1000 --seed 1       a random channel with 1000 columns
      [--max-term 4] [--max-span 12] [--fill 0.85] [--time 1] [--out ch]

Prints the comparison table (Algorithm | Tracks | Vias | Doglegs | Runtime (ms) | Note) and writes <out>_routing.csv
and <out>_routing.png for the best routing. In Colab: edit DEFAULTS or run  !python channel.py --n 200

Columns 0..n-1, tracks 1..T (track 1 = bottom). A net is cut into pieces (trunks): one per net (no doglegs) or one per
pair of neighbouring terminal columns (the net may change track at its own terminals). Each piece gets a track.
  A1 constrained left-edge - tracks filled from the top; scan the pieces by left end and take each one that fits and has
                             no unplaced piece that must lie above it (vertical constraint graph, VCG).
  A2 dogleg left-edge      - A1 on the split pieces.
  A3 weighted track filling- same frame, but each track gets the compatible set of free pieces with the largest total
                             weight (weighted interval scheduling); weight = span + VCG chain below + noise; restarts.
  A4 exact search          - branch and bound on the track of every piece, from the lower bound up; proves the minimum.
Lower bound: the maximum column density (nets crossing a column). Every routing is checked by verify().
"""
import argparse
import random
import time

DEFAULTS = dict(n=0, seed=1, max_term=4, max_span=12, fill=0.85, time=1.0, out="ch", top="0,1,6,1,2,3,5", bot="6,3,5,4,0,2,4")


# ---------- input ----------
def generate(n, seed, max_term, max_span, fill):
    """Random netlist with an acyclic VCG: every net gets a random rank, and in a column whose two terminals belong to
    different nets the net with the higher rank is put on top."""
    rnd = random.Random(seed)
    top, bot = [0] * n, [0] * n
    net, free, fails = 0, 2 * n, 0
    while free > 2 * n * (1 - fill) and fails < 200:
        k, s = rnd.randint(2, max_term), rnd.randrange(n)
        e = min(n - 1, s + rnd.randint(1, max_span))
        slots = [(c, row) for c in range(s, e + 1) for row, vec in ((0, top), (1, bot)) if not vec[c]]
        if len(slots) < k:
            fails += 1
            continue
        fails, net = 0, net + 1
        for c, row in rnd.sample(slots, k):
            (bot if row else top)[c] = net
            free -= 1
    rank = [rnd.random() for _ in range(net + 1)]
    for c in range(n):
        if top[c] and bot[c] and rank[top[c]] < rank[bot[c]]:
            top[c], bot[c] = bot[c], top[c]
    return top, bot


def analyse(top, bot):
    """Nets (with >= 2 terminals), their terminal columns, spans and the density of every column."""
    n, cols, count = len(top), {}, {}
    for c in range(n):
        for v in (top[c], bot[c]):
            if v:
                count[v] = count.get(v, 0) + 1
                if not cols.get(v) or cols[v][-1] != c:
                    cols.setdefault(v, []).append(c)
    nets = sorted(v for v in cols if count[v] >= 2)
    span = {v: (cols[v][0], cols[v][-1]) for v in nets}
    diff = [0] * (n + 1)
    for a, b in span.values():
        diff[a] += 1
        diff[b + 1] -= 1
    density, d = [], 0
    for c in range(n):
        d += diff[c]
        density.append(d)
    return dict(n=n, top=top, bot=bot, nets=nets, cols=cols, span=span, density=density, max_density=max(density, default=0))


def pieces(A, split):
    """Trunk pieces [(net, l, r)] and below[u] = pieces that must lie below piece u (from the vertical constraints)."""
    out = []
    for v in A["nets"]:
        cs = A["cols"][v]
        if not split or len(cs) < 3:
            out.append((v, cs[0], cs[-1]))
        else:
            out += [(v, cs[i], cs[i + 1]) for i in range(len(cs) - 1)]
    touch = {}                                                  # (column, net) -> pieces a branch meets there
    for u, (v, l, r) in enumerate(out):
        for c in ((l, r) if split else A["cols"][v]):
            touch.setdefault((c, v), set()).add(u)
    below = [set() for _ in out]
    for c in range(A["n"]):
        a, b = A["top"][c], A["bot"][c]
        if a and b and a != b and a in A["span"] and b in A["span"]:
            for u in touch[c, a]:
                below[u] |= touch[c, b]
    return out, [sorted(s) for s in below]


def heights(P, below):
    """Longest chain of pieces starting at each piece and going down (counted in pieces); None if the VCG has a cycle."""
    h, state = [0] * len(P), [0] * len(P)
    for s in range(len(P)):
        if state[s]:
            continue
        stack, state[s] = [(s, iter(below[s]))], 1
        while stack:
            u, it = stack[-1]
            w = next(it, None)
            if w is None:
                state[u] = 2
                h[u] = 1 + max((h[x] for x in below[u]), default=0)
                stack.pop()
            elif state[w] == 1:
                return None                                     # back edge: cycle
            elif not state[w]:
                state[w] = 1
                stack.append((w, iter(below[w])))
    return h


# ---------- the algorithms ----------
def fits(last, p):
    """Can piece p follow piece `last` on the same track? Pieces of one net may touch at a column."""
    return last is None or p[1] > last[2] or (p[1] == last[2] and p[0] == last[0])


def fill_tracks(P, below, pick):
    """Tracks from the top. A piece is free once every piece that must lie above it is on an earlier track.
    pick(free) returns the pieces that go on this track. Returns tracks (top first) or None (cycle)."""
    above, placed, tracks = [0] * len(P), [False] * len(P), []
    for u in range(len(P)):
        for w in below[u]:
            above[w] += 1
    left = len(P)
    while left:
        free = [u for u in range(len(P)) if not placed[u] and not above[u]]
        if not free:
            return None
        chosen = pick(free)
        for u in chosen:
            placed[u] = True
        for u in chosen:
            for w in below[u]:
                above[w] -= 1
        left -= len(chosen)
        tracks.append(chosen)
    return tracks


def left_edge_pick(P):
    def pick(free):
        out, last = [], None
        for u in sorted(free, key=lambda u: (P[u][1], P[u][2])):
            if fits(last, P[u]):
                out.append(u)
                last = P[u]
        return out
    return pick


def weighted_pick(P, weight):
    """Weighted interval scheduling: the compatible set of free pieces with the largest total weight (dynamic programming)."""
    def pick(free):
        a = sorted(free, key=lambda u: (P[u][2], P[u][1]))
        best, take, prev = [0.0] * (len(a) + 1), [False] * (len(a) + 1), [-1] * len(a)
        for i, u in enumerate(a):
            j = i - 1
            while j >= 0 and not fits(P[a[j]], P[u]):
                j -= 1
            prev[i] = j
            w = weight(u) + best[j + 1]
            if w > best[i]:
                best[i + 1], take[i + 1] = w, True
            else:
                best[i + 1] = best[i]
        out, i = [], len(a)
        while i > 0:
            if take[i]:
                out.append(a[i - 1])
                i = prev[i - 1] + 1
            else:
                i -= 1
        return out
    return pick


def exact(P, below, h, lb, ub, limit):
    """Fewest tracks below ub, by branch and bound over the track of every piece (track 1 = bottom).
    Returns (tracks or None, proven)."""
    k = len(P)
    order = sorted(range(k), key=lambda u: (-h[u], P[u][1]))
    above = [[] for _ in range(k)]
    for u in range(k):
        for w in below[u]:
            above[w].append(u)
    up = [0] * k                                                # longest chain of pieces above u, u included

    def depth(u):
        if not up[u]:
            up[u] = 1 + max((depth(w) for w in above[u]), default=0)
        return up[u]

    for u in range(k):
        depth(u)
    nodes = [0]
    for T in range(lb, ub):
        tr, occ = [0] * k, [[] for _ in range(T + 1)]

        def dfs(i):
            if i == k:
                return True
            nodes[0] += 1
            if nodes[0] > limit:
                raise TimeoutError
            u = order[i]
            lo = max([h[u]] + [tr[w] + 1 for w in below[u] if tr[w]])
            hi = min([T - up[u] + 1] + [tr[w] - 1 for w in above[u] if tr[w]])
            for t in range(lo, hi + 1):
                if any(P[x][0] != P[u][0] and P[x][1] <= P[u][2] and P[u][1] <= P[x][2] for x in occ[t]):
                    continue
                tr[u] = t
                occ[t].append(u)
                if dfs(i + 1):
                    return True
                occ[t].pop()
                tr[u] = 0
            return False

        try:
            if dfs(0):
                return [occ[t] for t in range(T, 0, -1)], True
        except TimeoutError:
            return None, False
        except RecursionError:
            return None, False
    return None, True


# ---------- wires, check, output ----------
def wires(A, P, tracks):
    """Trunks [(net, l, r, track)] and branches [(net, column, low, high, via tracks)] of a routing; rows 0 and T+1 are
    the bottom and top terminals."""
    T = len(tracks)
    tr = {u: T - i for i, ids in enumerate(tracks) for u in ids}
    trunks = [(v, l, r, tr[u]) for u, (v, l, r) in enumerate(P)]
    at = {}
    for v, l, r, t in trunks:
        for c in A["cols"][v]:
            if l <= c <= r:
                at.setdefault((c, v), set()).add(t)
    branches, vias, doglegs = [], 0, 0
    for v in A["nets"]:
        for c in A["cols"][v]:
            ts = sorted(at.get((c, v), ()))
            pts = ts + ([T + 1] if A["top"][c] == v else []) + ([0] if A["bot"][c] == v else [])
            if len(pts) > 1:
                branches.append((v, c, min(pts), max(pts), ts))
                vias += len(ts)
                doglegs += len(ts) > 1
    return dict(T=T, trunks=trunks, branches=branches, vias=vias, doglegs=doglegs)


def verify(A, W):
    """Independent check: wires of different nets never share a point on the same layer, every terminal is reached."""
    T, H, V = W["T"], {}, {}
    for v, l, r, t in W["trunks"]:
        assert 1 <= t <= T
        for c in range(l, r + 1):
            assert H.setdefault((t, c), v) == v, f"nets {v} and {H[t, c]} overlap on track {t}, column {c + 1}"
    for v, c, lo, hi, _ in W["branches"]:
        for t in range(lo, hi + 1):
            assert V.setdefault((t, c), v) == v, f"nets {v} and {V[t, c]} overlap in column {c + 1}"
    for c in range(A["n"]):
        for v, row in ((A["top"][c], T + 1), (A["bot"][c], 0)):
            if v in A["span"]:
                assert V.get((row, c)) == v, f"terminal of net {v} in column {c + 1} is not connected"


def draw(A, W, path):
    from PIL import Image, ImageDraw, ImageFont
    n, T = A["n"], W["T"]
    cw = max(2, min(80, 1600 // n))
    rh = max(6, min(60, cw))
    lab = cw >= 30
    L, top = (110 if lab else 6), (60 if lab else 6)
    img = Image.new("RGB", (L + n * cw + 10, top + (T + 1) * rh + (50 if lab else 6)), "white")
    d = ImageDraw.Draw(img)
    try:
        f, fb = ImageFont.truetype("arial.ttf", 16), ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        f = fb = ImageFont.load_default()
    x = lambda c: L + c * cw + cw // 2
    y = lambda t: top + (T + 1 - t) * rh
    pal = [(192, 57, 43), (36, 113, 163), (30, 132, 73), (125, 60, 152), (211, 84, 0), (183, 149, 11), (22, 160, 133), (194, 24, 91)]
    col = lambda v: pal[(v - 1) % len(pal)]
    lw = max(1, min(7, cw // 10))
    for t in range(1, T + 1):
        d.line([(L - 4, y(t)), (img.width - 4, y(t))], fill=(220, 220, 220))
        if lab:
            d.text((10, y(t) - 9), f"Track {t}", fill=(100, 100, 100), font=f)
    for t in (0, T + 1):
        d.line([(L - 4, y(t)), (img.width - 4, y(t))], fill=(20, 33, 61), width=3)
    for v, c, lo, hi, _ in W["branches"]:
        d.line([(x(c), y(lo)), (x(c), y(hi))], fill=col(v), width=max(1, lw - 2))
    for v, l, r, t in W["trunks"]:
        d.line([(x(l), y(t)), (x(r), y(t))], fill=col(v), width=lw)
    s = max(1, min(8, cw // 8))
    for v, c, lo, hi, ts in W["branches"]:
        for t in ts:
            d.rectangle([x(c) - s, y(t) - s, x(c) + s, y(t) + s], fill="black")
    if lab:
        for c in range(n):
            for v, t, dy in ((A["top"][c], T + 1, -38), (A["bot"][c], 0, 14)):
                d.ellipse([x(c) - 7, y(t) - 7, x(c) + 7, y(t) + 7], fill="white", outline=(20, 33, 61), width=3)
                d.text((x(c) - 6, y(t) + dy), str(v), fill=col(v) if v else (150, 150, 150), font=fb)
        d.text((10, y(T + 1) - 10), "TOP", fill=(20, 33, 61), font=fb)
        d.text((10, y(0) - 10), "BOT", fill=(20, 33, 61), font=fb)
    img.save(path)


def solve(top, bot, budget, seed):
    """Runs A1-A4. Returns (analysis, rows); row = (name, seconds, wires or None, note)."""
    A = analyse(top, bot)
    P0, B0 = pieces(A, False)
    P1, B1 = pieces(A, True)
    h0, h1 = heights(P0, B0), heights(P1, B1)
    rows = []

    def add(name, t, P, tracks, note):
        W = None
        if tracks is not None:
            W = wires(A, P, tracks)
            verify(A, W)
            W["P"], W["tracks"] = P, tracks
        rows.append((name, time.time() - t, W, note))
        return W

    t = time.time()
    add("A1 Constrained left-edge", t, P0, fill_tracks(P0, B0, left_edge_pick(P0)) if h0 else None,
        "no doglegs" if h0 else "VCG has a cycle: needs doglegs")
    t = time.time()
    add("A2 Dogleg left-edge", t, P1, fill_tracks(P1, B1, left_edge_pick(P1)) if h1 else None,
        "nets split at their terminals" if h1 else "cycle even after splitting: needs extra columns")
    best = min((r[2] for r in rows if r[2]), key=lambda W: (W["T"], W["vias"]), default=None)
    t, rnd, tries = time.time(), random.Random(seed), 0
    found = None
    while time.time() - t < budget and (h0 or h1):
        tries += 1
        dog = not h0 or (h1 is not None and rnd.random() < 0.5)
        P, B, h = (P1, B1, h1) if dog else (P0, B0, h0)
        a, b, noise, n = rnd.random() * 2, 0.5 + rnd.random() * 4, rnd.random() * 2, A["n"] or 1
        tracks = fill_tracks(P, B, weighted_pick(P, lambda u: 1 + a * (P[u][2] - P[u][1] + 1) / n * 10 + b * h[u] + noise * rnd.random()))
        if tracks and (best is None or len(tracks) < best["T"]):
            best = wires(A, P, tracks)
            found = (P, tracks, "doglegs at terminals" if best["doglegs"] else "no doglegs")
    if found:
        add(f"A3 Weighted track filling, {tries} tries", t, *found)
    else:
        rows.append((f"A3 Weighted track filling, {tries} tries", time.time() - t, best, "no restart beat A1/A2" if best else "no routing found"))
    t, ub, a4, proven = time.time(), min((r[2]["T"] for r in rows if r[2]), default=10 ** 9), None, True
    for P, B, h, tag in ((P0, B0, h0, "no doglegs"), (P1, B1, h1, "pieces may change track at a terminal")):
        if h is None:
            continue
        tracks, ok = exact(P, B, h, max(A["max_density"], max(h, default=0)), ub, 2_000_000 if A["n"] <= 200 else 200_000)
        proven = proven and ok
        if tracks:
            a4, ub = (P, tracks, tag + ", optimal for this model"), len(tracks)
    if a4:
        add("A4 Exact search", t, *a4)
    else:
        rows.append(("A4 Exact search", time.time() - t, None, "node limit reached" if not proven else
                     "proved: nothing better than A1-A3 exists" if ub < 10 ** 9 else "no routing in this model"))
    return A, rows


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_known_args()[0]
    if a.n:
        top, bot = generate(a.n, a.seed, a.max_term, a.max_span, a.fill)
        print(f"Random channel: {a.n} columns, seed {a.seed}")
    else:
        top, bot = [int(v) for v in a.top.replace(" ", "").split(",")], [int(v) for v in a.bot.replace(" ", "").split(",")]
        assert len(top) == len(bot), "TOP and BOT need the same number of columns"
        print(f"TOP = {top}\nBOT = {bot}")
    A, rows = solve(top, bot, a.time, a.seed)
    print(f"{A['n']} columns, {len(A['nets'])} nets, max density {A['max_density']} (lower bound on the number of tracks)")
    print(f"{'Algorithm':40} {'Tracks':>6} {'Vias':>7} {'Doglegs':>7} {'Runtime (ms)':>12}  Note")
    for name, sec, W, note in rows:
        if W:
            print(f"{name:40} {W['T']:6d} {W['vias']:7d} {W['doglegs']:7d} {sec * 1000:12.1f}  {note}")
        else:
            print(f"{name:40} {'-':>6} {'-':>7} {'-':>7} {sec * 1000:12.1f}  {note}")
    ok = [r for r in rows if r[2] and "P" in r[2]]
    if not ok:
        print("No routing found: the vertical constraints form a cycle even with doglegs at terminals.")
        return
    name, _, W, _ = min(ok, key=lambda r: (r[2]["T"], r[2]["vias"]))
    verdict = "equal to the density bound: optimal" if W["T"] == A["max_density"] else \
        "A4 proved it optimal for these piece models" if any(r[0].startswith("A4") and (r[2] or r[3].startswith("proved")) for r in rows) else "not proven optimal"
    print(f"Best: {W['T']} tracks, {W['vias']} vias ({name.split(',')[0]}); {verdict}. Verified: no shared wire point per layer, every terminal reached.")
    if A["n"] <= 60:
        for i, ids in enumerate(W["tracks"]):
            print(f"  Track {W['T'] - i}: " + ", ".join(f"net {W['P'][u][0]} (cols {W['P'][u][1] + 1}-{W['P'][u][2] + 1})" for u in sorted(ids, key=lambda u: W['P'][u][1])))
    with open(a.out + "_routing.csv", "w") as f:
        f.write("net,from_col,to_col,track\n")
        for v, l, r, t in sorted(W["trunks"]):
            f.write(f"{v},{l + 1},{r + 1},{t}\n")
    draw(A, W, a.out + "_routing.png")
    print(f"Wrote {a.out}_routing.csv and {a.out}_routing.png")


if __name__ == "__main__":
    main()
