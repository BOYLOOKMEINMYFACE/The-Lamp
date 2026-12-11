#!/usr/bin/env python3
"""
songlamp.py - a Python port of callingFormFind.gh

Bird-song peak CSVs  ->  inflated lamp form  ->  unrolled strips with glue tabs
->  nested cut sheets written as SVG files.

    python songlamp.py peaks_song1.csv peaks_song2.csv -o cutfiles
    python songlamp.py path/to/folder -o cutfiles          # every peaks_*.csv in it
    python songlamp.py folder --song 0 --pieces 2 --sheet 24 18
    python songlamp.py                                       # asks which CSV folder to use

Each CSV needs the columns time_s, frequency_hz, intensity_db (as in the file's
Python component). Needs only numpy.

Output folder:
    sheet_01.svg, sheet_02.svg, ...   one cut sheet each (red = cut, blue dashed = score)
    all_sheets.svg                    every sheet side by side
    lamp.obj                          the inflated lamp mesh (optional, --obj)
"""
import argparse, csv, glob, math, os, sys
import numpy as np

# Defaults = the slider values saved in the .gh file, except pieces (see --pieces)
DEFAULTS = dict(
    song=-1, max_gap=1.0, fit_each=False, y_len=15.0, z_len=5.0, r_min=1.5, r_max=5.0, spacing=30.0,
    radius=6.0, height=60.0, margin=2.0, u_mult=5, v_count=23, place_col=0,
    load=5.1, spring_strength=0.1266, spring_mult=1.0, rim_strength=1e6, song_strength=10000.0,
    pieces=3, slit_thickness=0.449, slit_width=0.716, tab_sides="all",
    sheet_w=24.0, sheet_h=18.0, sheet_gap=0.191, rotations=70,
    max_iter=50000, threshold=1e-6,
)

FREQ_LO, FREQ_HI = 2500.0, 8000.0
DB_LO, DB_HI = -30.0, 0.0


def clamp01(v):
    return max(0.0, min(1.0, v))


# ---------------------------------------------------------------- 1. data
def read_csv(path):
    with open(path, newline="") as fh:
        rows = []
        for r in csv.DictReader(fh):
            try:
                rows.append((float(r["time_s"]), float(r["frequency_hz"]), float(r["intensity_db"])))
            except (KeyError, ValueError, TypeError):
                continue
    if not rows:
        raise ValueError(f"{path}: no rows with time_s, frequency_hz, intensity_db")
    name = os.path.basename(path)
    name = name[6:-4] if name.startswith("peaks_") else os.path.splitext(name)[0]
    return name, sorted(rows)


def collect_files(inputs):
    files = []
    for item in inputs:
        if os.path.isdir(item):
            found = sorted(glob.glob(os.path.join(item, "peaks_*.csv"))) or sorted(glob.glob(os.path.join(item, "*.csv")))
            files += found
        else:
            files.append(item)
    if not files:
        sys.exit("No CSV files found.")
    return sorted(files)


def choose_folder():
    """Ask which folder of CSVs to use; lists folders under the script's directory that hold CSVs."""
    here = os.path.dirname(os.path.abspath(__file__))
    options = sorted({os.path.dirname(f) for f in glob.glob(os.path.join(here, "**", "*.csv"), recursive=True)})
    if options:
        print("Folders with CSV files:")
        for i, d in enumerate(options, 1):
            n = len(glob.glob(os.path.join(d, "*.csv")))
            print(f"  [{i}] {os.path.relpath(d, here)}  ({n} csv)")
    while True:
        ans = input("Pick a number or type a folder path: ").strip().strip("'\"")
        if not ans:
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return options[int(ans) - 1]
        path = os.path.expanduser(ans)
        if not os.path.isabs(path) and not os.path.isdir(path):
            path = os.path.join(here, path)
        if os.path.isdir(path):
            return path
        print(f"  Not a folder: {ans}")


# ---------------------------------------------------------------- 2. songs -> points
def song_points(songs, p):
    """Line-for-line port of the file's first Python component."""
    x_len = p["height"] - p["margin"]                      # Subtraction: Height - 2
    chosen = range(len(songs)) if p["song"] < 0 else [int(p["song"]) % len(songs)]
    built = []
    for idx in chosen:
        name, rows = songs[idx]
        timeline, t_now, t_prev = [], 0.0, rows[0][0]
        for ti, fi, di in rows:
            dt = ti - t_prev
            if p["max_gap"] > 0:
                dt = min(dt, p["max_gap"])
            t_now += dt
            t_prev = ti
            timeline.append((t_now, fi, di))
        built.append((idx, name, timeline))
    longest = max(b[2][-1][0] for b in built)
    out = []
    for slot, (idx, name, tl) in enumerate(built):
        y_off = slot * (p["y_len"] + p["spacing"])
        dur = tl[-1][0] if p["fit_each"] else longest
        k = x_len / dur if dur > 0 else 0.0
        pts = []
        for t, fi, di in tl:
            n = clamp01((di - DB_LO) / (DB_HI - DB_LO))
            pts.append((n * p["z_len"], clamp01((fi - FREQ_LO) / (FREQ_HI - FREQ_LO)) * p["y_len"] + y_off, t * k))
        pts = np.array(pts)
        out.append(dict(idx=idx, name=name, pts=pts,
                        info="%d: %s (%d peaks, %.1f s, %.0f long)" % (idx, name, len(tl), tl[-1][0], pts[-1, 2])))
    return out


def fit_line_start(pts):
    """Fit Line: least-squares line through the points; its low-Z end."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    v = vt[0] if vt[0][2] >= 0 else -vt[0]
    return c + v * ((pts - c) @ v).min()


# ---------------------------------------------------------------- 3. base mesh
def cylinder(p, U):
    V, O = p["v_count"], np.array([-50.0, -50.0, 0.0])
    verts = []
    for r in range(V + 1):
        for c in range(U):
            a = 2 * math.pi * c / U
            verts.append(O + [p["radius"] * math.cos(a), p["radius"] * math.sin(a), p["height"] * r / V])
    faces = [[r * U + c, r * U + (c + 1) % U, (r + 1) * U + (c + 1) % U, (r + 1) * U + c]
             for r in range(V) for c in range(U)]
    return np.array(verts), np.array(faces), V


def vertex_normals(X, faces):
    n = np.cross(X[faces[:, 2]] - X[faces[:, 0]], X[faces[:, 3]] - X[faces[:, 1]])
    N = np.zeros_like(X)
    for k in range(4):
        np.add.at(N, faces[:, k], n)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


# ---------------------------------------------------------------- 4. Kangaroo goals + solver
def inflate(songs, p, log=print):
    sp = song_points(songs, p)
    for s in sp:
        log("  " + s["info"])
    U = max(3, round(len(sp) * p["u_mult"]))
    X0, faces, V = cylinder(p, U)
    N0 = vertex_normals(X0, faces)
    nV = len(X0)
    rim = np.zeros(nV, bool)
    rim[:U] = True
    rim[V * U:] = True

    # anchors: rim vertices stay put, then each song point pulls its closest vertex
    a_idx, a_to, a_w = list(np.where(rim)[0]), list(X0[rim]), [p["rim_strength"]] * int(rim.sum())
    col = int(round(p["place_col"])) % U
    O, Xa = X0[col], N0[col]
    Ya = np.cross([0, 0, 1.0], Xa)
    Ya /= np.linalg.norm(Ya)
    Za = np.cross(Xa, Ya)
    oriented = []
    for s in sp:                                  # Orient: fit-line start -> plane on the rim vertex
        d = s["pts"] - fit_line_start(s["pts"])
        q = O + np.outer(d[:, 0], Xa) + np.outer(d[:, 1], Ya) + np.outer(d[:, 2], Za)
        oriented.append(q)
        for t in q:
            a_idx.append(int(np.argmin(np.linalg.norm(X0 - t, axis=1))))
            a_to.append(t)
            a_w.append(p["song_strength"])
    a_idx, a_to, a_w = np.array(a_idx), np.array(a_to), np.array(a_w)

    # LenRatio springs on warp (vertical) and weft (ring) edges
    ea, eb = [], []
    for r in range(V + 1):
        for c in range(U):
            i = r * U + c
            ea.append(i); eb.append(r * U + (c + 1) % U)
            if r < V:
                ea.append(i); eb.append(i + U)
    ea, eb = np.array(ea), np.array(eb)
    rest = np.linalg.norm(X0[ea] - X0[eb], axis=1) * p["spring_mult"]
    sw = p["spring_strength"]

    # Load: unit normal / number of inner vertices * slider
    inner = np.where(~rim)[0]
    load = N0[inner] * (p["load"] / len(inner))

    # weights per particle never change, so sum them once
    W = np.zeros(nV)
    np.add.at(W, a_idx, a_w)
    np.add.at(W, ea, sw)
    np.add.at(W, eb, sw)
    W[inner] += 1.0
    loadM = np.zeros((nV, 3))
    loadM[inner] = load

    X = X0.copy()
    it, move = 0, math.inf
    while it < p["max_iter"]:
        M = loadM.copy()
        np.add.at(M, a_idx, (a_to - X[a_idx]) * a_w[:, None])
        d = X[eb] - X[ea]
        L = np.linalg.norm(d, axis=1)
        m = d * (0.5 * (L - rest) / np.maximum(L, 1e-9))[:, None] * sw
        np.add.at(M, ea, m)
        np.add.at(M, eb, -m)
        step = M / W[:, None]
        X += step
        it += 1
        move = math.sqrt((step ** 2).sum())
        if move < p["threshold"]:
            break
    log(f"  solver: {it} iterations, last move {move:.1e}")
    return dict(X=X, faces=faces, U=U, V=V, oriented=oriented)


# ---------------------------------------------------------------- 5. unroll strips, add tabs
def place(A, B, ra, rb, side):
    """Point at distance ra from A and rb from B, on the given side of A->B."""
    dx, dy = B[0] - A[0], B[1] - A[1]
    d = math.hypot(dx, dy) or 1e-9
    a = (ra * ra - rb * rb + d * d) / (2 * d)
    h = math.sqrt(max(0.0, ra * ra - a * a))
    ux, uy = dx / d, dy / d
    return (A[0] + ux * a - uy * h * side, A[1] + uy * a + ux * h * side)


def side_of(A, B, P):
    s = (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])
    return 1 if s >= 0 else -1


def strip_letter(c):
    s = ""
    c += 1
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


def fabricate(lamp, p):
    X, U, V = lamp["X"], lamp["U"], lamp["V"]
    vid = lambda r, c: r * U + c % U
    D = lambda i, j: float(np.linalg.norm(X[i] - X[j]))
    nP = max(1, min(V, int(round(p["pieces"]))))
    pieces = []
    for c in range(U):
        for k in range(nP):
            r0, r1 = k * V // nP, (k + 1) * V // nP
            # Unroller: quad by quad, as triangles (a,b,c) then (a,c,d)
            Lr, Rr = [(0.0, 0.0)], [(D(vid(r0, c), vid(r0, c + 1)), 0.0)]
            for r in range(r0, r1):
                a, b, cc, d = vid(r, c), vid(r, c + 1), vid(r + 1, c + 1), vid(r + 1, c)
                A, B = Lr[-1], Rr[-1]
                C2 = place(A, B, D(a, cc), D(b, cc), 1)
                D2 = place(A, C2, D(a, d), D(cc, d), -side_of(A, C2, B))
                Rr.append(C2)
                Lr.append(D2)
            n = r1 - r0
            # outline counter-clockwise; rim edges are cut, every other edge gets a tab
            segs = [(Lr[0], Rr[0], "rim" if r0 == 0 else "split_bottom")]
            segs += [(Rr[i], Rr[i + 1], "right") for i in range(n)]
            segs += [(Rr[n], Lr[n], "rim" if r1 == V else "split_top")]
            segs += [(Lr[i], Lr[i - 1], "left") for i in range(n, 0, -1)]

            def tabbed(kind):
                if kind == "rim":
                    return False
                return p["tab_sides"] == "all" or kind in ("right", "split_bottom")

            outline, folds = [], []
            for s, e, kind in segs:
                outline.append(s)
                if not tabbed(kind):
                    continue
                dx, dy = e[0] - s[0], e[1] - s[1]
                l = math.hypot(dx, dy) or 1e-9
                ux, uy = dx / l, dy / l
                nx, ny = uy, -ux                                   # outward on a CCW outline
                t, inset = p["slit_thickness"], p["slit_width"] / 2 * l  # Expression: -y/2*x
                outline.append((s[0] + nx * t + ux * inset, s[1] + ny * t + uy * inset))
                outline.append((e[0] + nx * t - ux * inset, e[1] + ny * t - uy * inset))
                folds.append([s, e])
            creases = [[Lr[i], Rr[i]] for i in range(1, n)]          # interior mesh edges
            label = strip_letter(c) + (str(k + 1) if nP > 1 else "")
            pieces.append(dict(label=label, outline=np.array(outline),
                               score=[np.array(f) for f in folds + creases]))
    return pieces


# ---------------------------------------------------------------- 6. nesting
def rot(P, a):
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[c, s], [-s, c]])


def nest(pieces, p):
    """Stand-in for OpenNest: best rotation by bounding box, then shelf packing."""
    W, H, g, steps = p["sheet_w"], p["sheet_h"], p["sheet_gap"], max(1, int(p["rotations"]))
    items = []
    for pc in pieces:
        best = None
        for k in range(steps):
            a = math.pi * k / steps
            o = rot(pc["outline"], a)
            bw, bh = np.ptp(o[:, 0]), np.ptp(o[:, 1])
            for w, h, extra in ((bw, bh, 0.0), (bh, bw, math.pi / 2)):
                fits = w + 2 * g <= W and h + 2 * g <= H
                score = (0 if fits else 1e9) + h * 1000 + w
                if best is None or score < best[0]:
                    best = (score, a + extra, w, h, fits)
        items.append((pc,) + best[1:])
    items.sort(key=lambda it: -it[3])

    sheets, oversize = [], []

    def put(sheet, it, x, y):
        pc, a = it[0], it[1]
        o = rot(pc["outline"], a)
        off = np.array([x, y]) - o.min(axis=0)
        sheet["placed"].append(dict(label=pc["label"], outline=o + off,
                                    score=[rot(s, a) + off for s in pc["score"]]))

    for it in items:
        if not it[4]:
            oversize.append(it[0]["label"])
            continue
        w, h = it[2], it[3]
        done = False
        for sh in sheets:
            for shelf in sh["shelves"]:
                if h <= shelf["h"] and shelf["x"] + w + g <= W:
                    put(sh, it, shelf["x"], shelf["y"]); shelf["x"] += w + g; done = True; break
            if done:
                break
            if sh["y"] + h + g <= H:
                shelf = dict(x=g, y=sh["y"], h=h)
                sh["shelves"].append(shelf); sh["y"] += h + g
                put(sh, it, shelf["x"], shelf["y"]); shelf["x"] += w + g; done = True
                break
        if not done:
            sh = dict(shelves=[dict(x=g, y=g, h=h)], y=g + h + g, placed=[])
            sheets.append(sh)
            put(sh, it, g, g)
            sh["shelves"][0]["x"] += w + g
    return [s["placed"] for s in sheets], oversize


# ---------------------------------------------------------------- 7. SVG / OBJ
def svg(sheets, W, H, units="in"):
    gap = W * 0.08
    n = max(1, len(sheets))
    TW = n * W + (n - 1) * gap
    fs = max(0.3, W / 60)
    f = lambda v: "%.4f" % v
    pts = lambda P: " ".join(f(x) + "," + f(H - y) for x, y in P)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(TW)} {f(H)}" '
           f'width="{f(TW)}{units}" height="{f(H)}{units}">',
           f'<style>.sheet{{fill:none;stroke:#999;stroke-width:{fs/8:.3f}}}'
           f'.cut{{fill:none;stroke:#ff0000;stroke-width:{fs/10:.3f}}}'
           f'.score{{fill:none;stroke:#0000ff;stroke-width:{fs/12:.3f};stroke-dasharray:{fs/3:.3f} {fs/4:.3f}}}'
           f'.lab{{font:{fs:.3f}px sans-serif;fill:#000;text-anchor:middle;dominant-baseline:middle}}</style>']
    for i, sh in enumerate(sheets):
        out.append(f'<g id="sheet_{i+1}" transform="translate({f(i*(W+gap))},0)">')
        out.append(f'<rect class="sheet" x="0" y="0" width="{f(W)}" height="{f(H)}"/>')
        out.append('<g class="cut">' + "".join(f'<polygon points="{pts(pc["outline"])}"/>' for pc in sh) + "</g>")
        out.append('<g class="score">' + "".join(f'<polyline points="{pts(s)}"/>' for pc in sh for s in pc["score"]) + "</g>")
        out.append('<g class="lab">' + "".join(
            f'<text x="{f(pc["outline"][:,0].mean())}" y="{f(H - pc["outline"][:,1].mean())}">{pc["label"]}</text>'
            for pc in sh) + "</g>")
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def write_obj(path, lamp):
    with open(path, "w") as fh:
        fh.write("# song lamp\n")
        for v in lamp["X"]:
            fh.write("v %.5f %.5f %.5f\n" % tuple(v))
        for fc in lamp["faces"]:
            fh.write("f " + " ".join(str(i + 1) for i in fc) + "\n")


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="peaks_*.csv files and/or folders holding them (omit to choose a folder interactively)")
    ap.add_argument("-o", "--out", default="cutfiles", help="output folder (default: cutfiles)")
    ap.add_argument("--obj", action="store_true", help="also write lamp.obj")
    ap.add_argument("--units", default="in", help="SVG width/height unit, 1 model unit = 1 of these (default: in)")
    ap.add_argument("--sheet", nargs=2, type=float, metavar=("W", "H"), help="sheet size (default 24 18)")
    ap.add_argument("--tab-sides", choices=["all", "one"], help="tabs on every seam edge (file) or one side")
    for k, v in DEFAULTS.items():
        if k in ("tab_sides", "sheet_w", "sheet_h"):
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, action="store_true", default=None)
        else:
            ap.add_argument(flag, type=type(v), default=None, help=f"default {v}")
    a = ap.parse_args()

    p = dict(DEFAULTS)
    for k in DEFAULTS:
        val = getattr(a, k, None)
        if val is not None:
            p[k] = val
    if a.sheet:
        p["sheet_w"], p["sheet_h"] = a.sheet
    if a.tab_sides:
        p["tab_sides"] = a.tab_sides

    files = collect_files(a.inputs or [choose_folder()])
    songs = [read_csv(fp) for fp in files]
    print(f"Read {len(songs)} song file(s):")
    lamp = inflate(songs, p)
    pieces = fabricate(lamp, p)
    sheets, oversize = nest(pieces, p)

    os.makedirs(a.out, exist_ok=True)
    for i, sh in enumerate(sheets):
        with open(os.path.join(a.out, f"sheet_{i+1:02d}.svg"), "w") as fh:
            fh.write(svg([sh], p["sheet_w"], p["sheet_h"], a.units))
    with open(os.path.join(a.out, "all_sheets.svg"), "w") as fh:
        fh.write(svg(sheets, p["sheet_w"], p["sheet_h"], a.units))
    if a.obj:
        write_obj(os.path.join(a.out, "lamp.obj"), lamp)

    print(f"{lamp['U']} strips -> {len(pieces)} pieces on {len(sheets)} sheet(s) in {a.out}/")
    if oversize:
        print(f"WARNING: {len(oversize)} piece(s) bigger than one sheet were left out: {', '.join(oversize)}."
              " Raise --pieces or enlarge --sheet.")


if __name__ == "__main__":
    main()
