"""StripSplitter: unrolls the lamp's horizontal rings into tabbed strips, nests them, writes SVG."""

import math, os
import numpy as np


class StripSplitter:
    """Cuts the inflated lamp into flat strips with glue tabs, nests them on sheets, writes SVG."""

    def __init__(self, lamp, params):
        self.lamp, self.p = lamp, params
        self.pieces, self.sheets, self.oversize = [], [], []

    # -- geometry helpers
    @staticmethod
    def _place(A, B, ra, rb, side):
        """Point at distance ra from A and rb from B, on the given side of A->B."""
        dx, dy = B[0] - A[0], B[1] - A[1]
        d = math.hypot(dx, dy) or 1e-9
        a = (ra * ra - rb * rb + d * d) / (2 * d)
        h = math.sqrt(max(0.0, ra * ra - a * a))
        ux, uy = dx / d, dy / d
        return (A[0] + ux * a - uy * h * side, A[1] + uy * a + ux * h * side)

    @staticmethod
    def _side_of(A, B, P):
        s = (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])
        return 1 if s >= 0 else -1

    @staticmethod
    def _letter(c):
        """0 -> A, 25 -> Z, 26 -> AA."""
        s, c = "", c + 1
        while c:
            c, r = divmod(c - 1, 26)
            s = chr(65 + r) + s
        return s

    @staticmethod
    def _rot(P, a):
        c, s = math.cos(a), math.sin(a)
        return P @ np.array([[c, s], [-s, c]])

    def _tabbed(self, kind):
        if kind == "rim":
            return False
        return self.p["tab_sides"] == "all" or kind in ("top", "split_right")

    # -- steps
    def split(self):
        """Unroll each horizontal ring (split into pieces) flat and add tabs.
        Ring A is at the bottom; pieces 1, 2, ... follow the ring around the lamp."""
        X, U, V, p = self.lamp.X, self.lamp.U, self.lamp.V, self.p
        vid = lambda r, c: r * U + c % U
        D = lambda i, j: float(np.linalg.norm(X[i] - X[j]))
        nP = max(1, min(U, int(round(p["pieces"]))))
        self.pieces = []
        for r in range(V):
            for k in range(nP):
                c0, c1 = k * U // nP, (k + 1) * U // nP
                # unroll quad by quad, left to right, as triangles (a,c,d), (a,b,c)
                Bot, Top = [(0.0, 0.0)], [(0.0, D(vid(r, c0), vid(r + 1, c0)))]
                for c in range(c0, c1):
                    a, b, cc, d = vid(r, c), vid(r, c + 1), vid(r + 1, c + 1), vid(r + 1, c)
                    A, D2 = Bot[-1], Top[-1]
                    C2 = self._place(A, D2, D(a, cc), D(d, cc), -1)
                    B2 = self._place(A, C2, D(a, b), D(cc, b), -self._side_of(A, C2, D2))
                    Bot.append(B2)
                    Top.append(C2)
                n = c1 - c0
                # CCW outline; rim edges are plain cuts, the rest get tabs
                segs = [(Bot[i], Bot[i + 1], "rim" if r == 0 else "bottom") for i in range(n)]
                segs += [(Bot[n], Top[n], "split_right")]
                segs += [(Top[i], Top[i - 1], "rim" if r == V - 1 else "top") for i in range(n, 0, -1)]
                segs += [(Top[0], Bot[0], "split_left")]

                outline, folds = [], []
                for s, e, kind in segs:
                    outline.append(s)
                    if not self._tabbed(kind):
                        continue
                    dx, dy = e[0] - s[0], e[1] - s[1]
                    l = math.hypot(dx, dy) or 1e-9
                    ux, uy = dx / l, dy / l
                    nx, ny = uy, -ux  # outward normal
                    t, inset = p["slit_thickness"], p["slit_width"] / 2 * l
                    outline.append((s[0] + nx * t + ux * inset, s[1] + ny * t + uy * inset))
                    outline.append((e[0] + nx * t - ux * inset, e[1] + ny * t - uy * inset))
                    folds.append([s, e])
                creases = [[Bot[i], Top[i]] for i in range(1, n)]
                label = self._letter(r) + (str(k + 1) if nP > 1 else "")
                self.pieces.append(dict(label=label, outline=np.array(outline),
                                        score=[np.array(f) for f in folds + creases]))
        return self

    def nest(self):
        """Best rotation by bounding box, then shelf packing (stand-in for OpenNest)."""
        p = self.p
        W, H, g, steps = p["sheet_w"], p["sheet_h"], p["sheet_gap"], max(1, int(p["rotations"]))
        items = []
        for pc in self.pieces:
            best = None
            for k in range(steps):
                a = math.pi * k / steps
                o = self._rot(pc["outline"], a)
                bw, bh = np.ptp(o[:, 0]), np.ptp(o[:, 1])
                for w, h, extra in ((bw, bh, 0.0), (bh, bw, math.pi / 2)):
                    fits = w + 2 * g <= W and h + 2 * g <= H
                    score = (0 if fits else 1e9) + h * 1000 + w
                    if best is None or score < best[0]:
                        best = (score, a + extra, w, h, fits)
            items.append((pc,) + best[1:])
        items.sort(key=lambda it: -it[3])

        sheets, self.oversize = [], []

        def put(sheet, it, x, y):
            pc, a = it[0], it[1]
            o = self._rot(pc["outline"], a)
            off = np.array([x, y]) - o.min(axis=0)
            sheet["placed"].append(dict(label=pc["label"], outline=o + off,
                                        score=[self._rot(s, a) + off for s in pc["score"]]))

        for it in items:
            if not it[4]:
                self.oversize.append(it[0]["label"])
                continue
            w, h = it[2], it[3]
            done = False
            for sh in sheets:
                for shelf in sh["shelves"]:
                    if h <= shelf["h"] and shelf["x"] + w + g <= W:
                        put(sh, it, shelf["x"], shelf["y"]); shelf["x"] += w + g; done = True; break
                if done:
                    break
                if sh["y"] + h + g <= H:  # open a new shelf
                    shelf = dict(x=g, y=sh["y"], h=h)
                    sh["shelves"].append(shelf); sh["y"] += h + g
                    put(sh, it, shelf["x"], shelf["y"]); shelf["x"] += w + g; done = True
                    break
            if not done:  # open a new sheet
                sh = dict(shelves=[dict(x=g, y=g, h=h)], y=g + h + g, placed=[])
                sheets.append(sh)
                put(sh, it, g, g)
                sh["shelves"][0]["x"] += w + g
        self.sheets = [s["placed"] for s in sheets]
        return self

    def svg(self, sheets=None, units="in"):
        """SVG of the given sheets (default: all) side by side."""
        sheets = self.sheets if sheets is None else sheets
        W, H = self.p["sheet_w"], self.p["sheet_h"]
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

    def write(self, folder, units="in"):
        """Write sheet_NN.svg per sheet plus all_sheets.svg."""
        os.makedirs(folder, exist_ok=True)
        for i, sh in enumerate(self.sheets):
            with open(os.path.join(folder, f"sheet_{i+1:02d}.svg"), "w") as fh:
                fh.write(self.svg([sh], units))
        with open(os.path.join(folder, "all_sheets.svg"), "w") as fh:
            fh.write(self.svg(units=units))
