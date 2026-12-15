"""
LampInflater: inflates a cylinder mesh shaped by song points (Kangaroo port).

The mesh is a (V+1) x U grid: row r is a ring at height r/V * height, column c is at
angle c/U * 360 deg. Internally vertices are held as a grid array G[r, c, xyz], so every
goal is a whole-array operation (no per-vertex Python loops).
"""
import math
import numpy as np

FREQ_LO, FREQ_HI = 2500.0, 8000.0   # used by freq_range="fixed"
DB_LO, DB_HI = -30.0, 0.0


class LampInflater:
    ORIGIN = np.array([-50.0, -50.0, 0.0])  # base centre of the cylinder

    def __init__(self, songs, params, log=print):
        self.songs, self.p, self.log = songs, params, log
        self.U = self.V = 0
        self.X = self.faces = self.targets = None  # results, set by inflate()

    # ------------------------------------------------------------ 1. songs -> (r, theta, z)
    def song_points(self):
        """One pie slice per song.
          r     = radius + (2 * loudness - 1) * r_len
          theta = slice centre + (pitch - 0.5) * slice width * theta_weight
          z     = margin/2 + time, scaled to height - margin
        """
        p, songs = self.p, self.songs
        chosen = range(len(songs)) if p["song"] < 0 else [int(p["song"]) % len(songs)]
        data = []
        for idx in chosen:
            name, rows = songs[idx]
            t, f, db = np.array(rows, float).T
            dt = np.diff(t, prepend=t[0])
            if p["max_gap"] > 0:
                dt = np.minimum(dt, p["max_gap"])  # cap silences
            data.append((idx, name, np.cumsum(dt), f, db))

        n = len(data)
        slice_w = 2 * math.pi / n
        longest = max(d[2][-1] for d in data)
        all_f = np.concatenate([d[3] for d in data])
        out = []
        for slot, (idx, name, t, f, db) in enumerate(data):
            centre = (slot + 0.5) * slice_w
            dur = t[-1] if p["fit_each"] else longest
            lo, hi = self._freq_range(f, all_f)
            loud = np.clip((db - DB_LO) / (DB_HI - DB_LO), 0, 1)
            pitch = np.clip((f - lo) / (hi - lo), 0, 1)
            r = p["radius"] + (2 * loud - 1) * p["r_len"]
            theta = centre + (pitch - 0.5) * slice_w * p["theta_weight"]
            z = p["margin"] / 2 + t * ((p["height"] - p["margin"]) / dur if dur > 0 else 0.0)
            out.append(dict(r=r, theta=theta, z=z,
                            info="%d: %s (%d peaks, %.1f s, slice %.0f-%.0f deg)" % (
                                idx, name, len(t), t[-1],
                                math.degrees(centre - slice_w / 2), math.degrees(centre + slice_w / 2))))
        return out

    def _freq_range(self, song_f, all_f):
        """Pitch range spread across a slice: song (this song's 5-95th pct),
        all (every song's 5-95th pct) or fixed (FREQ_LO-FREQ_HI)."""
        mode = self.p["freq_range"]
        if mode == "fixed":
            return FREQ_LO, FREQ_HI
        lo, hi = np.percentile(song_f if mode == "song" else all_f, [5, 95])
        return (lo, hi) if hi - lo > 1 else (FREQ_LO, FREQ_HI)

    # ------------------------------------------------------------ 2. grid helpers
    def _cyl(self, r, theta, z):
        """Cylindrical -> world xyz (arrays broadcast)."""
        r, theta, z = np.broadcast_arrays(r, theta, z)
        return self.ORIGIN + np.stack([r * np.cos(theta), r * np.sin(theta), z], -1)

    def _start_grid(self):
        U, V, p = self.U, self.V, self.p
        a = 2 * math.pi * np.arange(U) / U
        z = p["height"] * np.arange(V + 1) / V
        return self._cyl(p["radius"], a[None, :], z[:, None])  # (V+1, U, 3)

    def _song_anchors(self, sp):
        """Each song point pushes the 4 grid vertices around it out to its radius r
        (keeping their own angle and height), split bilinearly by closeness.
        Returns per-vertex total weight Wa (V+1, U) and weighted target sum Ta (V+1, U, 3)."""
        U, V, p = self.U, self.V, self.p
        r = np.concatenate([s["r"] for s in sp])
        u = np.concatenate([s["theta"] for s in sp]) % (2 * math.pi) / (2 * math.pi) * U
        v = np.concatenate([s["z"] for s in sp]) / p["height"] * V
        c0, r0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - c0, v - r0
        Wa = np.zeros((V + 1, U))
        Rw = np.zeros((V + 1, U))  # sum of weight * target radius
        for dr, dc, w in ((0, 0, (1 - fv) * (1 - fu)), (0, 1, (1 - fv) * fu),
                          (1, 0, fv * (1 - fu)), (1, 1, fv * fu)):
            row, col = r0 + dr, (c0 + dc) % U
            ok = (row > 0) & (row < V)  # rims are fixed anyway
            np.add.at(Wa, (row[ok], col[ok]), w[ok] * p["song_strength"])
            np.add.at(Rw, (row[ok], col[ok]), w[ok] * p["song_strength"] * r[ok])
        # target for vertex (row, col) = its own angle and height at the weighted radius
        a = 2 * math.pi * np.arange(U) / U
        z = p["height"] * np.arange(V + 1) / V
        Ta = np.zeros((V + 1, U, 3))
        R = np.divide(Rw, Wa, out=np.zeros_like(Rw), where=Wa > 0)
        Ta[:] = self._cyl(R, a[None, :], z[:, None]) * Wa[..., None]
        return Wa, Ta

    def _clamp_radius(self, G):
        """Keep every vertex within radius +- r_len of the axis (in place)."""
        q = G[..., :2] - self.ORIGIN[:2]
        rc = np.maximum(np.linalg.norm(q, axis=-1), 1e-9)
        lim = np.clip(rc, self.p["radius"] - self.p["r_len"], self.p["radius"] + self.p["r_len"])
        G[..., :2] = self.ORIGIN[:2] + q * (lim / rc)[..., None]

    @staticmethod
    def _quads(G):
        """Corners a, b, c, d of every quad (V, U, 3 each) and its unit normal."""
        a, d = G[:-1], G[1:]
        b, c = np.roll(a, -1, axis=1), np.roll(d, -1, axis=1)
        n = np.cross(c - a, d - b)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        return a, b, c, d, n

    def _springs(self, G, F, rest_ring, rest_vert, sw):
        """Add spring forces along ring and vertical edges to F (in place)."""
        d = np.roll(G, -1, axis=1) - G                       # ring edge (r,c) -> (r,c+1)
        L = np.linalg.norm(d, axis=-1, keepdims=True)
        m = d * (0.5 * sw * (L - rest_ring) / np.maximum(L, 1e-9))
        F += m
        F -= np.roll(m, 1, axis=1)
        d = G[1:] - G[:-1]                                    # vertical edge (r,c) -> (r+1,c)
        L = np.linalg.norm(d, axis=-1, keepdims=True)
        m = d * (0.5 * sw * (L - rest_vert) / np.maximum(L, 1e-9))
        F[:-1] += m
        F[1:] -= m

    def _solve(self, G, force, W):
        """Kangaroo-style loop: each step moves every inner vertex by force/W, then clamps.
        Rims never move. Stops when the total move < threshold or at max_iter."""
        p = self.p
        it, move = 0, math.inf
        while it < p["max_iter"] and move >= p["threshold"]:
            step = force(G) / W
            old = G[1:-1].copy()
            G[1:-1] += step[1:-1]
            self._clamp_radius(G[1:-1])
            move = math.sqrt(((G[1:-1] - old) ** 2).sum())
            it += 1
        return it, move

    # ------------------------------------------------------------ 3. inflate
    def inflate(self):
        """Find the form, then (if planar_strength > 0) flatten the quads. Returns self."""
        p = self.p
        sp = self.song_points()
        for s in sp:
            self.log("  " + s["info"])
        self.targets = [self._cyl(s["r"], s["theta"], s["z"]) for s in sp]
        self.U, self.V = U, V = max(3, round(len(sp) * p["u_mult"])), p["v_count"]

        G0 = self._start_grid()
        Wa, Ta = self._song_anchors(sp)
        sw = p["spring_strength"]
        rest_ring = 2 * p["radius"] * math.sin(math.pi / U) * p["spring_mult"]
        rest_vert = p["height"] / V * p["spring_mult"]
        radial = np.zeros((V + 1, U, 3))
        radial[..., :2] = (G0[..., :2] - self.ORIGIN[:2]) / p["radius"]
        load = radial * (p["load"] / ((V - 1) * U))  # outward push, shared by inner vertices

        # total goal weight per vertex: load (1) + song anchors + 4 springs (3 on rim rows)
        W = 1.0 + Wa + 4 * sw
        W[0] -= sw
        W[-1] -= sw
        W = W[..., None]

        def force(G):
            F = load + Ta - Wa[..., None] * G
            self._springs(G, F, rest_ring, rest_vert, sw)
            return F

        G = G0.copy()
        it, move = self._solve(G, force, W)
        self.log(f"  solver: {it} iterations, last move {move:.1e}")

        if p["planar_strength"] > 0:
            self._planarize(G)
        self.X = G.reshape(-1, 3)
        idx = np.arange((V + 1) * U).reshape(V + 1, U)
        self.faces = np.stack([idx[:-1], np.roll(idx[:-1], -1, 1), np.roll(idx[1:], -1, 1), idx[1:]], -1).reshape(-1, 4)
        return self

    def _planarize(self, G):
        """Second pass: PlanarQuad goal (each quad corner pulled onto the quad's mid-plane,
        weight planar_strength) against a pull back to the inflated shape (weight 1)."""
        pw, G1 = self.p["planar_strength"], G.copy()
        W = np.full(G.shape[:2], 1.0 + 4 * pw)
        W[0] = W[-1] = 1.0 + 2 * pw
        W = W[..., None]

        def force(G):
            a, b, c, d, n = self._quads(G)
            mid = (a + b + c + d) / 4
            h = lambda P: -pw * ((P - mid) * n).sum(-1, keepdims=True) * n  # move onto plane
            F = G1 - G
            F[:-1] += h(a) + np.roll(h(b), 1, axis=1)
            F[1:] += h(d) + np.roll(h(c), 1, axis=1)
            return F

        it, _ = self._solve(G, force, W)
        w = self.warp(G)
        self.log(f"  planarize: {it} iterations, max warp {w.max():.3f}, "
                 f"max shift {np.linalg.norm(G - G1, axis=-1).max():.2f}")

    # ------------------------------------------------------------ 4. output
    def warp(self, G=None):
        """Distance between each quad's two diagonals (0 = flat), shape (V, U)."""
        G = self.X.reshape(self.V + 1, self.U, 3) if G is None else G
        a, b, _, _, n = self._quads(G)
        return np.abs(((b - a) * n).sum(-1))

    def write_obj(self, path):
        with open(path, "w") as fh:
            fh.write("# song lamp\n")
            np.savetxt(fh, self.X, fmt="v %.5f %.5f %.5f")
            np.savetxt(fh, self.faces + 1, fmt="f %d %d %d %d")
