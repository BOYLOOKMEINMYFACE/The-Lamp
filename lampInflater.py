"""LampInflater: inflates a cylinder mesh pulled by song points (Kangaroo port)."""
import math
import numpy as np

FREQ_LO, FREQ_HI = 2500.0, 8000.0
DB_LO, DB_HI = -30.0, 0.0


def clamp01(v):
    return max(0.0, min(1.0, v))


class LampInflater:
    """Inflates a cylinder mesh, pinned at the rims and pulled by song points (Kangaroo port)."""

    def __init__(self, songs, params, log=print):
        self.songs, self.p, self.log = songs, params, log
        self.X = self.faces = self.oriented = None
        self.U = self.V = 0

    def song_points(self):
        """Map each song to 3D points: dB -> x, frequency -> y, time -> z."""
        p, songs = self.p, self.songs
        x_len = p["height"] - p["margin"]
        chosen = range(len(songs)) if p["song"] < 0 else [int(p["song"]) % len(songs)]
        built = []
        for idx in chosen:
            name, rows = songs[idx]
            timeline, t_now, t_prev = [], 0.0, rows[0][0]
            for ti, fi, di in rows:
                dt = ti - t_prev
                if p["max_gap"] > 0:
                    dt = min(dt, p["max_gap"])  # cap silences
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
            pts = np.array([(clamp01((di - DB_LO) / (DB_HI - DB_LO)) * p["z_len"],
                             clamp01((fi - FREQ_LO) / (FREQ_HI - FREQ_LO)) * p["y_len"] + y_off,
                             t * k) for t, fi, di in tl])
            out.append(dict(idx=idx, name=name, pts=pts,
                            info="%d: %s (%d peaks, %.1f s, %.0f long)" % (idx, name, len(tl), tl[-1][0], pts[-1, 2])))
        return out

    @staticmethod
    def fit_line_start(pts):
        """Low-Z end of the least-squares line through pts."""
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c)
        v = vt[0] if vt[0][2] >= 0 else -vt[0]
        return c + v * ((pts - c) @ v).min()

    def _cylinder(self):
        p, U, V = self.p, self.U, self.V
        O = np.array([-50.0, -50.0, 0.0])
        verts = []
        for r in range(V + 1):
            for c in range(U):
                a = 2 * math.pi * c / U
                verts.append(O + [p["radius"] * math.cos(a), p["radius"] * math.sin(a), p["height"] * r / V])
        faces = [[r * U + c, r * U + (c + 1) % U, (r + 1) * U + (c + 1) % U, (r + 1) * U + c]
                 for r in range(V) for c in range(U)]
        return np.array(verts), np.array(faces)

    @staticmethod
    def _vertex_normals(X, faces):
        n = np.cross(X[faces[:, 2]] - X[faces[:, 0]], X[faces[:, 3]] - X[faces[:, 1]])
        N = np.zeros_like(X)
        for k in range(4):
            np.add.at(N, faces[:, k], n)
        return N / np.linalg.norm(N, axis=1, keepdims=True)

    def _anchors(self, X0, N0, rim, sp):
        """Rim vertices stay put; each song point pulls its nearest vertex."""
        p, U = self.p, self.U
        a_idx, a_to, a_w = list(np.where(rim)[0]), list(X0[rim]), [p["rim_strength"]] * int(rim.sum())
        col = int(round(p["place_col"])) % U
        O, Xa = X0[col], N0[col]
        Ya = np.cross([0, 0, 1.0], Xa)
        Ya /= np.linalg.norm(Ya)
        Za = np.cross(Xa, Ya)
        self.oriented = []
        for s in sp:  # orient song onto a plane at the chosen rim vertex
            d = s["pts"] - self.fit_line_start(s["pts"])
            q = O + np.outer(d[:, 0], Xa) + np.outer(d[:, 1], Ya) + np.outer(d[:, 2], Za)
            self.oriented.append(q)
            for t in q:
                a_idx.append(int(np.argmin(np.linalg.norm(X0 - t, axis=1))))
                a_to.append(t)
                a_w.append(p["song_strength"])
        return np.array(a_idx), np.array(a_to), np.array(a_w)

    def _edges(self):
        """Ring and vertical edge index pairs."""
        U, V = self.U, self.V
        ea, eb = [], []
        for r in range(V + 1):
            for c in range(U):
                i = r * U + c
                ea.append(i); eb.append(r * U + (c + 1) % U)
                if r < V:
                    ea.append(i); eb.append(i + U)
        return np.array(ea), np.array(eb)

    def inflate(self):
        """Run the solver; returns self with X, faces, U, V, oriented set."""
        p = self.p
        sp = self.song_points()
        for s in sp:
            self.log("  " + s["info"])
        self.U, self.V = max(3, round(len(sp) * p["u_mult"])), p["v_count"]
        U, V = self.U, self.V
        X0, self.faces = self._cylinder()
        N0 = self._vertex_normals(X0, self.faces)
        nV = len(X0)
        rim = np.zeros(nV, bool)
        rim[:U] = rim[V * U:] = True

        a_idx, a_to, a_w = self._anchors(X0, N0, rim, sp)
        ea, eb = self._edges()
        rest = np.linalg.norm(X0[ea] - X0[eb], axis=1) * p["spring_mult"]
        sw = p["spring_strength"]

        inner = np.where(~rim)[0]
        loadM = np.zeros((nV, 3))
        loadM[inner] = N0[inner] * (p["load"] / len(inner))  # outward pressure

        W = np.zeros(nV)  # total goal weight per vertex
        np.add.at(W, a_idx, a_w)
        np.add.at(W, ea, sw)
        np.add.at(W, eb, sw)
        W[inner] += 1.0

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
        self.log(f"  solver: {it} iterations, last move {move:.1e}")
        self.X = X
        return self

    def write_obj(self, path):
        with open(path, "w") as fh:
            fh.write("# song lamp\n")
            for v in self.X:
                fh.write("v %.5f %.5f %.5f\n" % tuple(v))
            for fc in self.faces:
                fh.write("f " + " ".join(str(i + 1) for i in fc) + "\n")
