"""XPBD with damage on the GPU: sim/damage_nb.step_coupled (one Gauss-Seidel sweep per substep, alternating direction, damage
update after every substep) with the elements swept color by color. Elements of one color share no node, so a colored sweep in
parallel is the sequential sweep in the order color_order(T): the CPU solver run with st.order = color_order(T) takes the same
steps (tests/test_xpbd_gpu.py). The order itself differs from the default one (mesh order), as any reordering of Gauss-Seidel does.

The launches of a substep (colors, damage, nodes) are issued by a few lines of C (compiled with the system compiler on first
use), because a launch from Python costs several times the kernel itself on small meshes.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

from sim.fem_gpu import module, pull_damage, push_damage

XSRC = r"""
// energy term k of xpbd._term: psi and P = d psi / dF; false when the term exerts no force
__device__ bool term(const double *F, const double *a, int k, double J, double *psi, double *P) {
  double iJ3 = 1.0 / (J * J * J), I1 = F[0]*F[0] + F[1]*F[1] + F[2]*F[2] + F[3]*F[3] + 1.0 / (J * J);
  double g[4] = {2.0*F[0] - 2.0*F[3]*iJ3, 2.0*F[1] + 2.0*F[2]*iJ3, 2.0*F[2] + 2.0*F[1]*iJ3, 2.0*F[3] - 2.0*F[0]*iJ3};
  if (k == 0) { double c = 0.5 * MU; for (int q = 0; q < 4; q++) P[q] = c * g[q];
    double t = I1 - 1.0 / (J * J); mooney_P(F, t, J, 1.0, P); *psi = c * (I1 - 3.0) + mooney(t, J); return !(*psi < 1e-14); }   // a NaN goes on and is counted below, as on the CPU
  double a0 = a[2*(k-1)], a1 = a[2*(k-1)+1], fa0 = F[0]*a0 + F[1]*a1, fa1 = F[2]*a0 + F[3]*a1;
  double E = KAP * I1 + (1.0 - 3.0 * KAP) * (fa0*fa0 + fa1*fa1) - 1.0;
  if (E <= 0.0) return false;
  double ex = exp(fmin(K2 * E * E, 60.0)), c = MU * K1 * E * ex, b = 2.0 * (1.0 - 3.0 * KAP);
  P[0] = c * (KAP * g[0] + b * fa0 * a0); P[1] = c * (KAP * g[1] + b * fa0 * a1);
  P[2] = c * (KAP * g[2] + b * fa1 * a0); P[3] = c * (KAP * g[3] + b * fa1 * a1);
  *psi = MU * K1 / (2.0 * K2) * (ex - 1.0);
  return !(*psi < 1e-14);
}

// elements [e0, e0 + n) of one color; the arrays are stored in color order
extern "C" __global__ void project(int e0, int n, double dt, double *x, const double *w, const int *T, const double *Di,
    const double *area, const double *A, const double *DD, const unsigned char *FL, u64 *L) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  int e = e0 + j;
  if (!FL[6*e]) return;
  int id[3] = {T[3*e], T[3*e+1], T[3*e+2]}; const double *B = Di + 4*e, *a = A + 4*e, *d = DD + 12*e;
  for (int k = 0; k < 3; k++) {
#if SCALAR
    double s = 1.0 - d[0];
#else
    double s = k == 0 ? 1.0 : 1.0 - d[k-1];
#endif
    if (s < 1e-6) continue;
    double F[4], P[4], psi;
    for (int r = 0; r < 2; r++) {
      double d1 = x[2*id[1]+r] - x[2*id[0]+r], d2 = x[2*id[2]+r] - x[2*id[0]+r];
      F[2*r] = d1 * B[0] + d2 * B[2]; F[2*r+1] = d1 * B[1] + d2 * B[3];
    }
    double J = F[0]*F[3] - F[1]*F[2];
    if (J <= 0.0) { atomicAdd(&L[4], (u64)1); break; }
    if (!term(F, a, k, J, &psi, P)) continue;
    double C = sqrt(2.0 * psi), g[3][2], den = 0.0;
    for (int i = 0; i < 2; i++) {
      g[1][i] = (P[2*i] * B[0] + P[2*i+1] * B[1]) / C;
      g[2][i] = (P[2*i] * B[2] + P[2*i+1] * B[3]) / C;
      g[0][i] = -g[1][i] - g[2][i];
    }
    for (int q = 0; q < 3; q++) for (int i = 0; i < 2; i++) den += w[2*id[q]+i] * (g[q][i] * g[q][i]);
    double dl = -C / (den + 1.0 / (area[e] * s * dt * dt));
    if (!isfinite(dl)) { atomicAdd(&L[4], (u64)1); break; }
    for (int q = 0; q < 3; q++) for (int i = 0; i < 2; i++) x[2*id[q]+i] += w[2*id[q]+i] * g[q][i] * dl;
  }
}

// velocities of the substep that ended (it > 0) and prediction of substep it < n
extern "C" __global__ void nodes(int nn, int it, int n, double dt, double *x, double *v, double *xp, const unsigned char *fixed,
    const double *x0, const double *x1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 2 * nn) return;
  if (it > 0) v[i] = (x[i] - xp[i]) / dt;
  if (it == n) return;
  xp[i] = x[i];
  if (fixed[i]) x[i] = x0[i] + ((double)(it + 1) / n) * (x1[i] - x0[i]); else x[i] += dt * v[i];
}

extern "C" __global__ void hurt(int m, const double *x, const double *X, const int *T, const double *Di, const double *area,
    const double *A, const unsigned char *zone, double *DD, double *HH, unsigned char *FL, double *S, u64 *L) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= m || !FL[6*e]) return;
  int i0 = T[3*e], i1 = T[3*e+1], i2 = T[3*e+2]; const double *B = Di + 4*e; double F[4];
  for (int r = 0; r < 2; r++) {
    double d1 = x[2*i1+r] - x[2*i0+r], d2 = x[2*i2+r] - x[2*i0+r];
    F[2*r] = d1 * B[0] + d2 * B[2]; F[2*r+1] = d1 * B[1] + d2 * B[3];
  }
  damage(e, F, A + 4*e, X, i0, i1, i2, area[e], zone[e], DD + 12*e, HH + 6*e, FL + 6*e, S, L);
}
"""

CSRC = r"""
extern int cuLaunchKernel(void *f, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *stream, void **p, void **x);
extern int cuCtxSetCurrent(void *ctx);
/* n substeps: nodes(it), colors forward or backward, damage; a last nodes(n) for the velocities. it: the integer read by nodes. */
int run(void *ctx, int n, int first, int *it, int nc, void *fp, unsigned *gp, void ***pp, void *fn, unsigned gn, void **pn, void *fd, unsigned gd, void **pd) {
  int r = cuCtxSetCurrent(ctx);
  for (int s = 0; s < n && !r; s++) {
    *it = s;
    r |= cuLaunchKernel(fn, gn, 1, 1, 128, 1, 1, 0, 0, pn, 0);
    for (int j = 0; j < nc; j++) { int c = (first + s) % 2 == 0 ? j : nc - 1 - j; r |= cuLaunchKernel(fp, gp[c], 1, 1, 128, 1, 1, 0, 0, pp[c], 0); }
    r |= cuLaunchKernel(fd, gd, 1, 1, 128, 1, 1, 0, 0, pd, 0);
  }
  *it = n;
  return r | cuLaunchKernel(fn, gn, 1, 1, 128, 1, 1, 0, 0, pn, 0);
}
"""


def colors(T):
    """Greedy coloring: elements of one color share no node."""
    used = [set() for _ in range(T.max() + 1)]
    col = np.empty(len(T), int)
    for e, t in enumerate(T):
        taken = used[t[0]] | used[t[1]] | used[t[2]]
        c = next(k for k in range(len(taken) + 1) if k not in taken)
        col[e] = c
        for i in t:
            used[i].add(c)
    return col


def color_order(T):
    return np.argsort(colors(T), kind="stable")


def _launcher():
    f = os.path.join(tempfile.gettempdir(), f"xpbd_gpu_{os.getuid()}_{hashlib.sha1(CSRC.encode()).hexdigest()[:12]}.so")
    if not os.path.exists(f):
        with tempfile.TemporaryDirectory() as d:
            open(d + "/l.c", "w").write(CSRC)
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", d + "/l.so", d + "/l.c", "-l:libcuda.so.1"], check=True)
            os.replace(d + "/l.so", f) if os.stat(d).st_dev == os.stat(os.path.dirname(f)).st_dev else subprocess.run(["cp", d + "/l.so", f], check=True)
    return ctypes.CDLL(f).run


class _Gpu:
    def __init__(self, st, dmg, p, dt):
        import cupy as cp
        self.cp, self.n, self.m, self.dt = cp, len(st.x), len(st.T), dt
        self.mod = module(p, dmg, 1.0, XSRC)
        col = colors(st.T)
        self.perm = np.argsort(col, kind="stable")
        cnt = np.bincount(col)
        f8 = lambda a: cp.asarray(np.ascontiguousarray(a, float).ravel())  # noqa: E731
        q = self.perm
        self.T, self.Di, self.area, self.A = cp.asarray(st.T[q].astype(np.int32).ravel()), f8(st.Dm_inv[q]), f8(st.area[q]), f8(st.A[q])
        self.zone, self.X, self.w = cp.asarray(dmg.zone[q].astype(np.uint8)), f8(dmg.X), f8(st.w)
        self.x, self.v, self.xp, self.x0, self.x1 = f8(st.x), f8(st.v), f8(st.x), f8(st.x), f8(st.x)
        self.fixed = cp.asarray(st.fixed.astype(np.uint8).ravel())
        D, H, F = push_damage(dmg)
        qc = cp.asarray(q)
        self.D, self.H, self.F = (a.reshape(self.m, -1)[qc].ravel().copy() for a in (D, H, F))
        self.S, self.L = cp.zeros(8), cp.zeros(8, cp.uint64)
        # arguments of the launches: pointers to host values that stay alive in self.keep
        self.keep, self.it, self.nsub = [], ctypes.c_int(0), ctypes.c_int(0)
        i, d, ptr = ctypes.c_int, ctypes.c_double, lambda a: ctypes.c_void_p(a.data.ptr)
        e0 = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        pp = [self._args(i(int(s)), i(int(c)), d(dt), *map(ptr, (self.x, self.w, self.T, self.Di, self.area, self.A, self.D, self.F, self.L)))
              for s, c in zip(e0, cnt)]
        self.pp = (ctypes.POINTER(ctypes.c_void_p) * len(pp))(*[ctypes.cast(a, ctypes.POINTER(ctypes.c_void_p)) for a in pp])
        self.gp = (ctypes.c_uint * len(cnt))(*[int((c + 127) // 128) for c in cnt])
        self.pn = self._args(i(self.n), self.it, self.nsub, d(dt), *map(ptr, (self.x, self.v, self.xp, self.fixed, self.x0, self.x1)))
        self.pd = self._args(i(self.m), *map(ptr, (self.x, self.X, self.T, self.Di, self.area, self.A, self.zone, self.D, self.H, self.F, self.S, self.L)))
        self.f = {k: ctypes.c_void_p(self.mod.get_function(k).kernel.ptr) for k in ("project", "nodes", "hurt")}
        self.run, self.nc = _launcher(), len(cnt)

    def _args(self, *a):
        self.keep.append(a)
        return (ctypes.c_void_p * len(a))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in a])

    def advance(self, st, dmg, n, x_end):
        cp = self.cp
        self.x0[:] = self.x
        self.x1.set(np.ascontiguousarray(x_end, float).ravel())
        self.S.fill(0); self.L.fill(0)
        self.nsub.value = n
        cp.cuda.get_current_stream().synchronize()
        r = self.run(ctypes.c_void_p(cp.cuda.driver.ctxGetCurrent()), n, st.substeps, ctypes.byref(self.it), self.nc,
                     self.f["project"], self.gp, self.pp, self.f["nodes"], (2 * self.n + 127) // 128, self.pn,
                     self.f["hurt"], (self.m + 127) // 128, self.pd)
        assert r == 0, f"cuLaunchKernel failed ({r})"
        S, L = self.S.get(), self.L.get()                         # waits for the launches
        st.x[:], st.v[:] = self.x.get().reshape(-1, 2), self.v.get().reshape(-1, 2)
        assert np.isfinite(st.x).all(), "XPBD diverged"
        inv = cp.asarray(np.argsort(self.perm))
        pull_damage(dmg, *(a.reshape(self.m, -1)[inv].ravel() for a in (self.D, self.H, self.F)))
        dmg.acc += S[4:6]
        st.substeps += n
        st.n_inverted += int(L[4])
        return int(L[4]), int(L[5])


def step_coupled(st, dmg, dt, n_sub=1, targets=None, coupled=False, n_iter=1):
    """damage_nb.step_coupled on the GPU, colored sweep."""
    assert not coupled and n_iter == 1
    g = getattr(st, "gpu", None)
    if g is None:
        g = st.gpu = _Gpu(st, dmg, dmg.pmat, dt / n_sub)
    assert abs(g.dt * n_sub / dt - 1) < 1e-12, "the substep must not change"
    return g.advance(st, dmg, n_sub, st.x if targets is None else targets)


def attach(module_):
    """Make experiments/e3_xpbd.run (which calls its step_coupled) use the GPU."""
    module_.step_coupled = step_coupled
