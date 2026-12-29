"""GPU port of the explicit FEM of sim/fem_explicit.py (CuPy, CUDA C, double precision): same velocity-Verlet steps, element
forces, element-bound critical step and damage updates, for the fibre crack band (default law, no ablation flags) and the
one-variable crack band (ScalarDamageNB). A drop-in for fem_explicit.advance: the state lives on the GPU between calls and
x, v and the damage arrays are copied back at the end of every call. Nodal forces are summed in the order of the CPU
loop, without fused multiply-add, so the two differ by the last digits of exp and sqrt only.
Usage: fem_gpu.attach(fem_explicit) before e3_fem.run; tests/test_fem_gpu.py (skipped without CuPy).

One step = five kernel launches: begin (new dt), drift (nodes), elem mode 0 (forces, old damage), kick (nodes), elem mode 1
(damage update, then forces with the new damage). The second force pass repeats the first where nothing changed.
"""
import numpy as np

SRC = r"""
typedef unsigned long long u64;
#define INF_ __longlong_as_double(0x7ff0000000000000LL)
__device__ inline double asd(u64 u) { return __longlong_as_double((long long)u); }
__device__ inline double crit(u64 u) { double w = asd(u); return w > 0.0 ? 2.0 / sqrt(w) : INF_; }

// S: 0 t, 1 dt, 2 frac, 3 max dt / dt_crit(end of step), 4 dissipated, 5 eroded, 6 min dt, 7 max dt
// L: 0 w2 of the first force pass, 1 w2 of the second, 2 steps, 3 done, 4 inverted, 5 newly eroded
extern "C" __global__ void begin(double *S, u64 *L, double T, double sf) {
  if (L[3]) return;
  if (S[1] > 0.0) S[3] = fmax(S[3], S[1] / crit(L[0]));
  if (!(T - S[0] > 1e-12 * T)) { L[3] = 1; S[1] = 0.0; return; }
  double step = sf * crit(L[1]);
  if (!(step > 0.0 && step < INF_)) { L[3] = 2; S[1] = 0.0; return; }   // the CPU code raises here
  S[1] = (T - S[0]) / ceil((T - S[0]) / step - 1e-9);
  S[0] += S[1]; S[2] = fmin(S[0] / T, 1.0);
  S[6] = fmin(S[6], S[1]); S[7] = fmax(S[7], S[1]);
  L[0] = 0; L[1] = 0; L[2]++;
}

__device__ inline double gather(int i, int d, const int *ptr, const int *idx, const double *fe) {
  double f = 0.0;
  for (int k = ptr[i]; k < ptr[i + 1]; k++) f += fe[2 * idx[k] + d];
  return f;
}

extern "C" __global__ void drift(int n, const double *S, const u64 *L, double T, double *x, double *v, const double *minv,
    const unsigned char *fixed, const double *x0, const double *x1, const int *ptr, const int *idx, const double *fe) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || L[3]) return;
  for (int d = 0; d < 2; d++) {
    int q = 2 * i + d;
    if (fixed[q]) { x[q] = x0[q] + S[2] * (x1[q] - x0[q]); v[q] = (x1[q] - x0[q]) / T; }
    else { double a = gather(i, d, ptr, idx, fe) * minv[q]; v[q] += 0.5 * S[1] * a; x[q] += S[1] * v[q]; }
  }
}

extern "C" __global__ void kick(int n, const double *S, const u64 *L, double *v, const double *minv,
    const unsigned char *fixed, const int *ptr, const int *idx, const double *fe) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || L[3]) return;
  for (int d = 0; d < 2; d++) if (!fixed[2 * i + d]) v[2 * i + d] += 0.5 * S[1] * (gather(i, d, ptr, idx, fe) * minv[2 * i + d]);
}

// rubber (sim/material.rubber): K2 < 0 carries C2 = -K2 of the Mooney term C2 (I2 - 3), I2 = t / J^2 + J^2, t = F : F
__device__ inline double mooney(double t, double J) { return K2 < 0.0 ? -K2 * (t / (J * J) + J * J - 3.0) : 0.0; }
__device__ inline void mooney_P(const double *F, double t, double J, double s, double *P) {
  if (K2 >= 0.0) return;
  double j2 = J * J, a = -2.0 * K2 / j2, b = -2.0 * K2 * (j2 - t / j2) / J;
  P[0] += s * (a * F[0] + b * F[3]); P[1] += s * (a * F[1] - b * F[2]); P[2] += s * (a * F[2] - b * F[1]); P[3] += s * (a * F[3] + b * F[0]);
}

__device__ double psi_f_un(double E) { return MU * K1 / (2.0 * K2) * (exp(K2 * E * E) - 1.0); }          // as damage_nb._psi_f
__device__ double s_of(double E) { return MU * K1 * E * exp(fmin(K2 * E * E, 60.0)); }                    // as damage_nb._s

// width of element e along the largest principal stretch direction, as damage_nb._update
__device__ double width(const double *X, int i0, int i1, int i2, double c00, double c11, double c01) {
  double lmax = 0.5 * (c00 + c11) + sqrt(0.25 * (c00 - c11) * (c00 - c11) + c01 * c01), n0, n1;
  if (c00 >= c11) { n0 = lmax - c11; n1 = c01; } else { n0 = c01; n1 = lmax - c00; }
  double r = sqrt(n0 * n0 + n1 * n1);
  if (r > 0.0) { n0 /= r; n1 /= r; } else { n0 = 0.0; n1 = 1.0; }
  double p0 = X[2*i0]*n0 + X[2*i0+1]*n1, p1 = X[2*i1]*n0 + X[2*i1+1]*n1, p2 = X[2*i2]*n0 + X[2*i2+1]*n1;
  return fmax(fmax(p0, p1), p2) - fmin(fmin(p0, p1), p2);
}

// per element: DD (m,12) = d0 d1 Df0 Df1 | kappa tau_u  or  chi0 chi1 | Eon0 Eon1 | son0 son1 ; HH (m,6) = h0 h1 Y00 Y01 Es0 Es1
// FL (m,6) = alive on0 on1 over0 over1 mode(0|1 packed)
__device__ void damage(int e, const double *F, const double *a, const double *X, int i0, int i1, int i2, double area,
    unsigned char zone, double *D, double *H, unsigned char *fl, double *S, u64 *L) {
  double J = F[0] * F[3] - F[1] * F[2];
  if (J <= 0.0) return;
  double c00 = F[0]*F[0] + F[2]*F[2], c11 = F[1]*F[1] + F[3]*F[3], c01 = F[0]*F[1] + F[2]*F[3];
  double I1 = c00 + c11 + 1.0 / (J * J), psi_m = 0.5 * MU * (I1 - 3.0) + mooney(c00 + c11, J), E[2], pf[2];
  for (int i = 0; i < 2; i++) {
    double fa0 = F[0]*a[2*i] + F[1]*a[2*i+1], fa1 = F[2]*a[2*i] + F[3]*a[2*i+1];
    E[i] = KAP * I1 + (1.0 - 3.0 * KAP) * (fa0*fa0 + fa1*fa1) - 1.0;
    pf[i] = E[i] > 0.0 ? MU * K1 / (2.0 * K2) * (exp(fmin(K2 * E[i] * E[i], 60.0)) - 1.0) : 0.0;
  }
#if SCALAR
  double psi0 = psi_m; for (int i = 0; i < 2; i++) if (E[i] > 0.0) psi0 += pf[i];
  double tau0 = sqrt(2.0 * PSI_ON);
  if (zone && !fl[1] && psi0 >= PSI_ON) {
    double h = width(X, i0, i1, i2, c00, c11, c01), tu = 2.0 * GF / (h * tau0);
    bool over = tu < (1.0 + ES_MIN) * tau0;
    D[5] = over ? (1.0 + ES_MIN) * tau0 : tu; H[0] = h; fl[3] = over; H[2] = 0.5 * tau0 * D[5]; H[4] = 0.0; fl[1] = 1;
  }
  if (!fl[1]) return;
  D[4] = fmax(D[4], psi0);
  double tau = sqrt(2.0 * D[4]), keep = tau0 * (D[5] - tau) / ((D[5] - tau0) * tau);
  double d = fmax(1.0 - fmin(fmax(keep, 0.0), 1.0), D[0]);
  if (d > D[0]) { atomicAdd(&S[4], area * psi0 * (d - D[0])); D[2] += psi0 * (d - D[0]); D[0] = d; }
  if (d >= 1.0) { fl[0] = 0; atomicAdd(&L[5], (u64)1); }
#else
  double hm = -1.0;
  for (int i = 0; i < 2; i++) {
    bool rupt = zone && E[i] >= E0, inter = zone && I1 - 3.0 >= C0 && E[i] > 0.0;
    if (fl[1 + i] || !(rupt || inter)) continue;
    if (hm < 0.0) hm = width(X, i0, i1, i2, c00, c11, c01);
    double Eon = rupt ? fmin(E[i], E0) : E[i], y0 = psi_f_un(Eon), s0 = s_of(Eon), es = (0.5 * GF / hm - y0) / s0;
    fl[3 + i] = es < ES_MIN; es = fmax(es, ES_MIN);
    D[6 + i] = Eon; D[8 + i] = s0; H[2 + i] = y0; H[4 + i] = es; H[i] = hm; D[4 + i] = Eon;
    fl[5] |= (rupt ? 1 : 2) << (4 * i); fl[1 + i] = 1;
  }
  double psi0 = psi_m + pf[0] + pf[1], psi = psi_m; bool damaged = false;
  for (int i = 0; i < 2; i++) {
    if (fl[1 + i]) {
      damaged = true;
      D[4 + i] = fmax(D[4 + i], E[i]);
      double keep = D[8 + i] / s_of(D[4 + i]) * exp(-(D[4 + i] - D[6 + i]) / H[4 + i]), d = 1.0 - fmin(fmax(keep, 0.0), 1.0);
      if (d > D[i]) { atomicAdd(&S[4], area * pf[i] * (d - D[i])); D[2 + i] += pf[i] * (d - D[i]); D[i] = d; }
    }
    psi += (1.0 - D[i]) * pf[i];
  }
  if (damaged && psi0 > 1e-12 && psi < EPS_ER * psi0) { atomicAdd(&S[5], area * psi); fl[0] = 0; atomicAdd(&L[5], (u64)1); }
#endif
}

// mode 0: forces with the damage of the start of the step; 1: damage update, then forces; 2: forces only (initial state)
extern "C" __global__ void elem(int m, int mode, double *S, u64 *L, const double *x, const double *X, const int *T, const double *Di,
    const double *area, const double *A, const double *lam, const unsigned char *zone, double *DD, double *HH, unsigned char *FL, double *fe) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= m || (L[3] && mode != 2)) return;
  double *f_ = fe + 6 * e, *D = DD + 12 * e, *H_ = HH + 6 * e; unsigned char *fl = FL + 6 * e;
  if (!fl[0]) { for (int q = 0; q < 6; q++) f_[q] = 0.0; return; }
  int i0 = T[3*e], i1 = T[3*e+1], i2 = T[3*e+2]; const double *a = A + 4 * e, *B = Di + 4 * e; double F[4];
  for (int r = 0; r < 2; r++) {
    double d1 = x[2*i1+r] - x[2*i0+r], d2 = x[2*i2+r] - x[2*i0+r];
    F[2*r] = d1 * B[0] + d2 * B[2]; F[2*r+1] = d1 * B[1] + d2 * B[3];
  }
  if (mode == 1) { damage(e, F, a, X, i0, i1, i2, area[e], zone[e], D, H_, fl, S, L); if (!fl[0]) { for (int q = 0; q < 6; q++) f_[q] = 0.0; return; } }
  double J = F[0] * F[3] - F[1] * F[2];
  if (J <= 0.0) { for (int q = 0; q < 6; q++) f_[q] = 0.0; if (mode == 0) atomicAdd(&L[4], (u64)1); return; }
#if SCALAR
  double sm = 1.0 - D[0], sf[2] = {sm, sm};
#else
  double sm = 1.0, sf[2] = {1.0 - D[0], 1.0 - D[1]};
#endif
  double iJ3 = 1.0 / (J * J * J), I1 = F[0]*F[0] + F[1]*F[1] + F[2]*F[2] + F[3]*F[3] + 1.0 / (J * J);
  double g[4] = {2.0*F[0] - 2.0*F[3]*iJ3, 2.0*F[1] + 2.0*F[2]*iJ3, 2.0*F[2] + 2.0*F[1]*iJ3, 2.0*F[3] - 2.0*F[0]*iJ3}, P[4];
  for (int q = 0; q < 4; q++) P[q] = sm * (0.5 * MU * g[q]);
  double t = I1 - 1.0 / (J * J);
  mooney_P(F, t, J, sm, P);
  // tangent bound (fem_explicit._tangent_ws with bound = True)
  double co[4] = {F[3], -F[2], -F[1], F[0]}, c3 = 2.0 / (J*J*J), c4 = 6.0 / (J*J*J*J), H1[4][4], H[4][4], b = 1.0 - 3.0 * KAP;
  for (int p = 0; p < 4; p++) for (int q = 0; q < 4; q++) H1[p][q] = c4 * co[p] * co[q] + (p == q ? 2.0 : 0.0);
  H1[0][3] -= c3; H1[3][0] -= c3; H1[1][2] += c3; H1[2][1] += c3;
  for (int p = 0; p < 4; p++) for (int q = 0; q < 4; q++) H[p][q] = sm * 0.5 * MU * H1[p][q];
  if (K2 < 0.0) {
    double j2 = J * J, dc = -sm * K2 * (2.0 * J - 2.0 * t / (j2 * J));
    for (int p = 0; p < 4; p++) for (int q = 0; q < 4; q++)
      H[p][q] -= sm * K2 * ((6.0 * t / (j2 * j2) + 2.0) * co[p] * co[q] - 2.0 * c3 * (F[p] * co[q] + co[p] * F[q]) + (p == q ? 2.0 / j2 : 0.0));
    H[0][3] += dc; H[3][0] += dc; H[1][2] -= dc; H[2][1] -= dc;
  }
  for (int k = 0; k < 2; k++) {
    double a0 = a[2*k], a1 = a[2*k+1], fa0 = F[0]*a0 + F[1]*a1, fa1 = F[2]*a0 + F[3]*a1;
    double E = KAP * I1 + b * (fa0*fa0 + fa1*fa1) - 1.0;
    if (E > 0.0) {
      double c = MU * K1 * E * exp(fmin(K2 * E * E, 60.0)), b2 = 2.0 * b;
      P[0] += sf[k] * (c * (KAP * g[0] + b2 * fa0 * a0)); P[1] += sf[k] * (c * (KAP * g[1] + b2 * fa0 * a1));
      P[2] += sf[k] * (c * (KAP * g[2] + b2 * fa1 * a0)); P[3] += sf[k] * (c * (KAP * g[3] + b2 * fa1 * a1));
    }
    if (sf[k] == 0.0) continue;
    double Eb = fmax(E, 0.0), ex = exp(fmin(K2 * Eb * Eb, 60.0)), d1 = MU * K1 * Eb * ex, d2 = MU * K1 * (1.0 + 2.0 * K2 * Eb * Eb) * ex;
    double g4[4] = {2*fa0*a0, 2*fa0*a1, 2*fa1*a0, 2*fa1*a1}, gE[4], av[2] = {a0, a1};
    for (int p = 0; p < 4; p++) gE[p] = KAP * (2.0 * F[p] - c3 * co[p]) + b * g4[p];
    for (int p = 0; p < 4; p++) for (int q = 0; q < 4; q++)
      H[p][q] += sf[k] * (d2 * gE[p] * gE[q] + d1 * (KAP * H1[p][q] + b * (p / 2 == q / 2 ? 2.0 * av[p % 2] * av[q % 2] : 0.0)));
  }
  double H2[4][4], tr = 0.0;
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0.0; for (int k = 0; k < 4; k++) s += H[i][k] * H[k][j]; H2[i][j] = s; }
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0.0; for (int k = 0; k < 4; k++) s += H2[i][k] * H2[k][j]; tr += s * s; }
  double w2 = 3.0 * lam[e] * pow(tr, 0.125) / RHO;
  atomicMax(&L[mode == 0 ? 0 : 1], (u64)__double_as_longlong(w2));   // w2 >= 0: the bit patterns are ordered as the numbers
  for (int i = 0; i < 2; i++) {
    double g1 = area[e] * (P[2*i] * B[0] + P[2*i+1] * B[1]), g2 = area[e] * (P[2*i] * B[2] + P[2*i+1] * B[3]);
    f_[2 + i] = -g1; f_[4 + i] = -g2; f_[i] = g1 + g2;
  }
}
"""


def push_damage(dmg):
    """Damage state as the device arrays DD, HH, FL of the kernels."""
    import cupy as cp
    z = np.zeros(len(dmg.T))
    mid = (dmg.kappa, dmg.tau_u) if dmg.scalar else (dmg.chi[:, 0], dmg.chi[:, 1])
    f8 = lambda a: cp.asarray(np.ascontiguousarray(np.nan_to_num(np.stack(a, 1)), float).ravel())  # noqa: E731
    fl = np.stack([dmg.alive, *dmg.on_f.T, *dmg.oversized.T, dmg.mode[:, 0] + 16 * dmg.mode[:, 1]], 1)
    return (f8([*dmg.d_f.T, *dmg.D_f.T, *mid, *dmg.E_on.T, *dmg.s_on.T, z, z]), f8([*dmg.h.T, *dmg.Y0.T, *dmg.Es.T]),
            cp.asarray(np.ascontiguousarray(fl, np.uint8).ravel()))


def pull_damage(dmg, DD, HH, FL):
    """Copy the device arrays back into the damage object (the sums dissipated / eroded are added by the caller)."""
    D, H, F = DD.get().reshape(-1, 12), HH.get().reshape(-1, 6), FL.get().reshape(-1, 6)
    dmg.d_f[:], dmg.D_f[:], dmg.alive[:], dmg.on_f[:] = D[:, :2], D[:, 2:4], F[:, 0], F[:, 1:3]
    on = dmg.on_f
    for a, b in ((dmg.h, H[:, :2]), (dmg.Y0, H[:, 2:4]), (dmg.Es, H[:, 4:6]), (dmg.s_on, 0 * H[:, :2] if dmg.scalar else D[:, 8:10])):
        a[on] = b[on]
    dmg.oversized[:] = F[:, 3:5]
    if dmg.scalar:
        dmg.kappa[:] = D[:, 4]; dmg.tau_u[on[:, 0]] = D[on[:, 0], 5]
    else:
        dmg.chi[:], dmg.mode[:, 0], dmg.mode[:, 1] = D[:, 4:6], F[:, 5] & 15, F[:, 5] >> 4
        dmg.E_on[on] = D[:, 6:8][on]


def module(p, dmg, rho, extra=""):
    """The kernels compiled for one material and damage law."""
    import cupy as cp
    pd = dmg.pd
    assert dmg.scalar in (False, True) and dmg.h_ref == 0.0 and pd.regularise and not pd.instant and not pd.budget and (p["k2"] > 0 or p["k1"] == 0) \
        and pd.tau_c <= 0 and pd.dd_max >= 1.0 and pd.band == 1.0 and (dmg.e0_scale == 1.0).all(), "law not ported"
    c = dict(MU=p["mu"], K1=p["k1"], K2=p["k2"], KAP=p["kappa"], RHO=rho, GF=pd.Gf, ES_MIN=pd.es_min, EPS_ER=pd.eps_er,
             E0=pd.E0, C0=pd.c0, PSI_ON=dmg.psi_on)
    head = "".join(f"#define {k} {'INF_' if np.isinf(v) else repr(float(v))}\n" for k, v in c.items())
    return cp.RawModule(code=f"#define SCALAR {int(dmg.scalar)}\n{head}{SRC}{extra}", options=("-fmad=false",))


class Gpu:
    """State of one run on the GPU."""

    def __init__(self, st, dmg):
        import cupy as cp
        self.cp, self.n, self.m = cp, len(st.x), len(st.T)
        mod = module(st.params, dmg, st.rho)
        self.k = {n: mod.get_function(n) for n in ("begin", "drift", "kick", "elem")}
        corner = st.T.ravel()                                            # node of every element corner, in element order
        order = np.argsort(corner, kind="stable")
        ptr = np.concatenate([[0], np.cumsum(np.bincount(corner, minlength=self.n))])
        f8 = lambda a: cp.asarray(np.ascontiguousarray(a, float).ravel())  # noqa: E731
        i4 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int32).ravel())  # noqa: E731
        u1 = lambda a: cp.asarray(np.ascontiguousarray(a, np.uint8).ravel())  # noqa: E731
        self.ptr, self.idx, self.T = i4(ptr), i4(order), i4(st.T)
        self.x, self.v, self.minv, self.fixed = f8(st.x), f8(st.v), f8(st.minv), u1(st.fixed)
        self.X, self.Di, self.area, self.A, self.lam, self.zone = f8(dmg.X), f8(st.Dm_inv), f8(st.area), f8(st.A), f8(st.lam_gam), u1(dmg.zone)
        self.D, self.H, self.F = push_damage(dmg)
        self.fe, self.S, self.L = cp.zeros(6 * self.m), cp.zeros(8), cp.zeros(8, cp.uint64)
        self._elem(2)

    def _go(self, name, n, args, block=128):
        self.k[name](((n + block - 1) // block,), (block,), args)

    def _elem(self, mode):
        i = self.cp.int32
        self._go("elem", self.m, (i(self.m), i(mode), self.S, self.L, self.x, self.X, self.T, self.Di, self.area, self.A, self.lam,
                                  self.zone, self.D, self.H, self.F, self.fe))

    def advance(self, st, dmg, t_span, x_end, sf, guess):
        cp = self.cp
        S = np.zeros(8); S[6] = np.inf
        L = self.L.get(); L[2:] = 0                                        # keeps L[1]: w2 of the current state
        self.S.set(S); self.L.set(L)
        x0, x1 = self.x.copy(), cp.asarray(np.ascontiguousarray(x_end, float).ravel())
        n, T, s = cp.int32(self.n), cp.float64(t_span), cp.float64(sf)
        chunk = guess
        while True:
            for _ in range(chunk):
                self.k["begin"]((1,), (1,), (self.S, self.L, T, s))
                self._go("drift", self.n, (n, self.S, self.L, T, self.x, self.v, self.minv, self.fixed, x0, x1, self.ptr, self.idx, self.fe))
                self._elem(0)
                self._go("kick", self.n, (n, self.S, self.L, self.v, self.minv, self.fixed, self.ptr, self.idx, self.fe))
                self._elem(1)
            L = self.L.get()
            if L[3]:
                break
            assert np.isfinite(float(self.S[0])), "explicit FEM diverged"
            chunk = max(16, guess // 16)
        if L[3] == 2:
            raise ValueError("explicit FEM diverged: no finite critical step; use a smaller sf")
        S = self.S.get()
        st.x[:], st.v[:] = self.x.get().reshape(-1, 2), self.v.get().reshape(-1, 2)
        assert np.isfinite(st.x).all(), "explicit FEM diverged"
        pull_damage(dmg, self.D, self.H, self.F)
        dmg.acc += S[4:6]
        st.n_inverted += int(L[4]); st.steps += int(L[2]); st.t += t_span
        st.dt_ratio_max, st.dt_min, st.dt_max = max(st.dt_ratio_max, S[3]), min(st.dt_min, S[6]), max(st.dt_max, S[7])
        return int(L[2])


def advance(st, dmg, t_span, targets=None, update=True, sf=0.8, dt_fixed=0.0):
    """fem_explicit.advance on the GPU (damage always updated, dt from the element bound)."""
    assert update and dt_fixed == 0.0
    g = getattr(st, "gpu", None)
    if g is None:
        g, st.gpu_guess = Gpu(st, dmg), 256
        st.gpu = g
    n = g.advance(st, dmg, t_span, st.x if targets is None else targets, sf, st.gpu_guess)
    st.gpu_guess = int(1.02 * n) + 2
    return n


def attach(fem):
    """Make e3_fem.run (which calls fem.advance) use the GPU."""
    fem.advance = advance
