// 100% BLIND FP64 Progressive Multi-Quadrant Variable-Projection (xo, zo) Fitter!
// Tests how many bits of (xo, zo) are recovered purely from continuous C (world_c0.bin or world_c.bin), ZERO ground truth!
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <omp.h>

static inline double smooth5(double t) { return t*t*t*(t*(t*6.0 - 15.0) + 10.0); }
static inline double dsmooth5(double t) { return 30.0*t*t*(t - 1.0)*(t - 1.0); }

static double circ_err(double a, double b) {
    double d = fmod(a - b, 1.0);
    if (d > 0.5) d -= 1.0;
    if (d < -0.5) d += 1.0;
    return d;
}

struct OctGrid {
    double lac, w, xo, zo;
    int ix0, iz0, nx, nz, offset;
};

struct VPModel {
    std::vector<OctGrid> octs;
    int n_params = 0, x0, z0, W, step;

    void setup(int x0_, int z0_, int W_, int step_, int oct_lo, int oct_hi,
               const double *init_xo, const double *init_zo) {
        static const double AMPS[9] = {1,1,2,2,2,1,1,1,1};
        const double base_amp = 1.5 * (256.0 / 511.0);
        const double FB = 337.0 / 331.0;
        x0 = x0_; z0 = z0_; W = W_; step = step_;
        octs.clear(); n_params = 0;
        double xmin = x0, xmax = x0 + (W - 1) * step;
        double zmin = z0, zmax = z0 + (W - 1) * step;
        for (int i = oct_lo; i < oct_hi; i++) {
            double lacA = ldexp(1.0, i - 9);
            double w = base_amp * AMPS[i] * ldexp(1.0, -i);
            for (int side = 0; side < 2; side++) {
                OctGrid g;
                g.lac = lacA * (side ? FB : 1.0);
                g.w = w;
                g.xo = fmod(init_xo[2*i + side] + 10.0, 1.0);
                g.zo = fmod(init_zo[2*i + side] + 10.0, 1.0);
                g.ix0 = (int)floor(xmin * g.lac) - 1;
                int ix1 = (int)floor(xmax * g.lac) + 3;
                g.iz0 = (int)floor(zmin * g.lac) - 1;
                int iz1 = (int)floor(zmax * g.lac) + 3;
                g.nx = ix1 - g.ix0 + 1; g.nz = iz1 - g.iz0 + 1;
                g.offset = n_params;
                n_params += 3 * g.nx * g.nz;
                octs.push_back(g);
            }
        }
    }

    void wrap_phase(int oi, std::vector<double> &p) {
        auto &g = octs[oi];
        int sx = (int)floor(g.xo), sz = (int)floor(g.zo);
        if (sx == 0 && sz == 0) return;
        g.xo -= sx; g.zo -= sz;
        std::vector<double> tmp(3 * g.nx * g.nz, 0.0);
        for (int lz = 0; lz < g.nz; lz++) {
            int oz = lz + sz; if (oz < 0 || oz >= g.nz) continue;
            for (int lx = 0; lx < g.nx; lx++) {
                int ox = lx + sx; if (ox < 0 || ox >= g.nx) continue;
                for (int c = 0; c < 3; c++)
                    tmp[3*(lz*g.nx+lx)+c] = p[g.offset + 3*(oz*g.nx+ox)+c];
            }
        }
        std::copy(tmp.begin(), tmp.end(), p.begin() + g.offset);
    }

    void forward(const std::vector<double> &p, std::vector<double> &y) const {
        y.assign((size_t)W * W, 0.0);
        #pragma omp parallel for schedule(static)
        for (int iz = 0; iz < W; iz++) {
            double z = z0 + iz * step;
            for (int ix = 0; ix < W; ix++) {
                double x = x0 + ix * step, sum = 0.0;
                for (const auto &g : octs) {
                    double px = x * g.lac + g.xo, pz = z * g.lac + g.zo;
                    int gx = (int)floor(px), gz = (int)floor(pz);
                    double fx = px - gx, fz = pz - gz;
                    double u = smooth5(fx), v = smooth5(fz);
                    double wx0 = 1.0-u, wx1 = u, wz0 = 1.0-v, wz1 = v;
                    const double *q00 = &p[g.offset + 3*((gz-g.iz0)*g.nx + (gx-g.ix0))];
                    const double *q10 = q00 + 3, *q01 = q00 + 3*g.nx, *q11 = q01 + 3;
                    double c00 = q00[0]*fx + q00[1]*fz + q00[2];
                    double c10 = q10[0]*(fx-1) + q10[1]*fz + q10[2];
                    double c01 = q01[0]*fx + q01[1]*(fz-1) + q01[2];
                    double c11 = q11[0]*(fx-1) + q11[1]*(fz-1) + q11[2];
                    sum += g.w * ((wx0*c00 + wx1*c10)*wz0 + (wx0*c01 + wx1*c11)*wz1);
                }
                y[(size_t)iz * W + ix] = sum;
            }
        }
    }

    void adjoint(const std::vector<double> &r, std::vector<double> &gp) const {
        gp.assign(n_params, 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int oi = 0; oi < (int)octs.size(); oi++) {
            const auto &g = octs[oi];
            for (int iz = 0; iz < W; iz++) {
                double pz = (z0 + iz*step)*g.lac + g.zo;
                int gz = (int)floor(pz); double fz = pz-gz, v = smooth5(fz), wz0=1.0-v, wz1=v;
                int lz = gz - g.iz0;
                for (int ix = 0; ix < W; ix++) {
                    double rw = r[(size_t)iz*W + ix] * g.w;
                    double px = (x0 + ix*step)*g.lac + g.xo;
                    int gx = (int)floor(px); double fx = px-gx, u = smooth5(fx), wx0=1.0-u, wx1=u;
                    int lx = gx - g.ix0;
                    double *q00 = &gp[g.offset + 3*(lz*g.nx + lx)];
                    double *q10 = q00 + 3, *q01 = q00 + 3*g.nx, *q11 = q01 + 3;
                    double w00=rw*wx0*wz0, w10=rw*wx1*wz0, w01=rw*wx0*wz1, w11=rw*wx1*wz1;
                    q00[0]+=w00*fx; q00[1]+=w00*fz; q00[2]+=w00;
                    q10[0]+=w10*(fx-1); q10[1]+=w10*fz; q10[2]+=w10;
                    q01[0]+=w01*fx; q01[1]+=w01*(fz-1); q01[2]+=w01;
                    q11[0]+=w11*(fx-1); q11[1]+=w11*(fz-1); q11[2]+=w11;
                }
            }
        }
    }

    void compute_diag(std::vector<double> &diag) const {
        diag.assign(n_params, 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int oi = 0; oi < (int)octs.size(); oi++) {
            const auto &g = octs[oi]; double w2 = g.w*g.w;
            for (int iz = 0; iz < W; iz++) {
                double pz = (z0 + iz*step)*g.lac + g.zo;
                int gz = (int)floor(pz); double fz = pz-gz, v = smooth5(fz), wz0=1.0-v, wz1=v;
                int lz = gz - g.iz0;
                for (int ix = 0; ix < W; ix++) {
                    double px = (x0 + ix*step)*g.lac + g.xo;
                    int gx = (int)floor(px); double fx = px-gx, u = smooth5(fx), wx0=1.0-u, wx1=u;
                    int lx = gx - g.ix0;
                    double *q00 = &diag[g.offset + 3*(lz*g.nx + lx)];
                    double *q10 = q00 + 3, *q01 = q00 + 3*g.nx, *q11 = q01 + 3;
                    double s00=w2*wx0*wx0*wz0*wz0, s10=w2*wx1*wx1*wz0*wz0, s01=w2*wx0*wx0*wz1*wz1, s11=w2*wx1*wx1*wz1*wz1;
                    q00[0]+=s00*fx*fx; q00[1]+=s00*fz*fz; q00[2]+=s00;
                    q10[0]+=s10*(fx-1)*(fx-1); q10[1]+=s10*fz*fz; q10[2]+=s10;
                    q01[0]+=s01*fx*fx; q01[1]+=s01*(fz-1)*(fz-1); q01[2]+=s01;
                    q11[0]+=s11*(fx-1)*(fx-1); q11[1]+=s11*(fz-1)*(fz-1); q11[2]+=s11;
                }
            }
        }
    }

    void phase_grad(const std::vector<double> &p, const std::vector<double> &res,
                    std::vector<double> &gxo, std::vector<double> &gzo) const {
        int no = (int)octs.size();
        gxo.assign(no, 0.0); gzo.assign(no, 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int oi = 0; oi < no; oi++) {
            const auto &g = octs[oi]; double gxs = 0, gzs = 0;
            for (int iz = 0; iz < W; iz++) {
                double pz = (z0 + iz*step)*g.lac + g.zo;
                int gz = (int)floor(pz); double fz = pz-gz, v = smooth5(fz), dv = dsmooth5(fz), wz0=1.0-v, wz1=v;
                int lz = gz - g.iz0;
                for (int ix = 0; ix < W; ix++) {
                    double px = (x0 + ix*step)*g.lac + g.xo;
                    int gx = (int)floor(px); double fx = px-gx, u = smooth5(fx), du = dsmooth5(fx), wx0=1.0-u, wx1=u;
                    int lx = gx - g.ix0;
                    const double *q00 = &p[g.offset + 3*(lz*g.nx + lx)];
                    const double *q10 = q00 + 3, *q01 = q00 + 3*g.nx, *q11 = q01 + 3;
                    double c00 = q00[0]*fx + q00[1]*fz + q00[2];
                    double c10 = q10[0]*(fx-1) + q10[1]*fz + q10[2];
                    double c01 = q01[0]*fx + q01[1]*(fz-1) + q01[2];
                    double c11 = q11[0]*(fx-1) + q11[1]*(fz-1) + q11[2];
                    double dPx = g.w * ((du*(c10-c00) + wx0*q00[0] + wx1*q10[0])*wz0 +
                                        (du*(c11-c01) + wx0*q01[0] + wx1*q11[0])*wz1);
                    double dPz = g.w * (dv*((wx0*c01+wx1*c11) - (wx0*c00+wx1*c10)) +
                                        (wx0*q00[1]+wx1*q10[1])*wz0 + (wx0*q01[1]+wx1*q11[1])*wz1);
                    double rv = res[(size_t)iz*W + ix];
                    gxs += rv * dPx; gzs += rv * dPz;
                }
            }
            gxo[oi] = gxs; gzo[oi] = gzs;
        }
    }

    double solve_pcg(const std::vector<double> &y_obs, const std::vector<double> &lam,
                     int max_iter, std::vector<double> &p) const {
        if ((int)p.size() != n_params) p.assign(n_params, 0.0);
        std::vector<double> diag, minv(n_params);
        compute_diag(diag);
        for (int i = 0; i < n_params; i++) minv[i] = 1.0 / (diag[i] + lam[i] + 1e-12);
        std::vector<double> b, Ap, ty, r(n_params), z(n_params), d(n_params), Ad;
        adjoint(y_obs, b);
        forward(p, ty);
        adjoint(ty, Ap);
        double rz = 0, bn2 = 0;
        for (int i = 0; i < n_params; i++) {
            r[i] = b[i] - (Ap[i] + lam[i]*p[i]);
            z[i] = minv[i]*r[i]; d[i] = z[i];
            rz += r[i]*z[i]; bn2 += b[i]*b[i];
        }
        for (int it = 0; it < max_iter; it++) {
            forward(d, ty); adjoint(ty, Ad);
            double dAd = 0;
            for (int i = 0; i < n_params; i++) { Ad[i] += lam[i]*d[i]; dAd += d[i]*Ad[i]; }
            if (dAd < 1e-30) break;
            double alpha = rz / dAd, rzn = 0, r2 = 0;
            for (int i = 0; i < n_params; i++) {
                p[i] += alpha*d[i]; r[i] -= alpha*Ad[i];
                z[i] = minv[i]*r[i]; rzn += r[i]*z[i]; r2 += r[i]*r[i];
            }
            if (r2 < 1e-13 * (bn2 + 1e-30)) break;
            double beta = rzn / rz;
            for (int i = 0; i < n_params; i++) d[i] = z[i] + beta*d[i];
            rz = rzn;
        }
        forward(p, ty);
        double mse = 0;
        for (size_t i = 0; i < y_obs.size(); i++) { double e = ty[i] - y_obs[i]; mse += e*e; }
        return mse / y_obs.size();
    }
};

// Optimize active octaves with Adam on (xo, zo)
static double run_stage(VPModel &m, const std::vector<double> &y_obs, const std::vector<double> &lam,
                        std::vector<double> &p, int n_it, int pcg_first, int pcg_step,
                        double lr_hi, double lr_lo, int only_from_oi = 0) {
    int no = (int)m.octs.size();
    std::vector<double> mx(no, 0), vx(no, 0), mz(no, 0), vz(no, 0), yp, res, gxo, gzo;
    double mse = 0;
    for (int it = 1; it <= n_it; it++) {
        mse = m.solve_pcg(y_obs, lam, (it == 1 ? pcg_first : pcg_step), p);
        m.forward(p, yp);
        res.resize(y_obs.size());
        for (size_t i = 0; i < y_obs.size(); i++) res[i] = yp[i] - y_obs[i];
        m.phase_grad(p, res, gxo, gzo);
        double t = (double)(it - 1) / std::max(1, n_it - 1);
        double lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + cos(M_PI * t));
        double b1 = 0.85, b2 = 0.99;
        for (int oi = only_from_oi; oi < no; oi++) {
            mx[oi] = b1*mx[oi] + (1-b1)*gxo[oi]; vx[oi] = b2*vx[oi] + (1-b2)*gxo[oi]*gxo[oi];
            mz[oi] = b1*mz[oi] + (1-b1)*gzo[oi]; vz[oi] = b2*vz[oi] + (1-b2)*gzo[oi]*gzo[oi];
            m.octs[oi].xo -= lr * (mx[oi]/(1-pow(b1,it))) / (sqrt(vx[oi]/(1-pow(b2,it))) + 1e-12);
            m.octs[oi].zo -= lr * (mz[oi]/(1-pow(b1,it))) / (sqrt(vz[oi]/(1-pow(b2,it))) + 1e-12);
            m.wrap_phase(oi, p);
        }
    }
    return mse;
}

int main(int argc, char **argv) {
    const char *bin_path = (argc > 1) ? argv[1] : "world_c0.bin";
    const int W_full = 1024;
    std::vector<float> cf(W_full * W_full);
    FILE *f = fopen(bin_path, "rb");
    if (!f || fread(cf.data(), sizeof(float), cf.size(), f) != cf.size()) return 1;
    fclose(f);
    printf("Running 100%% BLIND multi-quadrant (xo, zo) fitter on %s\n", bin_path);

    // Ground truth ONLY for reporting error!
    double true_A_xo[9] = {0.78869338, 0.74372015, 0.62797794, 0.61678023, 0.56794373, 0.95997477, 0.17429788, 0.51479850, 0.78902726};
    double true_A_zo[9] = {0.37084349, 0.69238409, 0.66120045, 0.58517781, 0.90937644, 0.21483988, 0.22045159, 0.51000307, 0.87058998};
    double true_B_xo[9] = {0.34338713, 0.17664737, 0.31053368, 0.06231409, 0.74884539, 0.90577789, 0.61056630, 0.82301442, 0.48489872};
    double true_B_zo[9] = {0.95487359, 0.05998578, 0.80052582, 0.99891820, 0.52490692, 0.08167893, 0.10288512, 0.93180273, 0.69671321};

    double xos[18], zos[18];
    for (int i = 0; i < 18; i++) { xos[i] = 0.25; zos[i] = 0.25; }

    // Progressive stages k = 3, 4, 5, 6 (with 4-quadrant screen for each new octave pair!)
    // Notice: for k=3..6, each octave pair has 16..128 cells -> super crisp phase acquisition!
    const double qx[4] = {0.15, 0.65, 0.15, 0.65};
    const double qz[4] = {0.15, 0.15, 0.65, 0.65};
    static const double REM_SIG[9] = {0.30, 0.18, 0.08, 0.025, 0.0095, 0.0046, 0.0023, 0.0010, 0.0001};

    for (int k = 3; k <= 6; k++) {
        int step = (k == 3) ? 8 : (k == 4 ? 4 : 2);
        int W = W_full / step;
        std::vector<double> y_obs(W * W);
        for (int iz = 0; iz < W; iz++) for (int ix = 0; ix < W; ix++)
            y_obs[iz*W + ix] = cf[(iz*step)*W_full + (ix*step)];
        double sig2 = REM_SIG[k] * REM_SIG[k];

        // Screen 4 quadrant starts for A_k (with B_k at 0.25), then 4 for B_k!
        double best_mse = 1e99, best_ax = 0.25, best_az = 0.25, best_bx = 0.25, best_bz = 0.25;
        for (int qa = 0; qa < 4; qa++) {
            xos[2*k] = qx[qa]; zos[2*k] = qz[qa];
            xos[2*k+1] = qx[(qa+1)&3]; zos[2*k+1] = qz[(qa+1)&3];
            VPModel m;
            m.setup(-512, -512, W, step, 0, k + 1, xos, zos);
            std::vector<double> lam(m.n_params), p(m.n_params, 0.0);
            for (int i = 0; i < m.n_params; i += 3) { lam[i]=sig2/0.45; lam[i+1]=sig2/0.45; lam[i+2]=sig2/0.08; }
            double mse = run_stage(m, y_obs, lam, p, 20, 120, 25, 0.05, 0.02, 2*k);
            if (mse < best_mse) {
                best_mse = mse;
                best_ax = m.octs[2*k].xo; best_az = m.octs[2*k].zo;
                best_bx = m.octs[2*k+1].xo; best_bz = m.octs[2*k+1].zo;
            }
        }
        // Now also check swapping quadrant of B_k alone while keeping A_k!
        for (int qb = 0; qb < 4; qb++) {
            xos[2*k] = best_ax; zos[2*k] = best_az;
            xos[2*k+1] = qx[qb]; zos[2*k+1] = qz[qb];
            VPModel m;
            m.setup(-512, -512, W, step, 0, k + 1, xos, zos);
            std::vector<double> lam(m.n_params), p(m.n_params, 0.0);
            for (int i = 0; i < m.n_params; i += 3) { lam[i]=sig2/0.45; lam[i+1]=sig2/0.45; lam[i+2]=sig2/0.08; }
            double mse = run_stage(m, y_obs, lam, p, 20, 120, 25, 0.05, 0.02, 2*k);
            if (mse < best_mse) {
                best_mse = mse;
                best_ax = m.octs[2*k].xo; best_az = m.octs[2*k].zo;
                best_bx = m.octs[2*k+1].xo; best_bz = m.octs[2*k+1].zo;
            }
        }
        xos[2*k] = best_ax; zos[2*k] = best_az;
        xos[2*k+1] = best_bx; zos[2*k+1] = best_bz;

        // Full polish of stage k!
        VPModel m;
        m.setup(-512, -512, W, step, 0, k + 1, xos, zos);
        std::vector<double> lam(m.n_params), p(m.n_params, 0.0);
        for (int i = 0; i < m.n_params; i += 3) { lam[i]=sig2/0.45; lam[i+1]=sig2/0.45; lam[i+2]=sig2/0.08; }
        double mse = run_stage(m, y_obs, lam, p, 80, 200, 40, 0.025, 0.0005, 0);
        printf("=== Stage k=%d (W=%d, RMSE=%.6f) ===\n", k, W, sqrt(mse));
        for (int oi = 0; oi < (int)m.octs.size(); oi++) {
            xos[oi] = m.octs[oi].xo; zos[oi] = m.octs[oi].zo;
            int oc = oi/2, side = oi%2;
            double ex = circ_err(xos[oi], side ? true_B_xo[oc] : true_A_xo[oc]);
            double ez = circ_err(zos[oi], side ? true_B_zo[oc] : true_A_zo[oc]);
            if (oc >= 3)
                printf("  Oct %c%d: err=(%+.6f, %+.6f)  bits=(%4.1f, %4.1f)\n",
                       side?'B':'A', oc, ex, ez,
                       -log2(std::max(1e-9, fabs(ex))), -log2(std::max(1e-9, fabs(ez))));
        }
    }
    return 0;
}
