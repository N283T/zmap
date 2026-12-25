// zmap CUDA kernels for 6-DOF cryo-EM rigid-body fitting & map cross-correlation.
// Compiled at runtime via NVRTC (zero compile-time CUDA SDK dependencies).
// Uses double precision for rigid-body transforms, trilinear interpolation,
// analytical gradients, and Chan/Welford Pearson correlation to match CPU fit.zig.

struct MapMeta {
    double origin_x;
    double origin_y;
    double origin_z;
    double c2crs[9];
    double c2crs_T[9];
    unsigned int nx;
    unsigned int ny;
    unsigned int nz;
    unsigned int _pad;
};

struct DensityParams {
    MapMeta meta;
    double pivot_x;
    double pivot_y;
    double pivot_z;
    double inv_w_sum;
    unsigned int n_atoms;
    unsigned int n_poses;
};

struct CorrParams {
    MapMeta meta;
    double pivot_x;
    double pivot_y;
    double pivot_z;
    unsigned int n_pts;
    unsigned int n_poses;
};

__device__ __forceinline__ void rodrigues(double rx, double ry, double rz, double R[9]) {
    double theta2 = rx * rx + ry * ry + rz * rz;
    double theta = sqrt(theta2);
    double A, B;
    if (theta < 1e-8) {
        A = 1.0 - theta2 / 6.0;
        B = 0.5 - theta2 / 24.0;
    } else {
        A = sin(theta) / theta;
        B = (1.0 - cos(theta)) / theta2;
    }
    R[0] = 1.0 - B * (ry * ry + rz * rz);
    R[1] = B * rx * ry - A * rz;
    R[2] = B * rx * rz + A * ry;
    R[3] = B * rx * ry + A * rz;
    R[4] = 1.0 - B * (rx * rx + rz * rz);
    R[5] = B * ry * rz - A * rx;
    R[6] = B * rx * rz - A * ry;
    R[7] = B * ry * rz + A * rx;
    R[8] = 1.0 - B * (rx * rx + ry * ry);
}

__device__ __forceinline__ bool sample_trilinear(
    const float* __restrict__ voxels,
    const MapMeta& m,
    double px,
    double py,
    double pz,
    double* out_val
) {
    double dx = px - m.origin_x;
    double dy = py - m.origin_y;
    double dz = pz - m.origin_z;
    double fc = m.c2crs[0] * dx + m.c2crs[1] * dy + m.c2crs[2] * dz;
    double fr = m.c2crs[3] * dx + m.c2crs[4] * dy + m.c2crs[5] * dz;
    double fs = m.c2crs[6] * dx + m.c2crs[7] * dy + m.c2crs[8] * dz;

    double max_c = (double)(m.nx - 1);
    double max_r = (double)(m.ny - 1);
    double max_s = (double)(m.nz - 1);
    if (!(fc >= 0.0 && fc <= max_c && fr >= 0.0 && fr <= max_r && fs >= 0.0 && fs <= max_s)) {
        return false;
    }

    unsigned int c0 = (unsigned int)floor(fc);
    unsigned int r0 = (unsigned int)floor(fr);
    unsigned int s0 = (unsigned int)floor(fs);
    if (m.nx > 1) {
        if (c0 > m.nx - 2) c0 = m.nx - 2;
    } else {
        c0 = 0;
    }
    if (m.ny > 1) {
        if (r0 > m.ny - 2) r0 = m.ny - 2;
    } else {
        r0 = 0;
    }
    if (m.nz > 1) {
        if (s0 > m.nz - 2) s0 = m.nz - 2;
    } else {
        s0 = 0;
    }

    unsigned int c1 = (m.nx > 1) ? (c0 + 1) : 0;
    unsigned int r1 = (m.ny > 1) ? (r0 + 1) : 0;
    unsigned int s1 = (m.nz > 1) ? (s0 + 1) : 0;

    double tc = fc - (double)c0;
    double tr = fr - (double)r0;
    double ts = fs - (double)s0;

    size_t nx = (size_t)m.nx;
    size_t ny = (size_t)m.ny;
    size_t s0_off = (size_t)s0 * ny;
    size_t s1_off = (size_t)s1 * ny;

    double v000 = (double)voxels[(s0_off + r0) * nx + c0];
    double v100 = (double)voxels[(s0_off + r0) * nx + c1];
    double v010 = (double)voxels[(s0_off + r1) * nx + c0];
    double v110 = (double)voxels[(s0_off + r1) * nx + c1];
    double v001 = (double)voxels[(s1_off + r0) * nx + c0];
    double v101 = (double)voxels[(s1_off + r0) * nx + c1];
    double v011 = (double)voxels[(s1_off + r1) * nx + c0];
    double v111 = (double)voxels[(s1_off + r1) * nx + c1];

    double c00 = v000 + (v100 - v000) * tc;
    double c10 = v010 + (v110 - v010) * tc;
    double c01 = v001 + (v101 - v001) * tc;
    double c11 = v011 + (v111 - v011) * tc;
    double c0m = c00 + (c10 - c00) * tr;
    double c1m = c01 + (c11 - c01) * tr;
    *out_val = c0m + (c1m - c0m) * ts;
    return true;
}

__device__ __forceinline__ bool sample_trilinear_grad(
    const float* __restrict__ voxels,
    const MapMeta& m,
    double px,
    double py,
    double pz,
    double* out_val,
    double* gx,
    double* gy,
    double* gz
) {
    if (m.nx < 2 || m.ny < 2 || m.nz < 2) {
        if (!sample_trilinear(voxels, m, px, py, pz, out_val)) return false;
        *gx = 0.0;
        *gy = 0.0;
        *gz = 0.0;
        return true;
    }

    double dx = px - m.origin_x;
    double dy = py - m.origin_y;
    double dz = pz - m.origin_z;
    double fc = m.c2crs[0] * dx + m.c2crs[1] * dy + m.c2crs[2] * dz;
    double fr = m.c2crs[3] * dx + m.c2crs[4] * dy + m.c2crs[5] * dz;
    double fs = m.c2crs[6] * dx + m.c2crs[7] * dy + m.c2crs[8] * dz;

    double max_c = (double)(m.nx - 1);
    double max_r = (double)(m.ny - 1);
    double max_s = (double)(m.nz - 1);
    if (!(fc >= 0.0 && fc <= max_c && fr >= 0.0 && fr <= max_r && fs >= 0.0 && fs <= max_s)) {
        return false;
    }

    unsigned int c0 = (unsigned int)floor(fc);
    unsigned int r0 = (unsigned int)floor(fr);
    unsigned int s0 = (unsigned int)floor(fs);
    if (c0 > m.nx - 2) c0 = m.nx - 2;
    if (r0 > m.ny - 2) r0 = m.ny - 2;
    if (s0 > m.nz - 2) s0 = m.nz - 2;

    double tc = fc - (double)c0;
    double tr = fr - (double)r0;
    double ts = fs - (double)s0;

    size_t nx = (size_t)m.nx;
    size_t ny = (size_t)m.ny;
    size_t s0_off = (size_t)s0 * ny;
    size_t s1_off = (size_t)(s0 + 1) * ny;

    double v000 = (double)voxels[(s0_off + r0) * nx + c0];
    double v100 = (double)voxels[(s0_off + r0) * nx + c0 + 1];
    double v010 = (double)voxels[(s0_off + r0 + 1) * nx + c0];
    double v110 = (double)voxels[(s0_off + r0 + 1) * nx + c0 + 1];
    double v001 = (double)voxels[(s1_off + r0) * nx + c0];
    double v101 = (double)voxels[(s1_off + r0) * nx + c0 + 1];
    double v011 = (double)voxels[(s1_off + r0 + 1) * nx + c0];
    double v111 = (double)voxels[(s1_off + r0 + 1) * nx + c0 + 1];

    double c00 = v000 + (v100 - v000) * tc;
    double c10 = v010 + (v110 - v010) * tc;
    double c01 = v001 + (v101 - v001) * tc;
    double c11 = v011 + (v111 - v011) * tc;
    double c0m = c00 + (c10 - c00) * tr;
    double c1m = c01 + (c11 - c01) * tr;
    *out_val = c0m + (c1m - c0m) * ts;

    double dc00 = v100 - v000;
    double dc10 = v110 - v010;
    double dc01 = v101 - v001;
    double dc11 = v111 - v011;
    double dc = (dc00 + (dc10 - dc00) * tr) * (1.0 - ts) + (dc01 + (dc11 - dc01) * tr) * ts;
    double dr = (c10 - c00) * (1.0 - ts) + (c11 - c01) * ts;
    double ds = c1m - c0m;

    *gx = m.c2crs_T[0] * dc + m.c2crs_T[1] * dr + m.c2crs_T[2] * ds;
    *gy = m.c2crs_T[3] * dc + m.c2crs_T[4] * dr + m.c2crs_T[5] * ds;
    *gz = m.c2crs_T[6] * dc + m.c2crs_T[7] * dr + m.c2crs_T[8] * ds;
    return true;
}

extern "C" __global__ void eval_mean_density_batch(
    const float* __restrict__ voxels,
    const double* __restrict__ rel_xyz,
    const double* __restrict__ weights,
    const double* __restrict__ poses,
    double* __restrict__ out_scores,
    DensityParams p
) {
    unsigned int p_idx = blockIdx.x;
    if (p_idx >= p.n_poses) return;

    const double* pose = poses + (size_t)p_idx * 6;
    double tx = p.pivot_x + pose[0];
    double ty = p.pivot_y + pose[1];
    double tz = p.pivot_z + pose[2];
    double R[9];
    rodrigues(pose[3], pose[4], pose[5], R);

    double local_sum = 0.0;
    for (unsigned int i = threadIdx.x; i < p.n_atoms; i += blockDim.x) {
        double vx = rel_xyz[(size_t)i * 3 + 0];
        double vy = rel_xyz[(size_t)i * 3 + 1];
        double vz = rel_xyz[(size_t)i * 3 + 2];
        double px = tx + R[0] * vx + R[1] * vy + R[2] * vz;
        double py = ty + R[3] * vx + R[4] * vy + R[5] * vz;
        double pz = tz + R[6] * vx + R[7] * vy + R[8] * vz;
        double val;
        if (sample_trilinear(voxels, p.meta, px, py, pz, &val)) {
            local_sum += weights[i] * val;
        }
    }

    __shared__ double s_sum[256];
    unsigned int tid = threadIdx.x;
    s_sum[tid] = local_sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_scores[p_idx] = s_sum[0] * p.inv_w_sum;
    }
}

extern "C" __global__ void eval_val_and_grad_batch(
    const float* __restrict__ voxels,
    const double* __restrict__ rel_xyz,
    const double* __restrict__ weights,
    const double* __restrict__ poses,
    double* __restrict__ out_vg,
    DensityParams p
) {
    unsigned int p_idx = blockIdx.x;
    if (p_idx >= p.n_poses) return;

    const double* pose = poses + (size_t)p_idx * 6;
    double tx = p.pivot_x + pose[0];
    double ty = p.pivot_y + pose[1];
    double tz = p.pivot_z + pose[2];
    double R[9];
    rodrigues(pose[3], pose[4], pose[5], R);

    double lv = 0.0;
    double lg0 = 0.0, lg1 = 0.0, lg2 = 0.0;
    double lg3 = 0.0, lg4 = 0.0, lg5 = 0.0;

    for (unsigned int i = threadIdx.x; i < p.n_atoms; i += blockDim.x) {
        double vx = rel_xyz[(size_t)i * 3 + 0];
        double vy = rel_xyz[(size_t)i * 3 + 1];
        double vz = rel_xyz[(size_t)i * 3 + 2];
        double rx = R[0] * vx + R[1] * vy + R[2] * vz;
        double ry = R[3] * vx + R[4] * vy + R[5] * vz;
        double rz = R[6] * vx + R[7] * vy + R[8] * vz;
        double val, gx, gy, gz;
        if (sample_trilinear_grad(voxels, p.meta, tx + rx, ty + ry, tz + rz, &val, &gx, &gy, &gz)) {
            double w = weights[i];
            lv += w * val;
            double wgx = w * gx;
            double wgy = w * gy;
            double wgz = w * gz;
            lg0 += wgx;
            lg1 += wgy;
            lg2 += wgz;
            lg3 += ry * wgz - rz * wgy;
            lg4 += rz * wgx - rx * wgz;
            lg5 += rx * wgy - ry * wgx;
        }
    }

    __shared__ double s_v[256];
    __shared__ double s_g0[256];
    __shared__ double s_g1[256];
    __shared__ double s_g2[256];
    __shared__ double s_g3[256];
    __shared__ double s_g4[256];
    __shared__ double s_g5[256];

    unsigned int tid = threadIdx.x;
    s_v[tid] = lv;
    s_g0[tid] = lg0;
    s_g1[tid] = lg1;
    s_g2[tid] = lg2;
    s_g3[tid] = lg3;
    s_g4[tid] = lg4;
    s_g5[tid] = lg5;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_v[tid] += s_v[tid + stride];
            s_g0[tid] += s_g0[tid + stride];
            s_g1[tid] += s_g1[tid + stride];
            s_g2[tid] += s_g2[tid + stride];
            s_g3[tid] += s_g3[tid + stride];
            s_g4[tid] += s_g4[tid + stride];
            s_g5[tid] += s_g5[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double* dst = out_vg + (size_t)p_idx * 7;
        dst[0] = s_v[0] * p.inv_w_sum;
        dst[1] = s_g0[0] * p.inv_w_sum;
        dst[2] = s_g1[0] * p.inv_w_sum;
        dst[3] = s_g2[0] * p.inv_w_sum;
        dst[4] = s_g3[0] * p.inv_w_sum;
        dst[5] = s_g4[0] * p.inv_w_sum;
        dst[6] = s_g5[0] * p.inv_w_sum;
    }
}

extern "C" __global__ void eval_corr_batch(
    const float* __restrict__ voxels,
    const double* __restrict__ rel_xyz,
    const double* __restrict__ calc_vals,
    const double* __restrict__ poses,
    double* __restrict__ out_cc,
    CorrParams p
) {
    unsigned int p_idx = blockIdx.x;
    if (p_idx >= p.n_poses) return;

    const double* pose = poses + (size_t)p_idx * 6;
    double tx = p.pivot_x + pose[0];
    double ty = p.pivot_y + pose[1];
    double tz = p.pivot_z + pose[2];
    double R[9];
    rodrigues(pose[3], pose[4], pose[5], R);

    unsigned int ln = 0;
    double lmx = 0.0, lmy = 0.0;
    double lsxx = 0.0, lsyy = 0.0, lsxy = 0.0;

    for (unsigned int i = threadIdx.x; i < p.n_pts; i += blockDim.x) {
        double vx = rel_xyz[(size_t)i * 3 + 0];
        double vy = rel_xyz[(size_t)i * 3 + 1];
        double vz = rel_xyz[(size_t)i * 3 + 2];
        double px = tx + R[0] * vx + R[1] * vy + R[2] * vz;
        double py = ty + R[3] * vx + R[4] * vy + R[5] * vz;
        double pz = tz + R[6] * vx + R[7] * vy + R[8] * vz;
        double ox;
        if (sample_trilinear(voxels, p.meta, px, py, pz, &ox)) {
            double cy = calc_vals[i];
            ln += 1;
            double nf = (double)ln;
            double dx = ox - lmx;
            double dy = cy - lmy;
            lmx += dx / nf;
            lmy += dy / nf;
            double dx2 = ox - lmx;
            double dy2 = cy - lmy;
            lsxx += dx * dx2;
            lsyy += dy * dy2;
            lsxy += dx * dy2;
        }
    }

    __shared__ unsigned int s_n[256];
    __shared__ double s_mx[256];
    __shared__ double s_my[256];
    __shared__ double s_sxx[256];
    __shared__ double s_syy[256];
    __shared__ double s_sxy[256];

    unsigned int tid = threadIdx.x;
    s_n[tid] = ln;
    s_mx[tid] = lmx;
    s_my[tid] = lmy;
    s_sxx[tid] = lsxx;
    s_syy[tid] = lsyy;
    s_sxy[tid] = lsxy;
    __syncthreads();

    // Chan-Golub-LeVeque / Pebay parallel Welford merge.
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            unsigned int na = s_n[tid];
            unsigned int nb = s_n[tid + stride];
            if (nb > 0) {
                if (na == 0) {
                    s_n[tid] = nb;
                    s_mx[tid] = s_mx[tid + stride];
                    s_my[tid] = s_my[tid + stride];
                    s_sxx[tid] = s_sxx[tid + stride];
                    s_syy[tid] = s_syy[tid + stride];
                    s_sxy[tid] = s_sxy[tid + stride];
                } else {
                    double n_tot = (double)(na + nb);
                    double dx = s_mx[tid + stride] - s_mx[tid];
                    double dy = s_my[tid + stride] - s_my[tid];
                    double scale = ((double)na * (double)nb) / n_tot;
                    s_mx[tid] += dx * ((double)nb / n_tot);
                    s_my[tid] += dy * ((double)nb / n_tot);
                    s_sxx[tid] += s_sxx[tid + stride] + dx * dx * scale;
                    s_syy[tid] += s_syy[tid + stride] + dy * dy * scale;
                    s_sxy[tid] += s_sxy[tid + stride] + dx * dy * scale;
                    s_n[tid] = na + nb;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_n[0] < 2) {
            out_cc[p_idx] = -1.0;
        } else {
            double denom = sqrt(s_sxx[0] * s_syy[0]);
            if (denom <= 1e-30) {
                out_cc[p_idx] = 0.0;
            } else {
                double r = s_sxy[0] / denom;
                if (r < -1.0) r = -1.0;
                if (r > 1.0) r = 1.0;
                out_cc[p_idx] = r;
            }
        }
    }
}
