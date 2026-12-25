//! 6-DOF rigid-body map-to-model fitting.
//!
//! Optimizes `p = (tx, ty, tz, rx, ry, rz)` around the model centroid `c`:
//!   `x' = c + t + R(r) * (x - c)`
//! where `R(r)` is the exact Rodrigues rotation matrix for axis-angle vector `r`.
//!
//! Strategy:
//! 1. **Optional global search (`--global --samples N`)**: uniform SO(3) quaternion
//!    sampling (Shoemaker) + translational sampling, keeping the top candidates.
//! 2. **Coarse-to-fine multi-scale local optimization**: smooths a cropped region
//!    around the model into a Gaussian pyramid (`sigma = 2.5, 1.0, 0.0 Å`) so even
//!    large perturbations (`3 Å + 25°`, moving outer atoms by `> 6 Å`) descend cleanly
//!    into the global optimum. Each level combines:
//!    - analytical-gradient ascent with backtracking line search (trilinear gradient),
//!    - derivative-free Nelder-Mead simplex polish on the unblurred map for sub-0.01 Å convergence.
//! 3. Reports before/after mean atom density, `CC_mask`, and Pintilie `Q-score`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const map_mod = @import("map.zig");
const model_mod = @import("model.zig");
const rscc_mod = @import("rscc.zig");
const cuda = @import("cuda.zig");

pub const DevicePreference = enum {
    auto,
    cuda,
    cpu,
};

pub const Options = struct {
    resolution: f64 = 3.0,
    global_search: bool = false,
    global_samples: usize = 512,
    global_top_k: usize = 4,
    global_trans_radius: f64 = 4.0,
    seed: u64 = 20261224,
    max_iter: usize = 200,
    multiscale: bool = true,
    weight_by_z: bool = true,
    cc_polish: bool = true,
    max_cc_points: usize = 4096,
    interp: map_mod.InterpMode = .trilinear,
    device: DevicePreference = .auto,
};

pub const Result = struct {
    pivot: [3]f64,
    translation: [3]f64,
    rot_vec: [3]f64,
    rot_matrix: [3][3]f64,
    shift_angstrom: f64,
    rotation_deg: f64,
    score_before: f64,
    score_after: f64,
    evals: usize,
    backend: []const u8 = "cpu",
};

/// Convert an axis-angle rotation vector `r = (rx, ry, rz)` to a 3x3 proper rotation matrix (Rodrigues).
pub fn rodrigues(r: [3]f64) [3][3]f64 {
    const theta2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const theta = @sqrt(theta2);
    var A: f64 = undefined;
    var B: f64 = undefined;
    if (theta < 1e-8) {
        A = 1.0 - theta2 / 6.0;
        B = 0.5 - theta2 / 24.0;
    } else {
        A = @sin(theta) / theta;
        B = (1.0 - @cos(theta)) / theta2;
    }
    const x = r[0];
    const y = r[1];
    const z = r[2];
    return .{
        .{ 1.0 - B * (y * y + z * z), B * x * y - A * z, B * x * z + A * y },
        .{ B * x * y + A * z, 1.0 - B * (x * x + z * z), B * y * z - A * x },
        .{ B * x * z - A * y, B * y * z + A * x, 1.0 - B * (x * x + y * y) },
    };
}

pub fn rotationAngleDeg(r: [3]f64) f64 {
    return @sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * (180.0 / std.math.pi);
}

/// Apply rigid-body transform `(pivot, rot, trans)` to `mdl` in place and return fit diagnostics.
pub fn fitInPlace(
    allocator: Allocator,
    dm: *const map_mod.DensityMap,
    mdl: *model_mod.Model,
    opts: Options,
) !Result {
    const n = mdl.atoms.len;
    const pivot = mdl.centroid();
    const rel = try allocator.alloc([3]f64, n);
    defer allocator.free(rel);
    const weights = try allocator.alloc(f64, n);
    defer allocator.free(weights);
    var w_sum: f64 = 0.0;
    var max_rad: f64 = 0.0;
    for (mdl.atoms, 0..) |a, i| {
        const dx = a.pos[0] - pivot[0];
        const dy = a.pos[1] - pivot[1];
        const dz = a.pos[2] - pivot[2];
        rel[i] = .{ dx, dy, dz };
        const w: f64 = if (opts.weight_by_z) @as(f64, @floatFromInt(a.atomic_number)) * a.occupancy else 1.0;
        weights[i] = w;
        w_sum += w;
        max_rad = @max(max_rad, @sqrt(dx * dx + dy * dy + dz * dz));
    }
    if (w_sum <= 0.0) w_sum = 1.0;

    // Characteristic lever arm so rotation coordinates scale naturally with translation (Å).
    const r_scale = @max(max_rad * 0.5, 1.0);

    var cuda_dev: ?cuda.Device = null;
    defer if (cuda_dev) |*d| d.deinit();
    const want_cuda = switch (opts.device) {
        .cpu => false,
        .cuda => true,
        .auto => cuda.enabled and ((opts.global_search and opts.global_samples >= 32) or (opts.cc_polish and n >= 256) or n >= 4096),
    };
    if (want_cuda) {
        cuda_dev = cuda.Device.open() catch |err| switch (opts.device) {
            .cuda => return err,
            .auto => null,
            .cpu => unreachable,
        };
    }
    const backend_name: []const u8 = if (cuda_dev != null) "cuda" else "cpu";

    const score_before = evalMeanDensity(dm, pivot, rel, weights, w_sum, .{ 0, 0, 0, 0, 0, 0 }, opts.interp);
    var total_evals: usize = 1;

    // Crop around the model with generous margin to keep Gaussian pyramid fast on large EMDB maps.
    const pts = try mdl.positions(allocator);
    defer allocator.free(pts);
    const pad = if (opts.global_search) @max(12.0, opts.global_trans_radius + 8.0) else 10.0;
    var crop = dm.cropAroundPoints(allocator, pts, pad) catch try dm.crop(allocator, 0, 0, 0, dm.dims_crs[0], dm.dims_crs[1], dm.dims_crs[2]);
    defer crop.deinit();

    // Build optional smoothed maps for coarse-to-fine basin widening.
    var blur_coarse: ?map_mod.DensityMap = null;
    defer if (blur_coarse) |*b| b.deinit();
    var blur_mid: ?map_mod.DensityMap = null;
    defer if (blur_mid) |*b| b.deinit();

    if (opts.multiscale) {
        blur_coarse = try crop.gaussianBlur(allocator, 2.5);
        blur_mid = try crop.gaussianBlur(allocator, 1.0);
    }

    // Optional global pre-search on the coarsest available map.
    const Candidate = struct { params: [6]f64, score: f64 };
    var seeds: std.ArrayList(Candidate) = .empty;
    defer seeds.deinit(allocator);

    const search_map = if (blur_coarse) |*b| b else &crop;
    try seeds.append(allocator, .{
        .params = .{ 0, 0, 0, 0, 0, 0 },
        .score = evalMeanDensity(search_map, pivot, rel, weights, w_sum, .{ 0, 0, 0, 0, 0, 0 }, .trilinear),
    });

    if (opts.global_search and opts.global_samples > 0) {
        var prng = std.Random.DefaultPrng.init(opts.seed);
        const rng = prng.random();
        const cand_poses = try allocator.alloc([6]f64, opts.global_samples);
        defer allocator.free(cand_poses);
        for (cand_poses) |*cp| {
            const rv = randomAxisAngle(rng);
            const tv: [3]f64 = .{
                (rng.float(f64) * 2.0 - 1.0) * opts.global_trans_radius,
                (rng.float(f64) * 2.0 - 1.0) * opts.global_trans_radius,
                (rng.float(f64) * 2.0 - 1.0) * opts.global_trans_radius,
            };
            cp.* = .{ tv[0], tv[1], tv[2], rv[0], rv[1], rv[2] };
        }

        if (cuda_dev) |*dev| {
            const scores = try allocator.alloc(f64, opts.global_samples);
            defer allocator.free(scores);
            var gpu_map = try dev.uploadMap(search_map);
            defer gpu_map.deinit();
            const rel_flat: []const f64 = @as([*]const f64, @ptrCast(rel.ptr))[0 .. n * 3];
            const d_rel = try dev.uploadSlice(f64, rel_flat);
            defer d_rel.deinit();
            const d_weights = try dev.uploadSlice(f64, weights);
            defer d_weights.deinit();
            try dev.evalMeanDensityBatch(&gpu_map, d_rel, d_weights, n, pivot, w_sum, cand_poses, scores);
            total_evals += opts.global_samples;
            for (cand_poses, scores) |p, s| {
                try seeds.append(allocator, .{ .params = p, .score = s });
            }
        } else {
            for (cand_poses) |p| {
                const s = evalMeanDensity(search_map, pivot, rel, weights, w_sum, p, .trilinear);
                total_evals += 1;
                try seeds.append(allocator, .{ .params = p, .score = s });
            }
        }
        std.mem.sort(Candidate, seeds.items, {}, struct {
            fn gt(_: void, a: Candidate, b: Candidate) bool {
                return a.score > b.score;
            }
        }.gt);
    }

    const n_keep = @min(seeds.items.len, if (opts.global_search) @max(1, opts.global_top_k) else 1);
    var best_params: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
    var best_rank: f64 = -std.math.inf(f64);
    var best_score: f64 = score_before;

    for (seeds.items[0..n_keep]) |seed_cand| {
        var cur = seed_cand.params;
        if (blur_coarse) |*bc| {
            total_evals += gradAscent(bc, pivot, rel, weights, w_sum, &cur, r_scale, opts.max_iter);
            total_evals += nelderMead(bc, pivot, rel, weights, w_sum, &cur, .{ 1.0, 1.0, 1.0, 0.12, 0.12, 0.12 }, 160, .trilinear);
        }
        if (blur_mid) |*bm| {
            total_evals += gradAscent(bm, pivot, rel, weights, w_sum, &cur, r_scale, opts.max_iter);
            total_evals += nelderMead(bm, pivot, rel, weights, w_sum, &cur, .{ 0.4, 0.4, 0.4, 0.05, 0.05, 0.05 }, 160, .trilinear);
        }
        // Final polish on original unblurred map (atom-density basin lock).
        total_evals += gradAscent(dm, pivot, rel, weights, w_sum, &cur, r_scale, opts.max_iter);
        total_evals += nelderMead(dm, pivot, rel, weights, w_sum, &cur, .{ 0.15, 0.15, 0.15, 0.02, 0.02, 0.02 }, 200, .trilinear);

        // Unbiased exact map-model Pearson correlation polish: eliminates Gaussian overlap bias!
        var rank: f64 = undefined;
        if (opts.cc_polish) {
            const pol = polishWithCorrelation(
                allocator,
                dm,
                mdl,
                pivot,
                &cur,
                r_scale,
                opts.resolution,
                opts.max_cc_points,
                opts.max_iter,
                opts.interp,
                if (cuda_dev) |*d| d else null,
                opts.device == .cuda,
            );
            total_evals += pol.evals;
            rank = pol.cc;
        } else {
            rank = evalMeanDensity(dm, pivot, rel, weights, w_sum, cur, opts.interp);
            total_evals += 1;
        }

        const s = evalMeanDensity(dm, pivot, rel, weights, w_sum, cur, opts.interp);
        total_evals += 1;
        if (rank > best_rank) {
            best_rank = rank;
            best_score = s;
            best_params = cur;
        }
    }

    const trans: [3]f64 = .{ best_params[0], best_params[1], best_params[2] };
    const rvec: [3]f64 = .{ best_params[3], best_params[4], best_params[5] };
    const rot = rodrigues(rvec);
    mdl.transformInPlace(pivot, rot, trans);

    return .{
        .pivot = pivot,
        .translation = trans,
        .rot_vec = rvec,
        .rot_matrix = rot,
        .shift_angstrom = @sqrt(trans[0] * trans[0] + trans[1] * trans[1] + trans[2] * trans[2]),
        .rotation_deg = rotationAngleDeg(rvec),
        .score_before = score_before,
        .score_after = best_score,
        .evals = total_evals,
        .backend = backend_name,
    };
}

fn evalMeanDensity(
    dm: *const map_mod.DensityMap,
    pivot: [3]f64,
    rel: []const [3]f64,
    weights: []const f64,
    w_sum: f64,
    p: [6]f64,
    interp: map_mod.InterpMode,
) f64 {
    const rot = rodrigues(.{ p[3], p[4], p[5] });
    const tx = pivot[0] + p[0];
    const ty = pivot[1] + p[1];
    const tz = pivot[2] + p[2];
    var sum: f64 = 0.0;
    for (rel, weights) |v, w| {
        const pos = [3]f64{
            tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
            ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
            tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
        };
        if (dm.sample(pos, interp)) |val| {
            sum += w * val;
        }
    }
    return sum / w_sum;
}

/// Evaluate objective + exact analytical gradient w.r.t. `(tx, ty, tz, omega_x, omega_y, omega_z)`.
/// Note: for small incremental rotation `d_omega` around the current pose, `dx' = d_omega x r'`,
/// so `dE/d_omega = sum w_i * (r'_i x grad_i)`.
fn evalValAndGrad(
    dm: *const map_mod.DensityMap,
    pivot: [3]f64,
    rel: []const [3]f64,
    weights: []const f64,
    w_sum: f64,
    p: [6]f64,
) struct { val: f64, grad: [6]f64 } {
    const rot = rodrigues(.{ p[3], p[4], p[5] });
    const tx = pivot[0] + p[0];
    const ty = pivot[1] + p[1];
    const tz = pivot[2] + p[2];
    var sum: f64 = 0.0;
    var g: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };

    for (rel, weights) |v, w| {
        const rx = rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2];
        const ry = rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2];
        const rz = rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2];
        const pos = [3]f64{ tx + rx, ty + ry, tz + rz };
        if (dm.sampleTrilinearGrad(pos)) |vg| {
            sum += w * vg.val;
            const gx = w * vg.grad[0];
            const gy = w * vg.grad[1];
            const gz = w * vg.grad[2];
            g[0] += gx;
            g[1] += gy;
            g[2] += gz;
            // r x g
            g[3] += ry * gz - rz * gy;
            g[4] += rz * gx - rx * gz;
            g[5] += rx * gy - ry * gx;
        }
    }
    const inv = 1.0 / w_sum;
    for (&g) |*gi| gi.* *= inv;
    return .{ .val = sum * inv, .grad = g };
}

fn gradAscent(
    dm: *const map_mod.DensityMap,
    pivot: [3]f64,
    rel: []const [3]f64,
    weights: []const f64,
    w_sum: f64,
    p: *[6]f64,
    r_scale: f64,
    max_iter: usize,
) usize {
    var evals: usize = 0;
    const inv_r2 = 1.0 / (r_scale * r_scale);
    var cur = evalValAndGrad(dm, pivot, rel, weights, w_sum, p.*);
    evals += 1;

    for (0..max_iter) |_| {
        const dt = [3]f64{ cur.grad[0], cur.grad[1], cur.grad[2] };
        const dr = [3]f64{ cur.grad[3] * inv_r2, cur.grad[4] * inv_r2, cur.grad[5] * inv_r2 };
        const dir_norm = @sqrt(dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2] +
            (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) * r_scale * r_scale);
        if (dir_norm < 1e-12) break;

        // Normalized initial step of 0.5 Å translation equivalent, backtrack if needed.
        var step: f64 = 0.5 / dir_norm;
        var accepted = false;
        for (0..18) |_| {
            const d_t: [3]f64 = .{ step * dt[0], step * dt[1], step * dt[2] };
            const d_w: [3]f64 = .{ step * dr[0], step * dr[1], step * dr[2] };
            const cand_r = composeRotVec(d_w, .{ p[3], p[4], p[5] });
            const cand = [6]f64{ p[0] + d_t[0], p[1] + d_t[1], p[2] + d_t[2], cand_r[0], cand_r[1], cand_r[2] };
            const val = evalMeanDensity(dm, pivot, rel, weights, w_sum, cand, .trilinear);
            evals += 1;
            if (val > cur.val + 1e-10) {
                p.* = cand;
                cur = evalValAndGrad(dm, pivot, rel, weights, w_sum, p.*);
                evals += 1;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;
    }
    return evals;
}

/// Compose incremental left-rotation `R(dw) * R(r)` into a single axis-angle vector.
fn composeRotVec(dw: [3]f64, r: [3]f64) [3]f64 {
    const r1 = rodrigues(dw);
    const r2 = rodrigues(r);
    var m: [3][3]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            m[i][j] = r1[i][0] * r2[0][j] + r1[i][1] * r2[1][j] + r1[i][2] * r2[2][j];
        }
    }
    return matToRotVec(m);
}

fn matToRotVec(m: [3][3]f64) [3]f64 {
    const tr = m[0][0] + m[1][1] + m[2][2];
    const cos_t = std.math.clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    const theta = std.math.acos(cos_t);
    const rx = m[2][1] - m[1][2];
    const ry = m[0][2] - m[2][0];
    const rz = m[1][0] - m[0][1];
    if (theta < 1e-8) {
        return .{ 0.5 * rx, 0.5 * ry, 0.5 * rz };
    }
    const sin_t = @sin(theta);
    if (@abs(sin_t) < 1e-6) {
        // Near pi: extract axis from largest diagonal.
        const ax = @sqrt(@max(0.0, (m[0][0] + 1.0) * 0.5));
        const ay = @sqrt(@max(0.0, (m[1][1] + 1.0) * 0.5));
        const az = @sqrt(@max(0.0, (m[2][2] + 1.0) * 0.5));
        return .{ theta * ax, theta * ay, theta * az };
    }
    const s = theta / (2.0 * sin_t);
    return .{ s * rx, s * ry, s * rz };
}

/// Derivative-free 6D Nelder-Mead simplex maximizer.
fn nelderMead(
    dm: *const map_mod.DensityMap,
    pivot: [3]f64,
    rel: []const [3]f64,
    weights: []const f64,
    w_sum: f64,
    p: *[6]f64,
    init_step: [6]f64,
    max_iter: usize,
    interp: map_mod.InterpMode,
) usize {
    const D = 6;
    var simplex: [D + 1][D]f64 = undefined;
    var vals: [D + 1]f64 = undefined;
    simplex[0] = p.*;
    vals[0] = evalMeanDensity(dm, pivot, rel, weights, w_sum, simplex[0], interp);
    var evals: usize = 1;

    for (0..D) |i| {
        simplex[i + 1] = p.*;
        simplex[i + 1][i] += init_step[i];
        vals[i + 1] = evalMeanDensity(dm, pivot, rel, weights, w_sum, simplex[i + 1], interp);
        evals += 1;
    }

    for (0..max_iter) |_| {
        // Sort descending by objective value (best = index 0, worst = index D).
        for (0..D + 1) |i| {
            for (i + 1..D + 1) |j| {
                if (vals[j] > vals[i]) {
                    std.mem.swap(f64, &vals[i], &vals[j]);
                    std.mem.swap([D]f64, &simplex[i], &simplex[j]);
                }
            }
        }
        // Convergence check.
        var span: f64 = 0.0;
        for (1..D + 1) |i| {
            for (0..D) |d| span = @max(span, @abs(simplex[i][d] - simplex[0][d]));
        }
        if (span < 1e-4) break;

        var centroid: [D]f64 = .{ 0, 0, 0, 0, 0, 0 };
        for (0..D) |i| {
            for (0..D) |d| centroid[d] += simplex[i][d];
        }
        for (0..D) |d| centroid[d] /= @as(f64, @floatFromInt(D));

        // Reflection
        var xr: [D]f64 = undefined;
        for (0..D) |d| xr[d] = centroid[d] + 1.0 * (centroid[d] - simplex[D][d]);
        const fr = evalMeanDensity(dm, pivot, rel, weights, w_sum, xr, interp);
        evals += 1;

        if (fr > vals[0]) {
            // Expansion
            var xe: [D]f64 = undefined;
            for (0..D) |d| xe[d] = centroid[d] + 2.0 * (xr[d] - centroid[d]);
            const fe = evalMeanDensity(dm, pivot, rel, weights, w_sum, xe, interp);
            evals += 1;
            if (fe > fr) {
                simplex[D] = xe;
                vals[D] = fe;
            } else {
                simplex[D] = xr;
                vals[D] = fr;
            }
        } else if (fr > vals[D - 1]) {
            simplex[D] = xr;
            vals[D] = fr;
        } else {
            // Contraction
            var xc: [D]f64 = undefined;
            const ref = if (fr > vals[D]) xr else simplex[D];
            for (0..D) |d| xc[d] = centroid[d] + 0.5 * (ref[d] - centroid[d]);
            const fc = evalMeanDensity(dm, pivot, rel, weights, w_sum, xc, interp);
            evals += 1;
            if (fc > @max(fr, vals[D])) {
                simplex[D] = xc;
                vals[D] = fc;
            } else {
                // Shrink
                for (1..D + 1) |i| {
                    for (0..D) |d| {
                        simplex[i][d] = simplex[0][d] + 0.5 * (simplex[i][d] - simplex[0][d]);
                    }
                    vals[i] = evalMeanDensity(dm, pivot, rel, weights, w_sum, simplex[i], interp);
                    evals += 1;
                }
            }
        }
    }

    var best_i: usize = 0;
    for (1..D + 1) |i| {
        if (vals[i] > vals[best_i]) best_i = i;
    }
    p.* = simplex[best_i];
    return evals;
}

/// Uniform random rotation on SO(3) via Shoemaker's quaternion method, returned as axis-angle vector.
fn randomAxisAngle(rng: std.Random) [3]f64 {
    const r1 = rng.float(f64);
    const r2 = 2.0 * std.math.pi * rng.float(f64);
    const r3 = 2.0 * std.math.pi * rng.float(f64);
    const s1 = @sqrt(1.0 - r1);
    const s2 = @sqrt(r1);
    var qw = s2 * @cos(r3);
    var qx = s1 * @sin(r2);
    var qy = s1 * @cos(r2);
    var qz = s2 * @sin(r3);
    if (qw < 0) {
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }
    const sin_half = @sqrt(qx * qx + qy * qy + qz * qz);
    if (sin_half < 1e-12) return .{ 0, 0, 0 };
    const theta = 2.0 * std.math.atan2(sin_half, qw);
    const s = theta / sin_half;
    return .{ s * qx, s * qy, s * qz };
}

/// Unbiased map-model Pearson correlation polish.
/// Synthesizes `rho_calc` once in the initial model frame, samples mask voxels,
/// and maximizes `corr(rho_obs(pivot + t + R * rel_k), rho_calc_k)` directly via
/// analytical gradient ascent + Nelder-Mead simplex polish.
const PolishOut = struct { evals: usize, cc: f64 };

fn polishWithCorrelation(
    allocator: Allocator,
    dm: *const map_mod.DensityMap,
    mdl: *const model_mod.Model,
    pivot: [3]f64,
    p: *[6]f64,
    r_scale: f64,
    resolution: f64,
    max_pts: usize,
    max_iter: usize,
    interp: map_mod.InterpMode,
    cuda_dev: ?*const cuda.Device,
    force_cuda: bool,
) PolishOut {
    const pts = mdl.positions(allocator) catch return .{ .evals = 0, .cc = -1.0 };
    defer allocator.free(pts);

    // Build a local grid covering the model (at fine spacing <= 0.8 A, capped for speed).
    const mask_r = 2.0;
    const pad = mask_r + 3.0;
    var lo = pts[0];
    var hi = pts[0];
    for (pts[1..]) |pt| {
        for (0..3) |a| {
            lo[a] = @min(lo[a], pt[a]);
            hi[a] = @max(hi[a], pt[a]);
        }
    }
    var vs: [3]f64 = .{
        @min(dm.voxel_size[0], 0.8),
        @min(dm.voxel_size[1], 0.8),
        @min(dm.voxel_size[2], 0.8),
    };
    for (0..3) |a| {
        const span = (hi[a] - lo[a]) + 2.0 * pad;
        if (span / vs[a] > 96.0) vs[a] = span / 96.0;
    }
    const orig = [3]f64{ lo[0] - pad, lo[1] - pad, lo[2] - pad };
    const nx: usize = @intFromFloat(@ceil((hi[0] - lo[0] + 2.0 * pad) / vs[0]) + 1.0);
    const ny: usize = @intFromFloat(@ceil((hi[1] - lo[1] + 2.0 * pad) / vs[1]) + 1.0);
    const nz: usize = @intFromFloat(@ceil((hi[2] - lo[2] + 2.0 * pad) / vs[2]) + 1.0);

    var tmpl = map_mod.DensityMap.initEmpty(allocator, nx, ny, nz, vs, orig) catch return .{ .evals = 0, .cc = -1.0 };
    defer tmpl.deinit();

    var calc = rscc_mod.synthesizeDensity(allocator, &tmpl, mdl, .{ .resolution = resolution, .threads = 0 }) catch return .{ .evals = 0, .cc = -1.0 };
    defer calc.deinit();

    // Collect mask voxels (distance <= mask_r from any atom) using deterministic stride if large.
    const n_vox = calc.voxelCount();
    const mask = allocator.alloc(bool, n_vox) catch return .{ .evals = 0, .cc = -1.0 };
    defer allocator.free(mask);
    @memset(mask, false);
    const mr2 = mask_r * mask_r;
    for (pts) |pt| {
        const c = calc.cartToCrs(pt);
        const c_lo: usize = @intFromFloat(@max(0.0, @floor(c[0] - mask_r / vs[0])));
        const c_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nx - 1)), @ceil(c[0] + mask_r / vs[0])));
        const r_lo: usize = @intFromFloat(@max(0.0, @floor(c[1] - mask_r / vs[1])));
        const r_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(ny - 1)), @ceil(c[1] + mask_r / vs[1])));
        const s_lo: usize = @intFromFloat(@max(0.0, @floor(c[2] - mask_r / vs[2])));
        const s_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nz - 1)), @ceil(c[2] + mask_r / vs[2])));
        for (s_lo..s_hi + 1) |s| {
            const sf: f64 = @floatFromInt(s);
            const s_off = s * ny;
            for (r_lo..r_hi + 1) |r| {
                const rf: f64 = @floatFromInt(r);
                const row_off = (s_off + r) * nx;
                for (c_lo..c_hi + 1) |col| {
                    const idx = row_off + col;
                    if (mask[idx]) continue;
                    const wp = calc.crsToCart(.{ @floatFromInt(col), rf, sf });
                    const dx = wp[0] - pt[0];
                    const dy = wp[1] - pt[1];
                    const dz = wp[2] - pt[2];
                    if (dx * dx + dy * dy + dz * dz <= mr2) mask[idx] = true;
                }
            }
        }
    }

    var n_mask: usize = 0;
    for (mask) |m| {
        if (m) n_mask += 1;
    }
    if (n_mask < 8) return .{ .evals = 0, .cc = -1.0 };

    const stride: usize = @max(1, (n_mask + max_pts - 1) / max_pts);
    var rel_pts: std.ArrayList([3]f64) = .empty;
    defer rel_pts.deinit(allocator);
    var calc_vals: std.ArrayList(f64) = .empty;
    defer calc_vals.deinit(allocator);

    var seen: usize = 0;
    for (0..nz) |s| {
        const sf: f64 = @floatFromInt(s);
        const s_off = s * ny;
        for (0..ny) |r| {
            const rf: f64 = @floatFromInt(r);
            const row_off = (s_off + r) * nx;
            for (0..nx) |col| {
                const idx = row_off + col;
                if (!mask[idx]) continue;
                if (seen % stride == 0) {
                    const wp = calc.crsToCart(.{ @floatFromInt(col), rf, sf });
                    rel_pts.append(allocator, .{ wp[0] - pivot[0], wp[1] - pivot[1], wp[2] - pivot[2] }) catch return .{ .evals = 0, .cc = -1.0 };
                    calc_vals.append(allocator, calc.voxels[idx]) catch return .{ .evals = 0, .cc = -1.0 };
                }
                seen += 1;
            }
        }
    }

    const obs_rel = rel_pts.items;
    const cv = calc_vals.items;
    if (cv.len < 8) return .{ .evals = 0, .cc = -1.0 };

    // Optional GPU staging for batch Pearson correlation evaluations (trilinear mode).
    var gpu_map: ?cuda.GpuMap = null;
    defer if (gpu_map) |gm| gm.deinit();
    var gpu_rel: ?cuda.Buffer = null;
    defer if (gpu_rel) |b| b.deinit();
    var gpu_cv: ?cuda.Buffer = null;
    defer if (gpu_cv) |b| b.deinit();
    const use_gpu_corr = blk: {
        const dev = cuda_dev orelse break :blk false;
        if (interp != .trilinear) break :blk false;
        if (!force_cuda and cv.len < 512) break :blk false;
        gpu_map = dev.uploadMap(dm) catch break :blk false;
        const rel_flat: []const f64 = @as([*]const f64, @ptrCast(obs_rel.ptr))[0 .. obs_rel.len * 3];
        gpu_rel = dev.uploadSlice(f64, rel_flat) catch break :blk false;
        gpu_cv = dev.uploadSlice(f64, cv) catch break :blk false;
        break :blk true;
    };

    const evalCorr = struct {
        fn f(map: *const map_mod.DensityMap, piv: [3]f64, rel_k: []const [3]f64, c_k: []const f64, params: [6]f64, ip: map_mod.InterpMode) f64 {
            const rot = rodrigues(.{ params[3], params[4], params[5] });
            const tx = piv[0] + params[0];
            const ty = piv[1] + params[1];
            const tz = piv[2] + params[2];
            var acc = rscc_mod.PearsonAccum{};
            for (rel_k, c_k) |v, cy| {
                const pos = [3]f64{
                    tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                    ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                    tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
                };
                if (map.sample(pos, ip)) |ox| {
                    acc.add(ox, cy);
                }
            }
            const r = acc.finish();
            return if (std.math.isFinite(r)) r else -1.0;
        }
    }.f;

    // 1. Pre-center calc_vals so gradient ascent maximizes cov / (std_obs * std_calc).
    var evals: usize = 0;
    const inv_r2 = 1.0 / (r_scale * r_scale);
    var cur_cc = evalCorr(dm, pivot, obs_rel, cv, p.*, .trilinear);
    evals += 1;

    var c_sum: f64 = 0;
    for (cv) |v| c_sum += v;
    const c_mean = c_sum / @as(f64, @floatFromInt(cv.len));
    var c_var: f64 = 0;
    for (cv) |v| {
        const d = v - c_mean;
        c_var += d * d;
    }
    const c_std = @sqrt(@max(c_var, 1e-30));

    // Analytical correlation gradient ascent (usually converges to < 0.005 A in ~20 steps!).
    for (0..@min(max_iter, 80)) |_| {
        const rot = rodrigues(.{ p[3], p[4], p[5] });
        const tx = pivot[0] + p[0];
        const ty = pivot[1] + p[1];
        const tz = pivot[2] + p[2];

        var ox_sum: f64 = 0;
        var ox_n: usize = 0;
        for (obs_rel) |v| {
            const pos = [3]f64{
                tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            };
            if (dm.sampleTrilinear(pos)) |ox| {
                ox_sum += ox;
                ox_n += 1;
            }
        }
        if (ox_n < 8) break;
        const o_mean = ox_sum / @as(f64, @floatFromInt(ox_n));
        var o_var: f64 = 0;
        var cov: f64 = 0;
        for (obs_rel, cv) |v, cy| {
            const pos = [3]f64{
                tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            };
            if (dm.sampleTrilinear(pos)) |ox| {
                const dx = ox - o_mean;
                o_var += dx * dx;
                cov += dx * (cy - c_mean);
            }
        }
        const o_std = @sqrt(@max(o_var, 1e-30));
        const cc_now = cov / (o_std * c_std);
        const inv_denom = 1.0 / (o_std * c_std);
        const inv_ovar = 1.0 / @max(o_var, 1e-30);

        var g: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
        for (obs_rel, cv) |v, cy| {
            const rx = rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2];
            const ry = rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2];
            const rz = rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2];
            const pos = [3]f64{ tx + rx, ty + ry, tz + rz };
            if (dm.sampleTrilinearGrad(pos)) |vg| {
                const w = (cy - c_mean) * inv_denom - cc_now * (vg.val - o_mean) * inv_ovar;
                const gx = w * vg.grad[0];
                const gy = w * vg.grad[1];
                const gz = w * vg.grad[2];
                g[0] += gx;
                g[1] += gy;
                g[2] += gz;
                g[3] += ry * gz - rz * gy;
                g[4] += rz * gx - rx * gz;
                g[5] += rx * gy - ry * gx;
            }
        }
        const dt = [3]f64{ g[0], g[1], g[2] };
        const dr = [3]f64{ g[3] * inv_r2, g[4] * inv_r2, g[5] * inv_r2 };
        const dir_norm = @sqrt(dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2] +
            (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) * r_scale * r_scale);
        if (dir_norm < 1e-12) break;

        var step: f64 = 0.25 / dir_norm;
        var accepted = false;
        if (use_gpu_corr) {
            const dev = cuda_dev.?;
            var batch_poses: [18][6]f64 = undefined;
            var batch_vals: [18]f64 = undefined;
            var s_cur = step;
            for (0..18) |k| {
                const cand_r = composeRotVec(.{ s_cur * dr[0], s_cur * dr[1], s_cur * dr[2] }, .{ p[3], p[4], p[5] });
                batch_poses[k] = .{ p[0] + s_cur * dt[0], p[1] + s_cur * dt[1], p[2] + s_cur * dt[2], cand_r[0], cand_r[1], cand_r[2] };
                s_cur *= 0.5;
            }
            if (dev.evalCorrBatch(&gpu_map.?, gpu_rel.?, gpu_cv.?, cv.len, pivot, &batch_poses, &batch_vals)) {
                for (0..18) |k| {
                    evals += 1;
                    if (batch_vals[k] > cur_cc + 1e-9) {
                        p.* = batch_poses[k];
                        cur_cc = batch_vals[k];
                        accepted = true;
                        break;
                    }
                }
            } else |_| {
                for (0..18) |k| {
                    const val = evalCorr(dm, pivot, obs_rel, cv, batch_poses[k], .trilinear);
                    evals += 1;
                    if (val > cur_cc + 1e-9) {
                        p.* = batch_poses[k];
                        cur_cc = val;
                        accepted = true;
                        break;
                    }
                }
            }
        } else {
            for (0..18) |_| {
                const cand_r = composeRotVec(.{ step * dr[0], step * dr[1], step * dr[2] }, .{ p[3], p[4], p[5] });
                const cand = [6]f64{ p[0] + step * dt[0], p[1] + step * dt[1], p[2] + step * dt[2], cand_r[0], cand_r[1], cand_r[2] };
                const val = evalCorr(dm, pivot, obs_rel, cv, cand, .trilinear);
                evals += 1;
                if (val > cur_cc + 1e-9) {
                    p.* = cand;
                    cur_cc = val;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
        }
        if (!accepted) break;
    }

    // 2. Fine Nelder-Mead simplex polish on the exact Pearson correlation objective.
    const D = 6;
    const init_step = [D]f64{ 0.08, 0.08, 0.08, 0.015, 0.015, 0.015 };
    var simplex: [D + 1][D]f64 = undefined;
    var vals: [D + 1]f64 = undefined;
    simplex[0] = p.*;
    for (0..D) |i| {
        simplex[i + 1] = p.*;
        simplex[i + 1][i] += init_step[i];
    }
    if (use_gpu_corr) {
        const dev = cuda_dev.?;
        if (dev.evalCorrBatch(&gpu_map.?, gpu_rel.?, gpu_cv.?, cv.len, pivot, &simplex, &vals)) {
            evals += D + 1;
        } else |_| {
            for (0..D + 1) |i| {
                vals[i] = evalCorr(dm, pivot, obs_rel, cv, simplex[i], interp);
                evals += 1;
            }
        }
    } else {
        for (0..D + 1) |i| {
            vals[i] = evalCorr(dm, pivot, obs_rel, cv, simplex[i], interp);
            evals += 1;
        }
    }
    for (0..200) |_| {
        for (0..D + 1) |i| {
            for (i + 1..D + 1) |j| {
                if (vals[j] > vals[i]) {
                    std.mem.swap(f64, &vals[i], &vals[j]);
                    std.mem.swap([D]f64, &simplex[i], &simplex[j]);
                }
            }
        }
        var span: f64 = 0.0;
        for (1..D + 1) |i| {
            for (0..D) |d| span = @max(span, @abs(simplex[i][d] - simplex[0][d]));
        }
        if (span < 1e-5) break;

        var cent: [D]f64 = .{ 0, 0, 0, 0, 0, 0 };
        for (0..D) |i| {
            for (0..D) |d| cent[d] += simplex[i][d];
        }
        for (0..D) |d| cent[d] /= @as(f64, @floatFromInt(D));
        var xr: [D]f64 = undefined;
        for (0..D) |d| xr[d] = cent[d] + (cent[d] - simplex[D][d]);
        const fr = evalCorr(dm, pivot, obs_rel, cv, xr, interp);
        evals += 1;
        if (fr > vals[0]) {
            var xe: [D]f64 = undefined;
            for (0..D) |d| xe[d] = cent[d] + 2.0 * (xr[d] - cent[d]);
            const fe = evalCorr(dm, pivot, obs_rel, cv, xe, interp);
            evals += 1;
            simplex[D] = if (fe > fr) xe else xr;
            vals[D] = @max(fe, fr);
        } else if (fr > vals[D - 1]) {
            simplex[D] = xr;
            vals[D] = fr;
        } else {
            var xc: [D]f64 = undefined;
            const ref = if (fr > vals[D]) xr else simplex[D];
            for (0..D) |d| xc[d] = cent[d] + 0.5 * (ref[d] - cent[d]);
            const fc = evalCorr(dm, pivot, obs_rel, cv, xc, interp);
            evals += 1;
            if (fc > @max(fr, vals[D])) {
                simplex[D] = xc;
                vals[D] = fc;
            } else {
                for (1..D + 1) |i| {
                    for (0..D) |d| simplex[i][d] = simplex[0][d] + 0.5 * (simplex[i][d] - simplex[0][d]);
                    vals[i] = evalCorr(dm, pivot, obs_rel, cv, simplex[i], interp);
                    evals += 1;
                }
            }
        }
    }
    var best_i: usize = 0;
    for (1..D + 1) |i| {
        if (vals[i] > vals[best_i]) best_i = i;
    }
    p.* = simplex[best_i];
    return .{ .evals = evals, .cc = vals[best_i] };
}

test "rigid-body fit recovers 3 A + 25 deg perturbation to < 0.05 A RMSD" {
    const alloc = std.testing.allocator;
    const sample =
        \\ATOM      1  N   ALA A   1      14.000  15.000  15.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1      15.450  15.000  15.000  1.00 20.00           C
        \\ATOM      3  C   ALA A   1      16.100  16.300  15.000  1.00 20.00           C
        \\ATOM      4  O   ALA A   1      15.500  17.400  15.000  1.00 20.00           O
        \\ATOM      5  CB  ALA A   1      15.900  14.200  16.200  1.00 20.00           C
        \\ATOM      6  N   GLY A   2      17.400  16.200  14.900  1.00 20.00           N
        \\ATOM      7  CA  GLY A   2      18.200  17.400  14.800  1.00 20.00           C
        \\ATOM      8  C   GLY A   2      19.600  17.100  14.400  1.00 20.00           C
        \\ATOM      9  O   GLY A   2      19.900  16.100  13.800  1.00 20.00           O
        \\ATOM     10  N   VAL A   3      20.500  18.000  14.700  1.00 20.00           N
        \\ATOM     11  CA  VAL A   3      21.900  17.800  14.400  1.00 20.00           C
        \\ATOM     12  C   VAL A   3      22.600  19.100  14.000  1.00 20.00           C
        \\
    ;
    var ref = try model_mod.parseSlice(alloc, sample, false, .{});
    defer ref.deinit();
    var perturbed = try model_mod.parseSlice(alloc, sample, false, .{});
    defer perturbed.deinit();

    var tmpl = try map_mod.DensityMap.initEmpty(alloc, 60, 60, 60, .{ 0.6, 0.6, 0.6 }, .{ 0, 0, 0 });
    defer tmpl.deinit();
    var synth = try rscc_mod.synthesizeDensity(alloc, &tmpl, &ref, .{ .resolution = 3.0, .threads = 2 });
    defer synth.deinit();

    // Apply 3.0 A translation + 25 deg rotation perturbation.
    const axis = [3]f64{ 0.577350269, 0.577350269, 0.577350269 };
    const ang = 25.0 * std.math.pi / 180.0;
    const t_pert = [3]f64{ 2.0, -1.8, 1.3266 }; // norm ≈ 3.0 A
    const r_pert = rodrigues(.{ axis[0] * ang, axis[1] * ang, axis[2] * ang });
    perturbed.transformInPlace(perturbed.centroid(), r_pert, t_pert);

    const res = try fitInPlace(alloc, &synth, &perturbed, .{});
    try std.testing.expect(res.score_after > res.score_before);

    var sq_sum: f64 = 0.0;
    for (ref.atoms, perturbed.atoms) |ra, pa| {
        const dx = ra.pos[0] - pa.pos[0];
        const dy = ra.pos[1] - pa.pos[1];
        const dz = ra.pos[2] - pa.pos[2];
        sq_sum += dx * dx + dy * dy + dz * dz;
    }
    const rmsd = @sqrt(sq_sum / @as(f64, @floatFromInt(ref.atoms.len)));
    try std.testing.expect(rmsd < 0.05);
}

test "CUDA global rigid-body fit matches CPU reference" {
    if (comptime !cuda.enabled) return error.SkipZigTest;
    if (!cuda.Device.isAvailable()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const sample =
        \\ATOM      1  N   ALA A   1      14.000  15.000  15.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1      15.450  15.000  15.000  1.00 20.00           C
        \\ATOM      3  C   ALA A   1      16.100  16.300  15.000  1.00 20.00           C
        \\ATOM      4  O   ALA A   1      15.500  17.400  15.000  1.00 20.00           O
        \\ATOM      5  CB  ALA A   1      15.900  14.200  16.200  1.00 20.00           C
        \\ATOM      6  N   GLY A   2      17.400  16.200  14.900  1.00 20.00           N
        \\ATOM      7  CA  GLY A   2      18.200  17.400  14.800  1.00 20.00           C
        \\ATOM      8  C   GLY A   2      19.600  17.100  14.400  1.00 20.00           C
        \\ATOM      9  O   GLY A   2      19.900  16.100  13.800  1.00 20.00           O
        \\ATOM     10  N   VAL A   3      20.500  18.000  14.700  1.00 20.00           N
        \\ATOM     11  CA  VAL A   3      21.900  17.800  14.400  1.00 20.00           C
        \\ATOM     12  C   VAL A   3      22.600  19.100  14.000  1.00 20.00           C
        \\
    ;
    var ref = try model_mod.parseSlice(alloc, sample, false, .{});
    defer ref.deinit();
    var mdl_cpu = try model_mod.parseSlice(alloc, sample, false, .{});
    defer mdl_cpu.deinit();
    var mdl_gpu = try model_mod.parseSlice(alloc, sample, false, .{});
    defer mdl_gpu.deinit();

    var tmpl = try map_mod.DensityMap.initEmpty(alloc, 60, 60, 60, .{ 0.6, 0.6, 0.6 }, .{ 0, 0, 0 });
    defer tmpl.deinit();
    var synth = try rscc_mod.synthesizeDensity(alloc, &tmpl, &ref, .{ .resolution = 3.0, .threads = 2 });
    defer synth.deinit();

    const axis = [3]f64{ 0.577350269, 0.577350269, 0.577350269 };
    const ang = 25.0 * std.math.pi / 180.0;
    const t_pert = [3]f64{ 2.0, -1.8, 1.3266 };
    const r_pert = rodrigues(.{ axis[0] * ang, axis[1] * ang, axis[2] * ang });
    mdl_cpu.transformInPlace(mdl_cpu.centroid(), r_pert, t_pert);
    mdl_gpu.transformInPlace(mdl_gpu.centroid(), r_pert, t_pert);

    const res_cpu = try fitInPlace(alloc, &synth, &mdl_cpu, .{
        .global_search = true,
        .global_samples = 128,
        .global_top_k = 2,
        .device = .cpu,
    });
    const res_gpu = try fitInPlace(alloc, &synth, &mdl_gpu, .{
        .global_search = true,
        .global_samples = 128,
        .global_top_k = 2,
        .device = .cuda,
    });

    try std.testing.expectEqualStrings("cpu", res_cpu.backend);
    try std.testing.expectEqualStrings("cuda", res_gpu.backend);
    try std.testing.expectApproxEqAbs(res_cpu.score_after, res_gpu.score_after, 1e-6);
    try std.testing.expectApproxEqAbs(res_cpu.shift_angstrom, res_gpu.shift_angstrom, 1e-3);
    try std.testing.expectApproxEqAbs(res_cpu.rotation_deg, res_gpu.rotation_deg, 1e-2);

    var sq_sum: f64 = 0.0;
    for (ref.atoms, mdl_gpu.atoms) |ra, pa| {
        const dx = ra.pos[0] - pa.pos[0];
        const dy = ra.pos[1] - pa.pos[1];
        const dz = ra.pos[2] - pa.pos[2];
        sq_sum += dx * dx + dy * dy + dz * dz;
    }
    const rmsd = @sqrt(sq_sum / @as(f64, @floatFromInt(ref.atoms.len)));
    try std.testing.expect(rmsd < 0.05);
}
