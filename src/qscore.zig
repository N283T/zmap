//! Exact Pintilie et al. (*Nature Methods* 2020) Q-score implementation.
//!
//! For each heavy atom `i`:
//! - Radial shells `r = 0.0, rad_step, 2*rad_step, ..., max_rad` (default: `0.0, 0.1, ..., 2.0 Å`, 21 shells).
//! - At `r = 0`: sample the atom center directly.
//! - At `r > 0`: generate `points_per_shell` deterministic Fibonacci-sphere points around `a_i`,
//!   and exclude any point `p` that is strictly closer to another atom `j != i` (`||p - a_j|| < r`).
//!   Neighbor lookup uses `zbiokit_commons.spatial.Grid` (Lean 4 proven cell rule with
//!   `reach = 2 * max_rad`) and 4-wide SIMD squared-distance batches (`zbiokit_commons.simd`).
//! - Correlate sampled map values `v` against the reference Gaussian
//!   `g(r) = exp(-r^2 / (2 * sigma_ref^2))` (`sigma_ref = 0.6 Å`).
//!   Note: Pearson correlation is strictly invariant to positive affine scaling `A*g(r) + B` (`A > 0`),
//!   so correlating with `g(r)` is mathematically identical to Pintilie's scaled `v_ref(r)`.
//! - Parallelized over atoms with `zbiokit_commons.thread.parallelForRange` (bit-deterministic).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const simd = commons.simd;
const map_mod = @import("map.zig");
const model_mod = @import("model.zig");

pub const Options = struct {
    sigma_ref: f64 = 0.6,
    rad_step: f64 = 0.1,
    max_rad: f64 = 2.0,
    points_per_shell: usize = 32,
    interp: map_mod.InterpMode = .trilinear,
    threads: usize = 0,
};

pub const AtomQScore = struct {
    serial: i32,
    chain_id: []const u8,
    res_name: []const u8,
    res_seq: i32,
    atom_name: []const u8,
    is_backbone: bool,
    q_score: f64,
    n_samples: usize,
};

pub const ResidueQScore = struct {
    chain_id: []const u8,
    res_name: []const u8,
    res_seq: i32,
    i_code: u8,
    n_atoms: usize,
    q_mean: f64,
    q_backbone: f64,
    q_sidechain: f64,
};

pub const Result = struct {
    allocator: Allocator,
    mean_q: f64,
    mean_backbone_q: f64,
    mean_sidechain_q: f64,
    min_q: f64,
    max_q: f64,
    n_atoms: usize,
    per_atom: []AtomQScore,
    per_residue: []ResidueQScore,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.per_atom);
        self.allocator.free(self.per_residue);
        self.* = undefined;
    }
};

/// Generate `n` deterministic unit vectors on the sphere using the Fibonacci lattice,
/// matching the exact formula used in `scripts/verify_zmap_oracle.py`.
pub fn generateFibonacciSphere(allocator: Allocator, n: usize) Allocator.Error![][3]f64 {
    const dirs = try allocator.alloc([3]f64, n);
    if (n == 0) return dirs;
    const golden_angle: f64 = std.math.pi * (3.0 - @sqrt(5.0));
    const nf: f64 = @floatFromInt(n);
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        const y = 1.0 - (2.0 * (fi + 0.5)) / nf;
        const r = @sqrt(@max(0.0, 1.0 - y * y));
        const theta = golden_angle * fi;
        dirs[i] = .{ @cos(theta) * r, y, @sin(theta) * r };
    }
    return dirs;
}

/// Compute per-atom, per-residue, and global Pintilie Q-scores.
pub fn compute(
    allocator: Allocator,
    dm_in: *const map_mod.DensityMap,
    mdl: *const model_mod.Model,
    opts: Options,
) !Result {
    // If cubic interpolation requested and not yet prefiltered, build a temporary prefiltered view.
    var temp_map: ?map_mod.DensityMap = null;
    defer if (temp_map) |*tm| tm.deinit();
    const dm: *const map_mod.DensityMap = if (opts.interp == .cubic and dm_in.bspline_coeffs == null) blk: {
        const cloned_vox = try allocator.dupe(f32, dm_in.voxels);
        temp_map = .{
            .allocator = allocator,
            .header = dm_in.header,
            .voxels = cloned_vox,
            .dims_crs = dm_in.dims_crs,
            .crs_to_xyz = dm_in.crs_to_xyz,
            .xyz_to_crs = dm_in.xyz_to_crs,
            .voxel_size = dm_in.voxel_size,
            .origin_xyz = dm_in.origin_xyz,
            .is_orthogonal = dm_in.is_orthogonal,
            .grid_to_cart = dm_in.grid_to_cart,
            .cart_to_grid = dm_in.cart_to_grid,
        };
        try temp_map.?.ensureCubicBSpline();
        break :blk &temp_map.?;
    } else dm_in;

    const n_atoms = mdl.atoms.len;
    const pts = try mdl.positions(allocator);
    defer allocator.free(pts);

    // Exact Voronoi exclusion requires checking all atoms j with ||a_j - a_i|| < 2 * max_rad.
    const reach = 2.0 * opts.max_rad;
    var grid = try commons.spatial.Grid.init(allocator, pts, reach);
    defer if (grid) |*g| g.deinit(allocator);

    const n_shells: usize = @as(usize, @intFromFloat(@floor(opts.max_rad / opts.rad_step + 1e-9))) + 1;
    const radii = try allocator.alloc(f64, n_shells);
    defer allocator.free(radii);
    const ref_vals = try allocator.alloc(f64, n_shells);
    defer allocator.free(ref_vals);
    const inv_2s2 = 1.0 / (2.0 * opts.sigma_ref * opts.sigma_ref);
    for (0..n_shells) |k| {
        const r = @as(f64, @floatFromInt(k)) * opts.rad_step;
        radii[k] = r;
        ref_vals[k] = @exp(-r * r * inv_2s2);
    }

    const dirs = try generateFibonacciSphere(allocator, opts.points_per_shell);
    defer allocator.free(dirs);

    const per_atom = try allocator.alloc(AtomQScore, n_atoms);
    errdefer allocator.free(per_atom);

    const Ctx = struct {
        dm: *const map_mod.DensityMap,
        atoms: []const model_mod.Atom,
        pts: []const [3]f64,
        grid: ?*const commons.spatial.Grid,
        radii: []const f64,
        ref_vals: []const f64,
        dirs: []const [3]f64,
        interp: map_mod.InterpMode,
        max_nbr_d2: f64,
        out: []AtomQScore,

        fn work(ctx: @This(), start: usize, end: usize) void {
            var nbr_buf: [256]simd.Vec3 = undefined;
            var nbr_overflow = false;
            var nbr_count: usize = 0;

            for (start..end) |ai| {
                const center = ctx.pts[ai];
                const a = ctx.atoms[ai];
                nbr_count = 0;
                nbr_overflow = false;

                // Gather neighboring atoms within 2 * max_rad (exact for Voronoi exclusion).
                if (ctx.grid) |g| {
                    if (g.neighbors(center)) |it_val| {
                        var it = it_val;
                        while (it.next()) |ji_u32| {
                            const ji: usize = ji_u32;
                            if (ji == ai) continue;
                            const q = ctx.pts[ji];
                            const dx = q[0] - center[0];
                            const dy = q[1] - center[1];
                            const dz = q[2] - center[2];
                            if (dx * dx + dy * dy + dz * dz < ctx.max_nbr_d2) {
                                if (nbr_count < nbr_buf.len) {
                                    nbr_buf[nbr_count] = .{ .x = q[0], .y = q[1], .z = q[2] };
                                    nbr_count += 1;
                                } else {
                                    nbr_overflow = true;
                                }
                            }
                        }
                    } else {
                        nbr_overflow = true;
                    }
                } else {
                    nbr_overflow = true;
                }

                // Exact online Pearson accumulation over all retained (map_val, ref_val) points.
                var n_samp: usize = 0;
                var mx: f64 = 0.0;
                var my: f64 = 0.0;
                var sxx: f64 = 0.0;
                var syy: f64 = 0.0;
                var sxy: f64 = 0.0;

                // Shell 0: r = 0.0 (atom center)
                if (ctx.dm.sample(center, ctx.interp)) |v0| {
                    const y0 = ctx.ref_vals[0];
                    n_samp += 1;
                    mx = v0;
                    my = y0;
                }

                // Shells r > 0
                for (1..ctx.radii.len) |si| {
                    const r = ctx.radii[si];
                    const r2 = r * r;
                    const yr = ctx.ref_vals[si];
                    // Slight tolerance avoids dropping points strictly equidistant to self vs neighbor
                    // due to floating-point rounding while matching `||p - a_j|| < r`.
                    const excl_r2 = r2 * (1.0 - 1e-12);

                    for (ctx.dirs) |d| {
                        const px = center[0] + r * d[0];
                        const py = center[1] + r * d[1];
                        const pz = center[2] + r * d[2];

                        const blocked = if (!nbr_overflow)
                            isCloserToAnySimd(.{ .x = px, .y = py, .z = pz }, nbr_buf[0..nbr_count], excl_r2)
                        else
                            isCloserToAnyBrute(ctx.pts, ai, .{ px, py, pz }, excl_r2);

                        if (blocked) continue;
                        const val = ctx.dm.sample(.{ px, py, pz }, ctx.interp) orelse continue;

                        n_samp += 1;
                        const nf: f64 = @floatFromInt(n_samp);
                        const dx = val - mx;
                        const dy = yr - my;
                        mx += dx / nf;
                        my += dy / nf;
                        sxx += dx * (val - mx);
                        syy += dy * (yr - my);
                        sxy += dx * (yr - my);
                    }
                }

                const q_val: f64 = if (n_samp < 2)
                    std.math.nan(f64)
                else blk: {
                    const denom = @sqrt(sxx * syy);
                    break :blk if (denom <= 1e-30) 0.0 else std.math.clamp(sxy / denom, -1.0, 1.0);
                };

                ctx.out[ai] = .{
                    .serial = a.serial,
                    .chain_id = a.chain_id,
                    .res_name = a.res_name,
                    .res_seq = a.res_seq,
                    .atom_name = a.name,
                    .is_backbone = a.is_backbone,
                    .q_score = q_val,
                    .n_samples = n_samp,
                };
            }
        }
    };

    try commons.thread.parallelForRange(allocator, n_atoms, .{ .n_threads = opts.threads }, Ctx{
        .dm = dm,
        .atoms = mdl.atoms,
        .pts = pts,
        .grid = if (grid) |*g| g else null,
        .radii = radii,
        .ref_vals = ref_vals,
        .dirs = dirs,
        .interp = opts.interp,
        .max_nbr_d2 = reach * reach * (1.0 + 1e-9),
        .out = per_atom,
    }, Ctx.work);

    // Aggregate global & per-residue statistics.
    var sum_q: f64 = 0.0;
    var n_valid: usize = 0;
    var sum_bb: f64 = 0.0;
    var n_bb: usize = 0;
    var sum_sc: f64 = 0.0;
    var n_sc: usize = 0;
    var min_q: f64 = std.math.inf(f64);
    var max_q: f64 = -std.math.inf(f64);

    for (per_atom) |aq| {
        if (!std.math.isFinite(aq.q_score)) continue;
        sum_q += aq.q_score;
        n_valid += 1;
        min_q = @min(min_q, aq.q_score);
        max_q = @max(max_q, aq.q_score);
        if (aq.is_backbone) {
            sum_bb += aq.q_score;
            n_bb += 1;
        } else {
            sum_sc += aq.q_score;
            n_sc += 1;
        }
    }

    const per_res = try allocator.alloc(ResidueQScore, mdl.residues.len);
    for (mdl.residues, 0..) |res, ri| {
        var rq: f64 = 0;
        var rn: usize = 0;
        var rbb: f64 = 0;
        var rnbb: usize = 0;
        var rsc: f64 = 0;
        var rnsc: usize = 0;
        for (per_atom[res.atom_start..res.atom_end]) |aq| {
            if (!std.math.isFinite(aq.q_score)) continue;
            rq += aq.q_score;
            rn += 1;
            if (aq.is_backbone) {
                rbb += aq.q_score;
                rnbb += 1;
            } else {
                rsc += aq.q_score;
                rnsc += 1;
            }
        }
        per_res[ri] = .{
            .chain_id = res.chain_id,
            .res_name = res.res_name,
            .res_seq = res.res_seq,
            .i_code = res.i_code,
            .n_atoms = res.atom_end - res.atom_start,
            .q_mean = if (rn > 0) rq / @as(f64, @floatFromInt(rn)) else std.math.nan(f64),
            .q_backbone = if (rnbb > 0) rbb / @as(f64, @floatFromInt(rnbb)) else std.math.nan(f64),
            .q_sidechain = if (rnsc > 0) rsc / @as(f64, @floatFromInt(rnsc)) else std.math.nan(f64),
        };
    }

    return .{
        .allocator = allocator,
        .mean_q = if (n_valid > 0) sum_q / @as(f64, @floatFromInt(n_valid)) else std.math.nan(f64),
        .mean_backbone_q = if (n_bb > 0) sum_bb / @as(f64, @floatFromInt(n_bb)) else std.math.nan(f64),
        .mean_sidechain_q = if (n_sc > 0) sum_sc / @as(f64, @floatFromInt(n_sc)) else std.math.nan(f64),
        .min_q = if (n_valid > 0) min_q else std.math.nan(f64),
        .max_q = if (n_valid > 0) max_q else std.math.nan(f64),
        .n_atoms = n_valid,
        .per_atom = per_atom,
        .per_residue = per_res,
    };
}

inline fn isCloserToAnySimd(p: simd.Vec3, nbrs: []const simd.Vec3, excl_r2: f64) bool {
    var i: usize = 0;
    while (i + 4 <= nbrs.len) : (i += 4) {
        const d2 = simd.distanceSquaredBatch4(p, nbrs[i..][0..4].*);
        if (d2[0] < excl_r2 or d2[1] < excl_r2 or d2[2] < excl_r2 or d2[3] < excl_r2) {
            return true;
        }
    }
    while (i < nbrs.len) : (i += 1) {
        const dx = p.x - nbrs[i].x;
        const dy = p.y - nbrs[i].y;
        const dz = p.z - nbrs[i].z;
        if (dx * dx + dy * dy + dz * dz < excl_r2) return true;
    }
    return false;
}

fn isCloserToAnyBrute(pts: []const [3]f64, skip_idx: usize, p: [3]f64, excl_r2: f64) bool {
    for (pts, 0..) |q, j| {
        if (j == skip_idx) continue;
        const dx = p[0] - q[0];
        const dy = p[1] - q[1];
        const dz = p[2] - q[2];
        if (dx * dx + dy * dy + dz * dz < excl_r2) return true;
    }
    return false;
}

test "isolated Gaussian atom with sigma=0.6 A yields Q-score ~1.0" {
    const alloc = std.testing.allocator;
    const sample = "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 10.00           C\n";
    var mdl = try model_mod.parseSlice(alloc, sample, false, .{});
    defer mdl.deinit();

    var dm = try map_mod.DensityMap.initEmpty(alloc, 41, 41, 41, .{ 0.5, 0.5, 0.5 }, .{ 0, 0, 0 });
    defer dm.deinit();
    const inv = 1.0 / (2.0 * 0.6 * 0.6);
    for (0..41) |s| {
        for (0..41) |r| {
            for (0..41) |c| {
                const wp = dm.crsToCart(.{ @floatFromInt(c), @floatFromInt(r), @floatFromInt(s) });
                const dx = wp[0] - 10.0;
                const dy = wp[1] - 10.0;
                const dz = wp[2] - 10.0;
                dm.setCrs(c, r, s, @floatCast(@exp(-(dx * dx + dy * dy + dz * dz) * inv)));
            }
        }
    }

    var q = try compute(alloc, &dm, &mdl, .{ .threads = 1 });
    defer q.deinit();
    try std.testing.expect(q.mean_q > 0.995);
}
