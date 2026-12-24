//! Multi-threaded simulated density synthesis and Real-Space Correlation Coefficients (RSCC).
//!
//! Computes all four standard cryo-EM / crystallographic map-model correlation metrics
//! (Afonine et al., *Acta Cryst. D* 2018):
//! - `CC_mask`: Pearson correlation inside the atomic mask (voxels within `mask_radius` Å of any atom).
//! - `CC_box`: Pearson correlation over the rectangular bounding box around the model.
//! - `CC_volume`: Pearson correlation over the `N_mask` highest-density voxels of `ρ_calc`.
//! - `CC_peaks`: Pearson correlation over the union of the `N_mask` highest-density voxels
//!   of `ρ_calc` and the `N_mask` highest-density voxels of `ρ_obs`.
//! Plus per-residue RSCC (evaluated against the full model's `ρ_calc` so neighbor tails
//! are included accurately) and per-chain summaries.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const map_mod = @import("map.zig");
const model_mod = @import("model.zig");
const scat = @import("scattering.zig");

pub const Options = struct {
    resolution: f64 = 3.0,
    mask_radius: f64 = 2.5,
    box_padding: f64 = 2.0,
    scattering: scat.ScatteringModel = .single,
    use_b_factor: bool = false,
    sigma_override: ?f64 = null,
    threads: usize = 0,
};

pub const ResidueRscc = struct {
    chain_id: []const u8,
    res_name: []const u8,
    res_seq: i32,
    i_code: u8,
    n_atoms: usize,
    n_voxels: usize,
    rscc: f64,
};

pub const ChainRscc = struct {
    chain_id: []const u8,
    n_residues: usize,
    mean_rscc: f64,
    min_rscc: f64,
    max_rscc: f64,
};

pub const Result = struct {
    allocator: Allocator,
    cc_mask: f64,
    cc_box: f64,
    cc_volume: f64,
    cc_peaks: f64,
    n_mask_voxels: usize,
    n_box_voxels: usize,
    n_volume_voxels: usize,
    n_peaks_voxels: usize,
    per_residue: []ResidueRscc,
    per_chain: []ChainRscc,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.per_residue);
        self.allocator.free(self.per_chain);
        self.* = undefined;
    }
};

/// Synthesize a simulated atomic electron density map on the exact grid geometry of `template`
/// (with identical `origin_xyz`, `voxel_size`, `crs_to_xyz`, and `dims_crs`).
/// Parallelized cleanly over Z/section slices via `zbiokit_commons.thread.parallelForRange`.
pub fn synthesizeDensity(
    allocator: Allocator,
    template: *const map_mod.DensityMap,
    mdl: *const model_mod.Model,
    opts: Options,
) !map_mod.DensityMap {
    const n = template.voxelCount();
    const voxels = try allocator.alloc(f32, n);
    errdefer allocator.free(voxels);
    @memset(voxels, 0.0);

    // Precompute per-atom kernels and CRS bounding boxes.
    const AtomEntry = struct {
        pos: [3]f64,
        kernel: scat.AtomKernel,
        s_lo: usize,
        s_hi: usize,
        r_lo: usize,
        r_hi: usize,
        c_lo: usize,
        c_hi: usize,
    };

    var entries: std.ArrayList(AtomEntry) = .empty;
    defer entries.deinit(allocator);
    try entries.ensureTotalCapacity(allocator, mdl.atoms.len);

    const nx = template.dims_crs[0];
    const ny = template.dims_crs[1];
    const nz = template.dims_crs[2];
    const max_c: f64 = @floatFromInt(nx - 1);
    const max_r: f64 = @floatFromInt(ny - 1);
    const max_s: f64 = @floatFromInt(nz - 1);

    for (mdl.atoms) |a| {
        const k = scat.buildAtomKernel(
            a.atomic_number,
            a.occupancy,
            a.b_factor,
            opts.resolution,
            opts.scattering,
            opts.use_b_factor,
            opts.sigma_override,
        );
        const cutoff = @sqrt(k.cutoff_sq);
        const crs = template.cartToCrs(a.pos);
        const pad_c = cutoff / template.voxel_size[template.crs_to_xyz[0]];
        const pad_r = cutoff / template.voxel_size[template.crs_to_xyz[1]];
        const pad_s = cutoff / template.voxel_size[template.crs_to_xyz[2]];

        const c_lo_f = crs[0] - pad_c;
        const c_hi_f = crs[0] + pad_c;
        const r_lo_f = crs[1] - pad_r;
        const r_hi_f = crs[1] + pad_r;
        const s_lo_f = crs[2] - pad_s;
        const s_hi_f = crs[2] + pad_s;

        if (c_hi_f < 0 or c_lo_f > max_c or r_hi_f < 0 or r_lo_f > max_r or s_hi_f < 0 or s_lo_f > max_s) {
            continue;
        }
        try entries.append(allocator, .{
            .pos = a.pos,
            .kernel = k,
            .c_lo = @intFromFloat(@max(0.0, @floor(c_lo_f))),
            .c_hi = @intFromFloat(@min(max_c, @ceil(c_hi_f))),
            .r_lo = @intFromFloat(@max(0.0, @floor(r_lo_f))),
            .r_hi = @intFromFloat(@min(max_r, @ceil(r_hi_f))),
            .s_lo = @intFromFloat(@max(0.0, @floor(s_lo_f))),
            .s_hi = @intFromFloat(@min(max_s, @ceil(s_hi_f))),
        });
    }

    // Build per-slice atom index lists (CSR) so each thread owns disjoint Z slices with zero locks.
    const counts = try allocator.alloc(usize, nz);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (entries.items) |e| {
        for (e.s_lo..e.s_hi + 1) |s| counts[s] += 1;
    }
    const offsets = try allocator.alloc(usize, nz + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..nz) |s| offsets[s + 1] = offsets[s] + counts[s];
    const total_refs = offsets[nz];
    const slice_atoms = try allocator.alloc(u32, total_refs);
    defer allocator.free(slice_atoms);
    const fill = try allocator.dupe(usize, offsets[0..nz]);
    defer allocator.free(fill);
    for (entries.items, 0..) |e, ai| {
        for (e.s_lo..e.s_hi + 1) |s| {
            slice_atoms[fill[s]] = @intCast(ai);
            fill[s] += 1;
        }
    }

    const Ctx = struct {
        template: *const map_mod.DensityMap,
        voxels: []f32,
        entries: []const AtomEntry,
        offsets: []const usize,
        slice_atoms: []const u32,
        nx: usize,
        ny: usize,

        fn work(ctx: @This(), s_start: usize, s_end: usize) void {
            for (s_start..s_end) |s| {
                const refs = ctx.slice_atoms[ctx.offsets[s]..ctx.offsets[s + 1]];
                if (refs.len == 0) continue;
                const sf: f64 = @floatFromInt(s);
                const s_off = s * ctx.ny;
                for (refs) |ai| {
                    const e = ctx.entries[ai];
                    for (e.r_lo..e.r_hi + 1) |r| {
                        const rf: f64 = @floatFromInt(r);
                        const row_off = (s_off + r) * ctx.nx;
                        for (e.c_lo..e.c_hi + 1) |c| {
                            const wp = ctx.template.crsToCart(.{ @floatFromInt(c), rf, sf });
                            const dx = wp[0] - e.pos[0];
                            const dy = wp[1] - e.pos[1];
                            const dz = wp[2] - e.pos[2];
                            const d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= e.kernel.cutoff_sq) {
                                ctx.voxels[row_off + c] += @floatCast(scat.evalKernel(&e.kernel, d2));
                            }
                        }
                    }
                }
            }
        }
    };

    try commons.thread.parallelForRange(allocator, nz, .{ .n_threads = opts.threads }, Ctx{
        .template = template,
        .voxels = voxels,
        .entries = entries.items,
        .offsets = offsets,
        .slice_atoms = slice_atoms,
        .nx = nx,
        .ny = ny,
    }, Ctx.work);

    return .{
        .allocator = allocator,
        .header = template.header,
        .voxels = voxels,
        .dims_crs = template.dims_crs,
        .crs_to_xyz = template.crs_to_xyz,
        .xyz_to_crs = template.xyz_to_crs,
        .voxel_size = template.voxel_size,
        .origin_xyz = template.origin_xyz,
        .is_orthogonal = template.is_orthogonal,
        .grid_to_cart = template.grid_to_cart,
        .cart_to_grid = template.cart_to_grid,
    };
}

/// Compute global (`CC_mask`, `CC_box`, `CC_volume`, `CC_peaks`) and per-residue/per-chain RSCC.
pub fn compute(
    allocator: Allocator,
    obs_full: *const map_mod.DensityMap,
    mdl: *const model_mod.Model,
    opts: Options,
) !Result {
    const pts = try mdl.positions(allocator);
    defer allocator.free(pts);

    // Work on a cropped sub-volume covering the model + generous padding so huge EMDB boxes stay fast.
    const pad = @max(opts.mask_radius, opts.box_padding) + 4.0 * scat.default_res_sigma_factor * opts.resolution + 2.0;
    var obs = try obs_full.cropAroundPoints(allocator, pts, pad);
    defer obs.deinit();

    var calc = try synthesizeDensity(allocator, &obs, mdl, opts);
    defer calc.deinit();

    const nx = obs.dims_crs[0];
    const ny = obs.dims_crs[1];
    const nz = obs.dims_crs[2];
    const n_vox = obs.voxelCount();

    // Build atomic mask at `opts.mask_radius`.
    const mask = try allocator.alloc(bool, n_vox);
    defer allocator.free(mask);
    @memset(mask, false);

    const mr2 = opts.mask_radius * opts.mask_radius;
    for (pts) |p| {
        markSphere(&obs, mask, p, opts.mask_radius, mr2);
    }

    // 1. CC_mask
    var obs_mask_vals: std.ArrayList(f64) = .empty;
    defer obs_mask_vals.deinit(allocator);
    var calc_mask_vals: std.ArrayList(f64) = .empty;
    defer calc_mask_vals.deinit(allocator);

    for (0..n_vox) |i| {
        if (mask[i]) {
            try obs_mask_vals.append(allocator, obs.voxels[i]);
            try calc_mask_vals.append(allocator, calc.voxels[i]);
        }
    }
    const n_mask = obs_mask_vals.items.len;
    const cc_mask = pearson(obs_mask_vals.items, calc_mask_vals.items);

    // 2. CC_box (tight box around model + box_padding)
    var min_crs = obs.cartToCrs(pts[0]);
    var max_crs = min_crs;
    for (pts[1..]) |p| {
        const c = obs.cartToCrs(p);
        for (0..3) |a| {
            min_crs[a] = @min(min_crs[a], c[a]);
            max_crs[a] = @max(max_crs[a], c[a]);
        }
    }
    var blo: [3]usize = undefined;
    var bhi: [3]usize = undefined;
    for (0..3) |a| {
        const bp = opts.box_padding / obs.voxel_size[obs.crs_to_xyz[a]];
        const max_i: f64 = @floatFromInt(obs.dims_crs[a] - 1);
        blo[a] = @intFromFloat(@max(0.0, @floor(min_crs[a] - bp)));
        bhi[a] = @intFromFloat(@min(max_i, @ceil(max_crs[a] + bp)));
    }
    var box_acc = PearsonAccum{};
    for (blo[2]..bhi[2] + 1) |s| {
        for (blo[1]..bhi[1] + 1) |r| {
            const row = (s * ny + r) * nx;
            for (blo[0]..bhi[0] + 1) |c| {
                const idx = row + c;
                box_acc.add(obs.voxels[idx], calc.voxels[idx]);
            }
        }
    }
    const cc_box = box_acc.finish();

    // 3. CC_volume & 4. CC_peaks (using N_mask highest voxels in calc and obs)
    const n_top = @min(n_mask, n_vox);
    var cc_volume: f64 = std.math.nan(f64);
    var cc_peaks: f64 = std.math.nan(f64);
    var n_peaks: usize = 0;

    if (n_top > 0) {
        const calc_thresh = nthLargest(allocator, calc.voxels, n_top);
        const obs_thresh = nthLargest(allocator, obs.voxels, n_top);

        var vol_acc = PearsonAccum{};
        var peaks_acc = PearsonAccum{};
        // Match exact top-N tie behavior by preferring strict '>' first, then '=='.
        var calc_taken: usize = 0;
        var obs_taken: usize = 0;
        const in_calc = try allocator.alloc(bool, n_vox);
        defer allocator.free(in_calc);
        const in_obs = try allocator.alloc(bool, n_vox);
        defer allocator.free(in_obs);
        @memset(in_calc, false);
        @memset(in_obs, false);

        for (0..n_vox) |i| {
            if (calc.voxels[i] > calc_thresh) {
                in_calc[i] = true;
                calc_taken += 1;
            }
            if (obs.voxels[i] > obs_thresh) {
                in_obs[i] = true;
                obs_taken += 1;
            }
        }
        for (0..n_vox) |i| {
            if (calc_taken < n_top and !in_calc[i] and calc.voxels[i] == calc_thresh) {
                in_calc[i] = true;
                calc_taken += 1;
            }
            if (obs_taken < n_top and !in_obs[i] and obs.voxels[i] == obs_thresh) {
                in_obs[i] = true;
                obs_taken += 1;
            }
            if (in_calc[i]) vol_acc.add(obs.voxels[i], calc.voxels[i]);
            if (in_calc[i] or in_obs[i]) {
                peaks_acc.add(obs.voxels[i], calc.voxels[i]);
                n_peaks += 1;
            }
        }
        cc_volume = vol_acc.finish();
        cc_peaks = peaks_acc.finish();
    }

    // Per-residue RSCC (evaluated against the full model's `calc` map).
    const per_res = try allocator.alloc(ResidueRscc, mdl.residues.len);
    errdefer allocator.free(per_res);

    var visited = try allocator.alloc(u32, n_vox);
    defer allocator.free(visited);
    @memset(visited, 0);
    var stamp: u32 = 0;

    var rx_vals: std.ArrayList(f64) = .empty;
    defer rx_vals.deinit(allocator);
    var ry_vals: std.ArrayList(f64) = .empty;
    defer ry_vals.deinit(allocator);

    for (mdl.residues, 0..) |res, ri| {
        stamp += 1;
        rx_vals.clearRetainingCapacity();
        ry_vals.clearRetainingCapacity();

        for (res.atom_start..res.atom_end) |ai| {
            const p = pts[ai];
            const c = obs.cartToCrs(p);
            const pad_c = opts.mask_radius / obs.voxel_size[obs.crs_to_xyz[0]];
            const pad_r = opts.mask_radius / obs.voxel_size[obs.crs_to_xyz[1]];
            const pad_s = opts.mask_radius / obs.voxel_size[obs.crs_to_xyz[2]];
            const c_lo: usize = @intFromFloat(@max(0.0, @floor(c[0] - pad_c)));
            const c_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nx - 1)), @ceil(c[0] + pad_c)));
            const r_lo: usize = @intFromFloat(@max(0.0, @floor(c[1] - pad_r)));
            const r_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(ny - 1)), @ceil(c[1] + pad_r)));
            const s_lo: usize = @intFromFloat(@max(0.0, @floor(c[2] - pad_s)));
            const s_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nz - 1)), @ceil(c[2] + pad_s)));

            for (s_lo..s_hi + 1) |s| {
                const sf: f64 = @floatFromInt(s);
                const s_off = s * ny;
                for (r_lo..r_hi + 1) |r| {
                    const rf: f64 = @floatFromInt(r);
                    const row_off = (s_off + r) * nx;
                    for (c_lo..c_hi + 1) |col| {
                        const idx = row_off + col;
                        if (visited[idx] == stamp) continue;
                        const wp = obs.crsToCart(.{ @floatFromInt(col), rf, sf });
                        const dx = wp[0] - p[0];
                        const dy = wp[1] - p[1];
                        const dz = wp[2] - p[2];
                        if (dx * dx + dy * dy + dz * dz <= mr2) {
                            visited[idx] = stamp;
                            try rx_vals.append(allocator, obs.voxels[idx]);
                            try ry_vals.append(allocator, calc.voxels[idx]);
                        }
                    }
                }
            }
        }
        per_res[ri] = .{
            .chain_id = res.chain_id,
            .res_name = res.res_name,
            .res_seq = res.res_seq,
            .i_code = res.i_code,
            .n_atoms = res.atom_end - res.atom_start,
            .n_voxels = rx_vals.items.len,
            .rscc = pearson(rx_vals.items, ry_vals.items),
        };
    }

    // Per-chain summary.
    var chains: std.ArrayList(ChainRscc) = .empty;
    errdefer chains.deinit(allocator);
    for (per_res) |rr| {
        if (!std.math.isFinite(rr.rscc)) continue;
        var found: ?*ChainRscc = null;
        for (chains.items) |*ch| {
            if (std.mem.eql(u8, ch.chain_id, rr.chain_id)) {
                found = ch;
                break;
            }
        }
        if (found) |ch| {
            ch.mean_rscc += rr.rscc;
            ch.min_rscc = @min(ch.min_rscc, rr.rscc);
            ch.max_rscc = @max(ch.max_rscc, rr.rscc);
            ch.n_residues += 1;
        } else {
            try chains.append(allocator, .{
                .chain_id = rr.chain_id,
                .n_residues = 1,
                .mean_rscc = rr.rscc,
                .min_rscc = rr.rscc,
                .max_rscc = rr.rscc,
            });
        }
    }
    for (chains.items) |*ch| {
        if (ch.n_residues > 0) ch.mean_rscc /= @as(f64, @floatFromInt(ch.n_residues));
    }

    return .{
        .allocator = allocator,
        .cc_mask = cc_mask,
        .cc_box = cc_box,
        .cc_volume = cc_volume,
        .cc_peaks = cc_peaks,
        .n_mask_voxels = n_mask,
        .n_box_voxels = box_acc.n,
        .n_volume_voxels = n_top,
        .n_peaks_voxels = n_peaks,
        .per_residue = per_res,
        .per_chain = try chains.toOwnedSlice(allocator),
    };
}

fn markSphere(dm: *const map_mod.DensityMap, mask: []bool, p: [3]f64, radius: f64, r2: f64) void {
    const nx = dm.dims_crs[0];
    const ny = dm.dims_crs[1];
    const nz = dm.dims_crs[2];
    const c = dm.cartToCrs(p);
    const pad_c = radius / dm.voxel_size[dm.crs_to_xyz[0]];
    const pad_r = radius / dm.voxel_size[dm.crs_to_xyz[1]];
    const pad_s = radius / dm.voxel_size[dm.crs_to_xyz[2]];
    const c_lo: usize = @intFromFloat(@max(0.0, @floor(c[0] - pad_c)));
    const c_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nx - 1)), @ceil(c[0] + pad_c)));
    const r_lo: usize = @intFromFloat(@max(0.0, @floor(c[1] - pad_r)));
    const r_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(ny - 1)), @ceil(c[1] + pad_r)));
    const s_lo: usize = @intFromFloat(@max(0.0, @floor(c[2] - pad_s)));
    const s_hi: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nz - 1)), @ceil(c[2] + pad_s)));
    for (s_lo..s_hi + 1) |s| {
        const sf: f64 = @floatFromInt(s);
        const s_off = s * ny;
        for (r_lo..r_hi + 1) |r| {
            const rf: f64 = @floatFromInt(r);
            const row_off = (s_off + r) * nx;
            for (c_lo..c_hi + 1) |col| {
                const idx = row_off + col;
                if (mask[idx]) continue;
                const wp = dm.crsToCart(.{ @floatFromInt(col), rf, sf });
                const dx = wp[0] - p[0];
                const dy = wp[1] - p[1];
                const dz = wp[2] - p[2];
                if (dx * dx + dy * dy + dz * dz <= r2) {
                    mask[idx] = true;
                }
            }
        }
    }
}

pub const PearsonAccum = struct {
    n: usize = 0,
    mx: f64 = 0.0,
    my: f64 = 0.0,
    sxx: f64 = 0.0,
    syy: f64 = 0.0,
    sxy: f64 = 0.0,

    pub inline fn add(self: *PearsonAccum, x: f64, y: f64) void {
        self.n += 1;
        const nf: f64 = @floatFromInt(self.n);
        const dx = x - self.mx;
        const dy = y - self.my;
        self.mx += dx / nf;
        self.my += dy / nf;
        const dx2 = x - self.mx;
        const dy2 = y - self.my;
        self.sxx += dx * dx2;
        self.syy += dy * dy2;
        self.sxy += dx * dy2;
    }

    pub fn finish(self: *const PearsonAccum) f64 {
        if (self.n < 2) return std.math.nan(f64);
        const denom = @sqrt(self.sxx * self.syy);
        if (denom <= 1e-30) return 0.0;
        return std.math.clamp(self.sxy / denom, -1.0, 1.0);
    }
};

pub fn pearson(xs: []const f64, ys: []const f64) f64 {
    if (xs.len != ys.len or xs.len < 2) return std.math.nan(f64);
    var sx: f64 = 0.0;
    var sy: f64 = 0.0;
    for (xs, ys) |x, y| {
        sx += x;
        sy += y;
    }
    const inv = 1.0 / @as(f64, @floatFromInt(xs.len));
    const mx = sx * inv;
    const my = sy * inv;
    var sxx: f64 = 0.0;
    var syy: f64 = 0.0;
    var sxy: f64 = 0.0;
    for (xs, ys) |x, y| {
        const dx = x - mx;
        const dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    const denom = @sqrt(sxx * syy);
    if (denom <= 1e-30) return 0.0;
    return std.math.clamp(sxy / denom, -1.0, 1.0);
}

fn nthLargest(allocator: Allocator, values: []const f32, n_top: usize) f32 {
    if (values.len == 0) return 0.0;
    const buf = allocator.dupe(f32, values) catch return 0.0;
    defer allocator.free(buf);
    const k = if (n_top >= buf.len) 0 else buf.len - n_top;
    var lo: usize = 0;
    var hi: usize = buf.len - 1;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (buf[mid] < buf[lo]) std.mem.swap(f32, &buf[lo], &buf[mid]);
        if (buf[hi] < buf[lo]) std.mem.swap(f32, &buf[lo], &buf[hi]);
        if (buf[mid] < buf[hi]) std.mem.swap(f32, &buf[mid], &buf[hi]);
        const pivot = buf[hi];

        // 3-way partition (Dutch National Flag): guarantees O(N) even with millions of 0.0 voxels.
        var lt: usize = lo;
        var i: usize = lo;
        var gt: usize = hi;
        while (i <= gt) {
            if (buf[i] < pivot) {
                std.mem.swap(f32, &buf[lt], &buf[i]);
                lt += 1;
                i += 1;
            } else if (buf[i] > pivot) {
                std.mem.swap(f32, &buf[i], &buf[gt]);
                if (gt == 0) break;
                gt -= 1;
            } else {
                i += 1;
            }
        }
        if (k < lt) {
            hi = if (lt == 0) 0 else lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return pivot;
        }
    }
    return buf[lo];
}

test "synthetic self-density yields RSCC == 1.0 across all metrics" {
    const alloc = std.testing.allocator;
    const sample =
        \\ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1      11.450  10.000  10.000  1.00 20.00           C
        \\ATOM      3  C   ALA A   1      12.100  11.300  10.000  1.00 20.00           C
        \\ATOM      4  O   ALA A   1      11.500  12.400  10.000  1.00 20.00           O
        \\
    ;
    var mdl = try model_mod.parseSlice(alloc, sample, false, .{});
    defer mdl.deinit();

    var tmpl = try map_mod.DensityMap.initEmpty(alloc, 30, 30, 30, .{ 0.8, 0.8, 0.8 }, .{ 0, 0, 0 });
    defer tmpl.deinit();

    var synth = try synthesizeDensity(alloc, &tmpl, &mdl, .{ .resolution = 3.0, .threads = 2 });
    defer synth.deinit();

    var res = try compute(alloc, &synth, &mdl, .{ .resolution = 3.0, .mask_radius = 2.5, .threads = 2 });
    defer res.deinit();

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.cc_mask, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.cc_box, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.cc_volume, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.cc_peaks, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.per_residue[0].rscc, 1e-6);
}
