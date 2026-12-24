//! MRC2014 / CCP4 density map engine built directly on `zbiokit_commons.io.grid`.
//!
//! Features:
//! - Exact MRC2014 coordinate <-> voxel transform handling `MAPC/MAPR/MAPS` axis
//!   permutation, `ORIGIN`, `NXSTART/NYSTART/NZSTART`, `CELLA / MX,MY,MZ`, and
//!   general unit cell angles (`alpha, beta, gamma`).
//! - Transparent `.mrc.gz` / `.map.gz` / `.zst` loading via `zbiokit_commons.io.compress`.
//! - Trilinear interpolation (+ analytical spatial gradient) and exact prefiltered
//!   cubic B-spline interpolation (Unser, Aldroubi, Eden 1993).
//! - Exact map statistics (min, max, mean, population std, percentiles via quickselect).
//! - Separable 3D Gaussian smoothing (for multi-scale rigid-body fitting).
//! - Sub-volume cropping (preserving world coordinates), spherical masking, and MRC2014 writing.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const mrc = commons.io.grid.mrc;
const compress = commons.io.compress;

pub const Error = error{
    InvalidAxisOrder,
    InvalidVoxelSize,
    EmptyCrop,
} || mrc.Error || compress.Error;

pub const OriginMode = enum {
    /// MRC2014/Chimera convention: use `ORIGIN` if any component is non-zero,
    /// otherwise `NSTART * voxel_size` mapped through `(MAPC, MAPR, MAPS)`.
    auto,
    /// Always use `ORIGIN` (bytes 196..207) in crystallographic Å.
    origin,
    /// Always use `(NXSTART, NYSTART, NZSTART)` mapped through `(MAPC, MAPR, MAPS)`.
    nstart,
    /// Sum both `ORIGIN` and `NSTART * voxel_size` (for rare legacy maps).
    both,
};

pub const InterpMode = enum {
    trilinear,
    cubic,
};

pub const Stats = struct {
    count: usize,
    min: f64,
    max: f64,
    mean: f64,
    std_dev: f64,
    p01: f64,
    p05: f64,
    p25: f64,
    p50: f64,
    p75: f64,
    p95: f64,
    p99: f64,
    p999: f64,
};

/// 3D density map with exact MRC2014 transform metadata and optional cubic B-spline coefficients.
pub const DensityMap = struct {
    allocator: Allocator,
    header: mrc.Header,
    /// Voxels in file order `(s * ny + r) * nx + c`.
    voxels: []f32,
    /// Dimensions in file order: `dims_crs = .{ nx, ny, nz }`.
    dims_crs: [3]usize,
    /// 0-indexed crystallographic axis for each file axis (c, r, s): `0=X, 1=Y, 2=Z`.
    crs_to_xyz: [3]u2,
    /// 0-indexed file axis (c=0, r=1, s=2) for each crystallographic axis (X, Y, Z).
    xyz_to_crs: [3]u2,
    /// Voxel spacing along crystallographic axes `(X, Y, Z)` in Å.
    voxel_size: [3]f64,
    /// Cartesian Å position of file voxel `(c=0, r=0, s=0)`.
    origin_xyz: [3]f64,
    /// True if `cellb` is (90, 90, 90) within tolerance.
    is_orthogonal: bool,
    /// Fractional-to-Cartesian matrix (columns = unit cell vectors divided by M).
    /// Maps voxel shift `(dg_x, dg_y, dg_z)` along crystallographic axes to Cartesian `(dx, dy, dz)`.
    grid_to_cart: [3][3]f64,
    /// Inverse of `grid_to_cart`.
    cart_to_grid: [3][3]f64,
    /// Optional prefiltered cubic B-spline coefficients in same layout as `voxels`.
    bspline_coeffs: ?[]f32 = null,

    pub fn deinit(self: *DensityMap) void {
        self.allocator.free(self.voxels);
        if (self.bspline_coeffs) |c| self.allocator.free(c);
        self.* = undefined;
    }

    pub fn fromMrc(allocator: Allocator, raw_map: *mrc.Map, origin_mode: OriginMode) Error!DensityMap {
        const hdr = raw_map.header;
        const crs_to_xyz = try parseAxisOrder(hdr.mapc, hdr.mapr, hdr.maps);
        var xyz_to_crs: [3]u2 = undefined;
        for (crs_to_xyz, 0..) |xyz, crs_idx| {
            xyz_to_crs[xyz] = @intCast(crs_idx);
        }

        const mx: f64 = if (hdr.mx > 0) @floatFromInt(hdr.mx) else @floatFromInt(hdr.nx);
        const my: f64 = if (hdr.my > 0) @floatFromInt(hdr.my) else @floatFromInt(hdr.ny);
        const mz: f64 = if (hdr.mz > 0) @floatFromInt(hdr.mz) else @floatFromInt(hdr.nz);

        const vs: [3]f64 = .{
            if (hdr.cella[0] > 0) @as(f64, hdr.cella[0]) / mx else 1.0,
            if (hdr.cella[1] > 0) @as(f64, hdr.cella[1]) / my else 1.0,
            if (hdr.cella[2] > 0) @as(f64, hdr.cella[2]) / mz else 1.0,
        };
        if (!(vs[0] > 0 and vs[1] > 0 and vs[2] > 0)) return error.InvalidVoxelSize;

        const alpha = if (hdr.cellb[0] > 0) @as(f64, hdr.cellb[0]) else 90.0;
        const beta = if (hdr.cellb[1] > 0) @as(f64, hdr.cellb[1]) else 90.0;
        const gamma = if (hdr.cellb[2] > 0) @as(f64, hdr.cellb[2]) else 90.0;

        const is_ortho = @abs(alpha - 90.0) < 1e-3 and @abs(beta - 90.0) < 1e-3 and @abs(gamma - 90.0) < 1e-3;
        const g2c = buildGridToCartMatrix(vs, alpha, beta, gamma, is_ortho);
        const c2g = invert3x3(g2c) orelse return error.InvalidVoxelSize;

        const has_origin = hdr.origin[0] != 0.0 or hdr.origin[1] != 0.0 or hdr.origin[2] != 0.0;
        const nstart_crs = [3]f64{
            @floatFromInt(hdr.nxstart),
            @floatFromInt(hdr.nystart),
            @floatFromInt(hdr.nzstart),
        };
        var nstart_xyz: [3]f64 = .{ 0, 0, 0 };
        nstart_xyz[crs_to_xyz[0]] = nstart_crs[0];
        nstart_xyz[crs_to_xyz[1]] = nstart_crs[1];
        nstart_xyz[crs_to_xyz[2]] = nstart_crs[2];

        const nstart_cart = matVec(g2c, nstart_xyz);
        const orig_hdr: [3]f64 = .{ hdr.origin[0], hdr.origin[1], hdr.origin[2] };

        const origin_xyz: [3]f64 = switch (origin_mode) {
            .auto => if (has_origin) orig_hdr else nstart_cart,
            .origin => orig_hdr,
            .nstart => nstart_cart,
            .both => .{
                orig_hdr[0] + nstart_cart[0],
                orig_hdr[1] + nstart_cart[1],
                orig_hdr[2] + nstart_cart[2],
            },
        };

        const voxels = try allocator.dupe(f32, raw_map.voxels);
        errdefer allocator.free(voxels);

        return .{
            .allocator = allocator,
            .header = hdr,
            .voxels = voxels,
            .dims_crs = .{ hdr.nx, hdr.ny, hdr.nz },
            .crs_to_xyz = crs_to_xyz,
            .xyz_to_crs = xyz_to_crs,
            .voxel_size = vs,
            .origin_xyz = origin_xyz,
            .is_orthogonal = is_ortho,
            .grid_to_cart = g2c,
            .cart_to_grid = c2g,
        };
    }

    /// Create an empty (zero-initialized) orthogonal density map in standard `(X, Y, Z)` order.
    pub fn initEmpty(
        allocator: Allocator,
        nx: usize,
        ny: usize,
        nz: usize,
        voxel_size: [3]f64,
        origin_xyz: [3]f64,
    ) Error!DensityMap {
        if (nx == 0 or ny == 0 or nz == 0) return error.EmptyCrop;
        if (!(voxel_size[0] > 0 and voxel_size[1] > 0 and voxel_size[2] > 0)) return error.InvalidVoxelSize;
        const n = nx * ny * nz;
        const voxels = try allocator.alloc(f32, n);
        @memset(voxels, 0.0);

        const g2c = buildGridToCartMatrix(voxel_size, 90.0, 90.0, 90.0, true);
        const c2g = invert3x3(g2c).?;

        return .{
            .allocator = allocator,
            .header = .{
                .nx = @intCast(nx),
                .ny = @intCast(ny),
                .nz = @intCast(nz),
                .mode = .float32,
                .nxstart = 0,
                .nystart = 0,
                .nzstart = 0,
                .mx = @intCast(nx),
                .my = @intCast(ny),
                .mz = @intCast(nz),
                .cella = .{
                    @floatCast(voxel_size[0] * @as(f64, @floatFromInt(nx))),
                    @floatCast(voxel_size[1] * @as(f64, @floatFromInt(ny))),
                    @floatCast(voxel_size[2] * @as(f64, @floatFromInt(nz))),
                },
                .cellb = .{ 90.0, 90.0, 90.0 },
                .mapc = 1,
                .mapr = 2,
                .maps = 3,
                .dmin = 0,
                .dmax = 0,
                .dmean = 0,
                .ispg = 1,
                .nsymbt = 0,
                .origin = .{ @floatCast(origin_xyz[0]), @floatCast(origin_xyz[1]), @floatCast(origin_xyz[2]) },
                .rms = 0,
                .endian = .little,
            },
            .voxels = voxels,
            .dims_crs = .{ nx, ny, nz },
            .crs_to_xyz = .{ 0, 1, 2 },
            .xyz_to_crs = .{ 0, 1, 2 },
            .voxel_size = voxel_size,
            .origin_xyz = origin_xyz,
            .is_orthogonal = true,
            .grid_to_cart = g2c,
            .cart_to_grid = c2g,
        };
    }

    /// Load `.mrc`, `.map`, `.ccp4` (optionally `.gz`/`.zst`/`.lz4`) from disk.
    pub fn loadFile(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        origin_mode: OriginMode,
        max_file_size: usize,
    ) Error!DensityMap {
        const bytes = try compress.readFileMaybeCompressed(allocator, io, path, max_file_size);
        defer allocator.free(bytes);
        var raw = try mrc.parseAsF32(allocator, bytes);
        defer raw.deinit();
        return fromMrc(allocator, &raw, origin_mode);
    }

    pub fn voxelCount(self: *const DensityMap) usize {
        return self.dims_crs[0] * self.dims_crs[1] * self.dims_crs[2];
    }

    pub inline fn atCrs(self: *const DensityMap, c: usize, r: usize, s: usize) f32 {
        return self.voxels[(s * self.dims_crs[1] + r) * self.dims_crs[0] + c];
    }

    pub inline fn setCrs(self: *DensityMap, c: usize, r: usize, s: usize, val: f32) void {
        self.voxels[(s * self.dims_crs[1] + r) * self.dims_crs[0] + c] = val;
    }

    /// Exact transform: Cartesian `(x, y, z)` in Å -> continuous file indices `(fc, fr, fs)`.
    pub inline fn cartToCrs(self: *const DensityMap, pos: [3]f64) [3]f64 {
        const d: [3]f64 = .{
            pos[0] - self.origin_xyz[0],
            pos[1] - self.origin_xyz[1],
            pos[2] - self.origin_xyz[2],
        };
        const g = if (self.is_orthogonal)
            [3]f64{
                d[0] / self.voxel_size[0],
                d[1] / self.voxel_size[1],
                d[2] / self.voxel_size[2],
            }
        else
            matVec(self.cart_to_grid, d);
        return .{
            g[self.crs_to_xyz[0]],
            g[self.crs_to_xyz[1]],
            g[self.crs_to_xyz[2]],
        };
    }

    /// Exact inverse transform: continuous file indices `(fc, fr, fs)` -> Cartesian `(x, y, z)` in Å.
    pub inline fn crsToCart(self: *const DensityMap, crs: [3]f64) [3]f64 {
        var g: [3]f64 = undefined;
        g[self.crs_to_xyz[0]] = crs[0];
        g[self.crs_to_xyz[1]] = crs[1];
        g[self.crs_to_xyz[2]] = crs[2];
        const d = if (self.is_orthogonal)
            [3]f64{
                g[0] * self.voxel_size[0],
                g[1] * self.voxel_size[1],
                g[2] * self.voxel_size[2],
            }
        else
            matVec(self.grid_to_cart, g);
        return .{
            self.origin_xyz[0] + d[0],
            self.origin_xyz[1] + d[1],
            self.origin_xyz[2] + d[2],
        };
    }

    /// Axis-aligned bounding box of the map center-of-voxel corners in Cartesian Å.
    pub fn worldBounds(self: *const DensityMap) struct { lo: [3]f64, hi: [3]f64 } {
        const mc: f64 = @floatFromInt(self.dims_crs[0] - 1);
        const mr: f64 = @floatFromInt(self.dims_crs[1] - 1);
        const ms: f64 = @floatFromInt(self.dims_crs[2] - 1);
        const p0 = self.crsToCart(.{ 0, 0, 0 });
        var lo = p0;
        var hi = p0;
        inline for (.{ 0.0, mc }) |c| {
            inline for (.{ 0.0, mr }) |r| {
                inline for (.{ 0.0, ms }) |s| {
                    const p = self.crsToCart(.{ c, r, s });
                    for (0..3) |a| {
                        lo[a] = @min(lo[a], p[a]);
                        hi[a] = @max(hi[a], p[a]);
                    }
                }
            }
        }
        return .{ .lo = lo, .hi = hi };
    }

    /// Trilinear interpolation at continuous file indices `(fc, fr, fs)`.
    /// Returns `null` if outside `[0, dim - 1]`.
    pub fn sampleTrilinearCrs(self: *const DensityMap, fc: f64, fr: f64, fs: f64) ?f64 {
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];
        const max_c: f64 = @floatFromInt(nx - 1);
        const max_r: f64 = @floatFromInt(ny - 1);
        const max_s: f64 = @floatFromInt(nz - 1);
        if (!(fc >= 0.0 and fc <= max_c and fr >= 0.0 and fr <= max_r and fs >= 0.0 and fs <= max_s)) {
            return null;
        }
        const c0_f = @floor(fc);
        const r0_f = @floor(fr);
        const s0_f = @floor(fs);
        const c0: usize = @min(@as(usize, @intFromFloat(c0_f)), if (nx > 1) nx - 2 else 0);
        const r0: usize = @min(@as(usize, @intFromFloat(r0_f)), if (ny > 1) ny - 2 else 0);
        const s0: usize = @min(@as(usize, @intFromFloat(s0_f)), if (nz > 1) nz - 2 else 0);
        const c1 = if (nx > 1) c0 + 1 else 0;
        const r1 = if (ny > 1) r0 + 1 else 0;
        const s1 = if (nz > 1) s0 + 1 else 0;

        const tc = fc - @as(f64, @floatFromInt(c0));
        const tr = fr - @as(f64, @floatFromInt(r0));
        const ts = fs - @as(f64, @floatFromInt(s0));

        const s0_off = s0 * ny;
        const s1_off = s1 * ny;
        const v000: f64 = self.voxels[(s0_off + r0) * nx + c0];
        const v100: f64 = self.voxels[(s0_off + r0) * nx + c1];
        const v010: f64 = self.voxels[(s0_off + r1) * nx + c0];
        const v110: f64 = self.voxels[(s0_off + r1) * nx + c1];
        const v001: f64 = self.voxels[(s1_off + r0) * nx + c0];
        const v101: f64 = self.voxels[(s1_off + r0) * nx + c1];
        const v011: f64 = self.voxels[(s1_off + r1) * nx + c0];
        const v111: f64 = self.voxels[(s1_off + r1) * nx + c1];

        const c00 = v000 + (v100 - v000) * tc;
        const c10 = v010 + (v110 - v010) * tc;
        const c01 = v001 + (v101 - v001) * tc;
        const c11 = v011 + (v111 - v011) * tc;
        const c0m = c00 + (c10 - c00) * tr;
        const c1m = c01 + (c11 - c01) * tr;
        return c0m + (c1m - c0m) * ts;
    }

    pub fn sampleTrilinear(self: *const DensityMap, pos: [3]f64) ?f64 {
        const crs = self.cartToCrs(pos);
        return self.sampleTrilinearCrs(crs[0], crs[1], crs[2]);
    }

    /// Trilinear value + exact Cartesian gradient `(val, dval/dx, dval/dy, dval/dz)`.
    pub fn sampleTrilinearGrad(self: *const DensityMap, pos: [3]f64) ?struct { val: f64, grad: [3]f64 } {
        const crs = self.cartToCrs(pos);
        const fc = crs[0];
        const fr = crs[1];
        const fs = crs[2];
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];
        if (nx < 2 or ny < 2 or nz < 2) {
            const v = self.sampleTrilinearCrs(fc, fr, fs) orelse return null;
            return .{ .val = v, .grad = .{ 0, 0, 0 } };
        }
        const max_c: f64 = @floatFromInt(nx - 1);
        const max_r: f64 = @floatFromInt(ny - 1);
        const max_s: f64 = @floatFromInt(nz - 1);
        if (!(fc >= 0.0 and fc <= max_c and fr >= 0.0 and fr <= max_r and fs >= 0.0 and fs <= max_s)) {
            return null;
        }
        const c0: usize = @min(@as(usize, @intFromFloat(@floor(fc))), nx - 2);
        const r0: usize = @min(@as(usize, @intFromFloat(@floor(fr))), ny - 2);
        const s0: usize = @min(@as(usize, @intFromFloat(@floor(fs))), nz - 2);
        const tc = fc - @as(f64, @floatFromInt(c0));
        const tr = fr - @as(f64, @floatFromInt(r0));
        const ts = fs - @as(f64, @floatFromInt(s0));

        const s0_off = s0 * ny;
        const s1_off = (s0 + 1) * ny;
        const v000: f64 = self.voxels[(s0_off + r0) * nx + c0];
        const v100: f64 = self.voxels[(s0_off + r0) * nx + c0 + 1];
        const v010: f64 = self.voxels[(s0_off + r0 + 1) * nx + c0];
        const v110: f64 = self.voxels[(s0_off + r0 + 1) * nx + c0 + 1];
        const v001: f64 = self.voxels[(s1_off + r0) * nx + c0];
        const v101: f64 = self.voxels[(s1_off + r0) * nx + c0 + 1];
        const v011: f64 = self.voxels[(s1_off + r0 + 1) * nx + c0];
        const v111: f64 = self.voxels[(s1_off + r0 + 1) * nx + c0 + 1];

        const c00 = v000 + (v100 - v000) * tc;
        const c10 = v010 + (v110 - v010) * tc;
        const c01 = v001 + (v101 - v001) * tc;
        const c11 = v011 + (v111 - v011) * tc;
        const c0m = c00 + (c10 - c00) * tr;
        const c1m = c01 + (c11 - c01) * tr;
        const val = c0m + (c1m - c0m) * ts;

        const dc00 = v100 - v000;
        const dc10 = v110 - v010;
        const dc01 = v101 - v001;
        const dc11 = v111 - v011;
        const dc = (dc00 + (dc10 - dc00) * tr) * (1.0 - ts) + (dc01 + (dc11 - dc01) * tr) * ts;
        const dr = (c10 - c00) * (1.0 - ts) + (c11 - c01) * ts;
        const ds = c1m - c0m;

        var dg_xyz: [3]f64 = undefined;
        dg_xyz[self.crs_to_xyz[0]] = dc;
        dg_xyz[self.crs_to_xyz[1]] = dr;
        dg_xyz[self.crs_to_xyz[2]] = ds;

        const grad: [3]f64 = if (self.is_orthogonal)
            .{
                dg_xyz[0] / self.voxel_size[0],
                dg_xyz[1] / self.voxel_size[1],
                dg_xyz[2] / self.voxel_size[2],
            }
        else
            matTransposeVec(self.cart_to_grid, dg_xyz);

        return .{ .val = val, .grad = grad };
    }

    /// Precompute exact cubic B-spline coefficients using Unser, Aldroubi, Eden (1993)
    /// causal/anticausal recursive filtering with mirror boundary conditions.
    pub fn ensureCubicBSpline(self: *DensityMap) Allocator.Error!void {
        if (self.bspline_coeffs != null) return;
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];
        const n = nx * ny * nz;
        const coeffs = try self.allocator.alloc(f32, n);
        @memcpy(coeffs, self.voxels);

        const pole: f64 = @sqrt(3.0) - 2.0; // -0.2679491924311227
        const max_len = @max(nx, @max(ny, nz));
        const line = try self.allocator.alloc(f64, max_len);
        defer self.allocator.free(line);

        // Filter along c (columns)
        if (nx > 1) {
            for (0..nz) |s| {
                for (0..ny) |r| {
                    const base = (s * ny + r) * nx;
                    for (0..nx) |c| line[c] = coeffs[base + c];
                    bsplinePrefilter1D(line[0..nx], pole);
                    for (0..nx) |c| coeffs[base + c] = @floatCast(line[c]);
                }
            }
        }
        // Filter along r (rows)
        if (ny > 1) {
            for (0..nz) |s| {
                for (0..nx) |c| {
                    const s_off = s * ny;
                    for (0..ny) |r| line[r] = coeffs[(s_off + r) * nx + c];
                    bsplinePrefilter1D(line[0..ny], pole);
                    for (0..ny) |r| coeffs[(s_off + r) * nx + c] = @floatCast(line[r]);
                }
            }
        }
        // Filter along s (sections)
        if (nz > 1) {
            for (0..ny) |r| {
                for (0..nx) |c| {
                    for (0..nz) |s| line[s] = coeffs[(s * ny + r) * nx + c];
                    bsplinePrefilter1D(line[0..nz], pole);
                    for (0..nz) |s| coeffs[(s * ny + r) * nx + c] = @floatCast(line[s]);
                }
            }
        }

        self.bspline_coeffs = coeffs;
    }

    /// Evaluate prefiltered cubic B-spline at continuous file indices `(fc, fr, fs)`.
    /// Caller must call `ensureCubicBSpline()` first (falls back to trilinear if not prepared).
    pub fn sampleCubicCrs(self: *const DensityMap, fc: f64, fr: f64, fs: f64) ?f64 {
        const coeffs = self.bspline_coeffs orelse return self.sampleTrilinearCrs(fc, fr, fs);
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];
        const max_c: f64 = @floatFromInt(nx - 1);
        const max_r: f64 = @floatFromInt(ny - 1);
        const max_s: f64 = @floatFromInt(nz - 1);
        if (!(fc >= 0.0 and fc <= max_c and fr >= 0.0 and fr <= max_r and fs >= 0.0 and fs <= max_s)) {
            return null;
        }

        const ic: isize = @intFromFloat(@floor(fc));
        const ir: isize = @intFromFloat(@floor(fr));
        const is: isize = @intFromFloat(@floor(fs));
        const tc = fc - @as(f64, @floatFromInt(ic));
        const tr = fr - @as(f64, @floatFromInt(ir));
        const ts = fs - @as(f64, @floatFromInt(is));

        const wc = bsplineWeights(tc);
        const wr = bsplineWeights(tr);
        const ws = bsplineWeights(ts);

        var idx_c: [4]usize = undefined;
        var idx_r: [4]usize = undefined;
        var idx_s: [4]usize = undefined;
        inline for (0..4) |k| {
            const off: isize = @as(isize, @intCast(k)) - 1;
            idx_c[k] = mirrorIndex(ic + off, nx);
            idx_r[k] = mirrorIndex(ir + off, ny);
            idx_s[k] = mirrorIndex(is + off, nz);
        }

        var sum: f64 = 0.0;
        for (0..4) |ks| {
            const s_off = idx_s[ks] * ny;
            var sum_r: f64 = 0.0;
            for (0..4) |kr| {
                const row_off = (s_off + idx_r[kr]) * nx;
                var sum_c: f64 = 0.0;
                inline for (0..4) |kc| {
                    sum_c += wc[kc] * @as(f64, coeffs[row_off + idx_c[kc]]);
                }
                sum_r += wr[kr] * sum_c;
            }
            sum += ws[ks] * sum_r;
        }
        return sum;
    }

    pub fn sampleCubic(self: *const DensityMap, pos: [3]f64) ?f64 {
        const crs = self.cartToCrs(pos);
        return self.sampleCubicCrs(crs[0], crs[1], crs[2]);
    }

    pub fn sample(self: *const DensityMap, pos: [3]f64, mode: InterpMode) ?f64 {
        return switch (mode) {
            .trilinear => self.sampleTrilinear(pos),
            .cubic => self.sampleCubic(pos),
        };
    }

    /// Compute exact map statistics (mean, population std, min, max, exact percentiles via quickselect).
    pub fn computeStats(self: *const DensityMap, allocator: Allocator) Allocator.Error!Stats {
        const n = self.voxels.len;
        if (n == 0) {
            return .{
                .count = 0,
                .min = 0,
                .max = 0,
                .mean = 0,
                .std_dev = 0,
                .p01 = 0,
                .p05 = 0,
                .p25 = 0,
                .p50 = 0,
                .p75 = 0,
                .p95 = 0,
                .p99 = 0,
                .p999 = 0,
            };
        }

        var dmin: f64 = self.voxels[0];
        var dmax: f64 = dmin;
        var sum: f64 = 0.0;
        for (self.voxels) |v| {
            const vf: f64 = v;
            if (vf < dmin) dmin = vf;
            if (vf > dmax) dmax = vf;
            sum += vf;
        }
        const mean = sum / @as(f64, @floatFromInt(n));
        var var_sum: f64 = 0.0;
        for (self.voxels) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const std_dev = @sqrt(var_sum / @as(f64, @floatFromInt(n)));

        const buf = try allocator.dupe(f32, self.voxels);
        defer allocator.free(buf);

        const q = struct {
            fn pct(data: []f32, p: f64) f64 {
                const nf: f64 = @floatFromInt(data.len - 1);
                const k: usize = @intFromFloat(@round(p * nf));
                return quickSelect(data, @min(k, data.len - 1));
            }
        }.pct;

        return .{
            .count = n,
            .min = dmin,
            .max = dmax,
            .mean = mean,
            .std_dev = std_dev,
            .p01 = q(buf, 0.01),
            .p05 = q(buf, 0.05),
            .p25 = q(buf, 0.25),
            .p50 = q(buf, 0.50),
            .p75 = q(buf, 0.75),
            .p95 = q(buf, 0.95),
            .p99 = q(buf, 0.99),
            .p999 = q(buf, 0.999),
        };
    }

    /// Crop a sub-volume `[c0..c0+nc, r0..r0+nr, s0..s0+ns]` while preserving exact world coordinates.
    pub fn crop(self: *const DensityMap, allocator: Allocator, c0: usize, r0: usize, s0: usize, nc: usize, nr: usize, ns: usize) Error!DensityMap {
        if (nc == 0 or nr == 0 or ns == 0) return error.EmptyCrop;
        if (c0 + nc > self.dims_crs[0] or r0 + nr > self.dims_crs[1] or s0 + ns > self.dims_crs[2]) {
            return error.EmptyCrop;
        }
        const out = try allocator.alloc(f32, nc * nr * ns);
        errdefer allocator.free(out);

        const src_nx = self.dims_crs[0];
        const src_ny = self.dims_crs[1];
        for (0..ns) |s| {
            for (0..nr) |r| {
                const src_off = ((s0 + s) * src_ny + (r0 + r)) * src_nx + c0;
                const dst_off = (s * nr + r) * nc;
                @memcpy(out[dst_off .. dst_off + nc], self.voxels[src_off .. src_off + nc]);
            }
        }

        const new_origin = self.crsToCart(.{ @floatFromInt(c0), @floatFromInt(r0), @floatFromInt(s0) });
        var hdr = self.header;
        hdr.nx = @intCast(nc);
        hdr.ny = @intCast(nr);
        hdr.nz = @intCast(ns);
        hdr.nxstart = self.header.nxstart + @as(i32, @intCast(c0));
        hdr.nystart = self.header.nystart + @as(i32, @intCast(r0));
        hdr.nzstart = self.header.nzstart + @as(i32, @intCast(s0));
        hdr.origin = .{ @floatCast(new_origin[0]), @floatCast(new_origin[1]), @floatCast(new_origin[2]) };

        return .{
            .allocator = allocator,
            .header = hdr,
            .voxels = out,
            .dims_crs = .{ nc, nr, ns },
            .crs_to_xyz = self.crs_to_xyz,
            .xyz_to_crs = self.xyz_to_crs,
            .voxel_size = self.voxel_size,
            .origin_xyz = new_origin,
            .is_orthogonal = self.is_orthogonal,
            .grid_to_cart = self.grid_to_cart,
            .cart_to_grid = self.cart_to_grid,
        };
    }

    /// Crop a bounding box around `positions` with `padding` Å margin, clamped to grid bounds.
    pub fn cropAroundPoints(self: *const DensityMap, allocator: Allocator, positions: []const [3]f64, padding: f64) Error!DensityMap {
        if (positions.len == 0) return error.EmptyCrop;
        var min_crs = self.cartToCrs(positions[0]);
        var max_crs = min_crs;
        for (positions[1..]) |p| {
            const c = self.cartToCrs(p);
            for (0..3) |a| {
                min_crs[a] = @min(min_crs[a], c[a]);
                max_crs[a] = @max(max_crs[a], c[a]);
            }
        }
        var lo: [3]usize = undefined;
        var hi: [3]usize = undefined;
        for (0..3) |a| {
            const pad_vox = padding / self.voxel_size[self.crs_to_xyz[a]];
            const lo_f = @floor(min_crs[a] - pad_vox);
            const hi_f = @ceil(max_crs[a] + pad_vox);
            const max_idx: f64 = @floatFromInt(self.dims_crs[a] - 1);
            if (hi_f < 0.0 or lo_f > max_idx) return error.EmptyCrop;
            lo[a] = @intFromFloat(@max(0.0, lo_f));
            hi[a] = @intFromFloat(@min(max_idx, hi_f));
        }
        return self.crop(allocator, lo[0], lo[1], lo[2], hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1);
    }

    /// Separable 3D Gaussian blur with standard deviation `sigma_angstrom` in Å.
    pub fn gaussianBlur(self: *const DensityMap, allocator: Allocator, sigma_angstrom: f64) Error!DensityMap {
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];
        const n = nx * ny * nz;

        var buf_a = try allocator.dupe(f32, self.voxels);
        errdefer allocator.free(buf_a);
        const buf_b = try allocator.alloc(f32, n);
        defer allocator.free(buf_b);

        if (sigma_angstrom > 0.0) {
            const sig_crs = [3]f64{
                sigma_angstrom / self.voxel_size[self.crs_to_xyz[0]],
                sigma_angstrom / self.voxel_size[self.crs_to_xyz[1]],
                sigma_angstrom / self.voxel_size[self.crs_to_xyz[2]],
            };
            const k0 = try buildGaussianKernel(allocator, sig_crs[0]);
            defer allocator.free(k0);
            const k1 = try buildGaussianKernel(allocator, sig_crs[1]);
            defer allocator.free(k1);
            const k2 = try buildGaussianKernel(allocator, sig_crs[2]);
            defer allocator.free(k2);

            const r0: isize = @intCast(k0.len / 2);
            const r1: isize = @intCast(k1.len / 2);
            const r2: isize = @intCast(k2.len / 2);

            // Pass 1: along c
            for (0..nz) |s| {
                for (0..ny) |r| {
                    const base = (s * ny + r) * nx;
                    for (0..nx) |c| {
                        var sum: f64 = 0;
                        const ci: isize = @intCast(c);
                        for (k0, 0..) |w, ki| {
                            const cc = clampIndex(ci + @as(isize, @intCast(ki)) - r0, nx);
                            sum += w * @as(f64, buf_a[base + cc]);
                        }
                        buf_b[base + c] = @floatCast(sum);
                    }
                }
            }
            // Pass 2: along r
            for (0..nz) |s| {
                const s_off = s * ny;
                for (0..ny) |r| {
                    const ri: isize = @intCast(r);
                    for (0..nx) |c| {
                        var sum: f64 = 0;
                        for (k1, 0..) |w, ki| {
                            const rr = clampIndex(ri + @as(isize, @intCast(ki)) - r1, ny);
                            sum += w * @as(f64, buf_b[(s_off + rr) * nx + c]);
                        }
                        buf_a[(s_off + r) * nx + c] = @floatCast(sum);
                    }
                }
            }
            // Pass 3: along s
            for (0..nz) |s| {
                const si: isize = @intCast(s);
                for (0..ny) |r| {
                    for (0..nx) |c| {
                        var sum: f64 = 0;
                        for (k2, 0..) |w, ki| {
                            const ss = clampIndex(si + @as(isize, @intCast(ki)) - r2, nz);
                            sum += w * @as(f64, buf_a[(ss * ny + r) * nx + c]);
                        }
                        buf_b[(s * ny + r) * nx + c] = @floatCast(sum);
                    }
                }
            }
            @memcpy(buf_a, buf_b);
        }

        return .{
            .allocator = allocator,
            .header = self.header,
            .voxels = buf_a,
            .dims_crs = self.dims_crs,
            .crs_to_xyz = self.crs_to_xyz,
            .xyz_to_crs = self.xyz_to_crs,
            .voxel_size = self.voxel_size,
            .origin_xyz = self.origin_xyz,
            .is_orthogonal = self.is_orthogonal,
            .grid_to_cart = self.grid_to_cart,
            .cart_to_grid = self.cart_to_grid,
        };
    }

    /// Return a new map with voxels outside `radius` Å of any point in `positions` set to zero.
    pub fn maskAroundPoints(self: *const DensityMap, allocator: Allocator, positions: []const [3]f64, radius: f64) Error!DensityMap {
        const out = try allocator.alloc(f32, self.voxels.len);
        @memset(out, 0.0);
        const r2 = radius * radius;
        const nx = self.dims_crs[0];
        const ny = self.dims_crs[1];
        const nz = self.dims_crs[2];

        for (positions) |p| {
            const c = self.cartToCrs(p);
            const rc = radius / self.voxel_size[self.crs_to_xyz[0]];
            const rr = radius / self.voxel_size[self.crs_to_xyz[1]];
            const rs = radius / self.voxel_size[self.crs_to_xyz[2]];
            const c0: usize = @intFromFloat(@max(0.0, @floor(c[0] - rc)));
            const c1: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nx - 1)), @ceil(c[0] + rc)));
            const r0: usize = @intFromFloat(@max(0.0, @floor(c[1] - rr)));
            const r1: usize = @intFromFloat(@min(@as(f64, @floatFromInt(ny - 1)), @ceil(c[1] + rr)));
            const s0: usize = @intFromFloat(@max(0.0, @floor(c[2] - rs)));
            const s1: usize = @intFromFloat(@min(@as(f64, @floatFromInt(nz - 1)), @ceil(c[2] + rs)));
            for (s0..s1 + 1) |s| {
                for (r0..r1 + 1) |r| {
                    for (c0..c1 + 1) |col| {
                        const wp = self.crsToCart(.{ @floatFromInt(col), @floatFromInt(r), @floatFromInt(s) });
                        const dx = wp[0] - p[0];
                        const dy = wp[1] - p[1];
                        const dz = wp[2] - p[2];
                        if (dx * dx + dy * dy + dz * dz <= r2) {
                            const idx = (s * ny + r) * nx + col;
                            out[idx] = self.voxels[idx];
                        }
                    }
                }
            }
        }

        return .{
            .allocator = allocator,
            .header = self.header,
            .voxels = out,
            .dims_crs = self.dims_crs,
            .crs_to_xyz = self.crs_to_xyz,
            .xyz_to_crs = self.xyz_to_crs,
            .voxel_size = self.voxel_size,
            .origin_xyz = self.origin_xyz,
            .is_orthogonal = self.is_orthogonal,
            .grid_to_cart = self.grid_to_cart,
            .cart_to_grid = self.cart_to_grid,
        };
    }

    /// Write map in MRC2014 little-endian float32 format via `zbiokit_commons.io.grid.mrc.writeF32`.
    pub fn writeMrc(self: *const DensityMap, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const vs_crs: [3]f32 = .{
            @floatCast(self.voxel_size[self.crs_to_xyz[0]]),
            @floatCast(self.voxel_size[self.crs_to_xyz[1]]),
            @floatCast(self.voxel_size[self.crs_to_xyz[2]]),
        };
        const orig: [3]f32 = .{
            @floatCast(self.origin_xyz[0]),
            @floatCast(self.origin_xyz[1]),
            @floatCast(self.origin_xyz[2]),
        };
        try mrc.writeF32(
            w,
            @intCast(self.dims_crs[0]),
            @intCast(self.dims_crs[1]),
            @intCast(self.dims_crs[2]),
            vs_crs,
            orig,
            self.voxels,
        );
    }

    pub fn writeMrcFile(self: *const DensityMap, io: std.Io, path: []const u8) !void {
        const f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try self.writeMrc(&fw.interface);
        try fw.interface.flush();
    }
};

fn parseAxisOrder(mapc: i32, mapr: i32, maps: i32) Error![3]u2 {
    if (mapc == 0 and mapr == 0 and maps == 0) return .{ 0, 1, 2 };
    if (mapc < 1 or mapc > 3 or mapr < 1 or mapr > 3 or maps < 1 or maps > 3) {
        return error.InvalidAxisOrder;
    }
    var seen: [3]bool = .{ false, false, false };
    const out: [3]u2 = .{ @intCast(mapc - 1), @intCast(mapr - 1), @intCast(maps - 1) };
    for (out) |a| {
        if (seen[a]) return error.InvalidAxisOrder;
        seen[a] = true;
    }
    return out;
}

fn buildGridToCartMatrix(vs: [3]f64, alpha_deg: f64, beta_deg: f64, gamma_deg: f64, is_ortho: bool) [3][3]f64 {
    if (is_ortho) {
        return .{
            .{ vs[0], 0, 0 },
            .{ 0, vs[1], 0 },
            .{ 0, 0, vs[2] },
        };
    }
    const deg2rad = std.math.pi / 180.0;
    const ca = @cos(alpha_deg * deg2rad);
    const cb = @cos(beta_deg * deg2rad);
    const cg = @cos(gamma_deg * deg2rad);
    const sg = @sin(gamma_deg * deg2rad);
    const vol_term = @sqrt(@max(0.0, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg));
    return .{
        .{ vs[0], vs[1] * cg, vs[2] * cb },
        .{ 0.0, vs[1] * sg, vs[2] * (ca - cb * cg) / sg },
        .{ 0.0, 0.0, vs[2] * vol_term / sg },
    };
}

fn invert3x3(m: [3][3]f64) ?[3][3]f64 {
    const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (@abs(det) < 1e-18) return null;
    const inv = 1.0 / det;
    return .{
        .{
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        },
        .{
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        },
        .{
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        },
    };
}

fn matVec(m: [3][3]f64, v: [3]f64) [3]f64 {
    return .{
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    };
}

fn matTransposeVec(m: [3][3]f64, v: [3]f64) [3]f64 {
    return .{
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    };
}

fn bsplineWeights(t: f64) [4]f64 {
    const t2 = t * t;
    const t3 = t2 * t;
    const omt = 1.0 - t;
    return .{
        (omt * omt * omt) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    };
}

fn mirrorIndex(i: isize, n: usize) usize {
    if (n <= 1) return 0;
    const period: isize = @intCast(2 * n - 2);
    var m = @mod(i, period);
    if (m >= @as(isize, @intCast(n))) m = period - m;
    return @intCast(m);
}

fn bsplinePrefilter1D(c: []f64, z1: f64) void {
    const n = c.len;
    if (n <= 1) return;
    const gain = (1.0 - z1) * (1.0 - 1.0 / z1);
    for (c) |*v| v.* *= gain;

    // Initial causal coefficient (mirror boundary conditions).
    var sum: f64 = c[0];
    var zn: f64 = z1;
    const horizon = @min(n, 32);
    for (1..horizon) |k| {
        sum += zn * c[k];
        zn *= z1;
    }
    if (n <= 32) {
        var k: usize = n - 2;
        var p = std.math.pow(f64, z1, @floatFromInt(n));
        while (k > 0) : (k -= 1) {
            sum += p * c[k];
            p *= z1;
        }
        const denom = 1.0 - std.math.pow(f64, z1, @floatFromInt(2 * n - 2));
        if (@abs(denom) > 1e-12) sum /= denom;
    }
    c[0] = sum;
    for (1..n) |k| {
        c[k] += z1 * c[k - 1];
    }

    // Initial anticausal coefficient (mirror boundary conditions).
    c[n - 1] = (z1 / (z1 * z1 - 1.0)) * (c[n - 1] + z1 * c[n - 2]);
    var k: usize = n - 1;
    while (k > 0) {
        k -= 1;
        c[k] = z1 * (c[k + 1] - c[k]);
    }
}

fn buildGaussianKernel(allocator: Allocator, sigma_vox: f64) Allocator.Error![]f64 {
    if (sigma_vox <= 1e-6) {
        const k = try allocator.alloc(f64, 1);
        k[0] = 1.0;
        return k;
    }
    const radius: usize = @max(1, @as(usize, @intFromFloat(@ceil(3.0 * sigma_vox))));
    const len = 2 * radius + 1;
    const k = try allocator.alloc(f64, len);
    const inv_2s2 = 1.0 / (2.0 * sigma_vox * sigma_vox);
    var sum: f64 = 0.0;
    for (0..len) |i| {
        const d: f64 = @as(f64, @floatFromInt(i)) - @as(f64, @floatFromInt(radius));
        const w = @exp(-d * d * inv_2s2);
        k[i] = w;
        sum += w;
    }
    for (k) |*w| w.* /= sum;
    return k;
}

fn clampIndex(i: isize, n: usize) usize {
    if (i <= 0) return 0;
    const last: isize = @intCast(n - 1);
    if (i >= last) return n - 1;
    return @intCast(i);
}

fn quickSelect(arr: []f32, k: usize) f64 {
    var lo: usize = 0;
    var hi: usize = arr.len - 1;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (arr[mid] < arr[lo]) std.mem.swap(f32, &arr[lo], &arr[mid]);
        if (arr[hi] < arr[lo]) std.mem.swap(f32, &arr[lo], &arr[hi]);
        if (arr[mid] < arr[hi]) std.mem.swap(f32, &arr[mid], &arr[hi]);
        const pivot = arr[hi];

        // 3-way partition (Dutch National Flag): avoids O(N^2) on duplicate-heavy masked maps.
        var lt: usize = lo;
        var i: usize = lo;
        var gt: usize = hi;
        while (i <= gt) {
            if (arr[i] < pivot) {
                std.mem.swap(f32, &arr[lt], &arr[i]);
                lt += 1;
                i += 1;
            } else if (arr[i] > pivot) {
                std.mem.swap(f32, &arr[i], &arr[gt]);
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
    return arr[lo];
}

test "MRC2014 permuted MAPC/MAPR/MAPS and NSTART vs ORIGIN transforms" {
    const alloc = std.testing.allocator;
    // Build a 4x5x6 map with mapc=2 (Y), mapr=3 (Z), maps=1 (X).
    var buf: [1024 + 4 * 5 * 6 * 4]u8 = @splat(0);
    const putI32 = struct {
        fn f(b: []u8, off: usize, v: i32) void {
            std.mem.writeInt(i32, b[off..][0..4], v, .little);
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, off: usize, v: f32) void {
            std.mem.writeInt(u32, b[off..][0..4], @bitCast(v), .little);
        }
    }.f;
    putI32(&buf, 0, 4); // nx (along Y)
    putI32(&buf, 4, 5); // ny (along Z)
    putI32(&buf, 8, 6); // nz (along X)
    putI32(&buf, 12, 2); // float32
    putI32(&buf, 16, 10); // nxstart (along Y)
    putI32(&buf, 20, 20); // nystart (along Z)
    putI32(&buf, 24, 30); // nzstart (along X)
    putI32(&buf, 28, 6); // mx (X)
    putI32(&buf, 32, 4); // my (Y)
    putI32(&buf, 36, 5); // mz (Z)
    putF32(&buf, 40, 12.0); // cella X -> vs_x = 2.0
    putF32(&buf, 44, 4.0); // cella Y -> vs_y = 1.0
    putF32(&buf, 48, 15.0); // cella Z -> vs_z = 3.0
    putF32(&buf, 52, 90.0);
    putF32(&buf, 56, 90.0);
    putF32(&buf, 60, 90.0);
    putI32(&buf, 64, 2); // mapc = Y
    putI32(&buf, 68, 3); // mapr = Z
    putI32(&buf, 72, 1); // maps = X
    buf[212] = 0x44;
    buf[213] = 0x41;

    // Set voxel (c=2, r=3, s=4) = 42.0
    const idx = (4 * 5 + 3) * 4 + 2;
    putF32(&buf, 1024 + idx * 4, 42.0);

    var raw = try mrc.parseAsF32(alloc, &buf);
    defer raw.deinit();
    var dm = try DensityMap.fromMrc(alloc, &raw, .auto);
    defer dm.deinit();

    // origin_xyz = (nzstart*vs_x, nxstart*vs_y, nystart*vs_z) = (60, 10, 60)
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), dm.origin_xyz[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), dm.origin_xyz[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), dm.origin_xyz[2], 1e-6);

    const p = dm.crsToCart(.{ 2.0, 3.0, 4.0 });
    try std.testing.expectApproxEqAbs(@as(f64, 68.0), p[0], 1e-6); // 60 + 4*2
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), p[1], 1e-6); // 10 + 2*1
    try std.testing.expectApproxEqAbs(@as(f64, 69.0), p[2], 1e-6); // 60 + 3*3
    try std.testing.expectApproxEqAbs(@as(f64, 42.0), dm.sampleTrilinear(p).?, 1e-5);
}

test "cubic B-spline interpolates grid knots exactly and matches analytical gradient" {
    const alloc = std.testing.allocator;
    var dm = try DensityMap.initEmpty(alloc, 10, 10, 10, .{ 1.0, 1.0, 1.0 }, .{ -2.0, -3.0, -4.0 });
    defer dm.deinit();

    for (0..10) |s| {
        for (0..10) |r| {
            for (0..10) |c| {
                const x: f64 = @floatFromInt(c);
                const y: f64 = @floatFromInt(r);
                const z: f64 = @floatFromInt(s);
                dm.setCrs(c, r, s, @floatCast(@exp(-0.1 * ((x - 4.5) * (x - 4.5) + (y - 4.5) * (y - 4.5) + (z - 4.5) * (z - 4.5)))));
            }
        }
    }
    try dm.ensureCubicBSpline();

    // Exact reproduction at knots.
    for (0..10) |s| {
        for (0..10) |r| {
            for (0..10) |c| {
                const got = dm.sampleCubicCrs(@floatFromInt(c), @floatFromInt(r), @floatFromInt(s)).?;
                try std.testing.expectApproxEqAbs(@as(f64, dm.atCrs(c, r, s)), got, 1e-4);
            }
        }
    }

    // Check trilinear gradient vs central finite difference.
    const p = [3]f64{ 2.3, 1.6, 0.7 };
    const tg = dm.sampleTrilinearGrad(p).?;
    const eps = 1e-4;
    for (0..3) |a| {
        var pp = p;
        var pm = p;
        pp[a] += eps;
        pm[a] -= eps;
        const fd = (dm.sampleTrilinear(pp).? - dm.sampleTrilinear(pm).?) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, tg.grad[a], 1e-4);
    }
}
