//! Self-contained NVIDIA CUDA Driver + NVRTC compute layer loaded via `dlopen`
//! at runtime. Requires no CUDA SDK or `nvcc` at build time and links only libc
//! on GNU Linux. CUDA C++ kernels are compiled to PTX at runtime via NVRTC and
//! cached on disk under `$XDG_CACHE_HOME/zmap` (or `~/.cache/zmap`).

const std = @import("std");
const builtin = @import("builtin");
const map_mod = @import("map.zig");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    BufferAllocFailed,
    PipelineFailed,
    CommandFailed,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
pub const CUfunction = *anyopaque;
pub const CUstream = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoD: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0); // 0 = untried, 1 = failed, 2 = loaded

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    // Best-effort global preload of libnvrtc-builtins so NVRTC can resolve it even under non-FHS loaders (e.g. Nix glibc).
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoD = sym(@FieldType(Runtime, "cuMemcpyHtoD"), cu, "cuMemcpyHtoD_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const fit_shaders_source: [:0]const u8 = @embedFile("shaders/fit.cu");

/// ABI-matched metadata for `DensityMap` passed by value to CUDA kernels.
pub const MapMeta = extern struct {
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    c2crs: [9]f64,
    c2crs_T: [9]f64,
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32 = 0,

    pub fn fromDensityMap(dm: *const map_mod.DensityMap) MapMeta {
        // Combine `cart_to_grid` and `crs_to_xyz` axis permutation into a single 3x3 matrix `c2crs`.
        var c2crs: [9]f64 = undefined;
        for (0..3) |a| {
            const xyz_axis = dm.crs_to_xyz[a];
            if (dm.is_orthogonal) {
                c2crs[a * 3 + 0] = if (xyz_axis == 0) 1.0 / dm.voxel_size[0] else 0.0;
                c2crs[a * 3 + 1] = if (xyz_axis == 1) 1.0 / dm.voxel_size[1] else 0.0;
                c2crs[a * 3 + 2] = if (xyz_axis == 2) 1.0 / dm.voxel_size[2] else 0.0;
            } else {
                c2crs[a * 3 + 0] = dm.cart_to_grid[xyz_axis][0];
                c2crs[a * 3 + 1] = dm.cart_to_grid[xyz_axis][1];
                c2crs[a * 3 + 2] = dm.cart_to_grid[xyz_axis][2];
            }
        }
        var c2crs_T: [9]f64 = undefined;
        for (0..3) |r| {
            for (0..3) |c| {
                c2crs_T[r * 3 + c] = c2crs[c * 3 + r];
            }
        }
        return .{
            .origin_x = dm.origin_xyz[0],
            .origin_y = dm.origin_xyz[1],
            .origin_z = dm.origin_xyz[2],
            .c2crs = c2crs,
            .c2crs_T = c2crs_T,
            .nx = @intCast(dm.dims_crs[0]),
            .ny = @intCast(dm.dims_crs[1]),
            .nz = @intCast(dm.dims_crs[2]),
            ._pad = 0,
        };
    }
};

const DensityParams = extern struct {
    meta: MapMeta,
    pivot_x: f64,
    pivot_y: f64,
    pivot_z: f64,
    inv_w_sum: f64,
    n_atoms: u32,
    n_poses: u32,
};

const CorrParams = extern struct {
    meta: MapMeta,
    pivot_x: f64,
    pivot_y: f64,
    pivot_z: f64,
    n_pts: u32,
    n_poses: u32,
};

/// Pure `cuMemAlloc` VRAM buffer.
pub const Buffer = struct {
    ptr: CUdeviceptr,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (comptime enabled) {
            if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
        }
    }

    pub fn writeSlice(self: Buffer, comptime T: type, data: []const T) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const bytes = data.len * @sizeOf(T);
        std.debug.assert(bytes <= self.len);
        if (bytes == 0) return;
        const res = rt().cuMemcpyHtoD(self.ptr, @ptrCast(data.ptr), bytes);
        if (res != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn readSlice(self: Buffer, comptime T: type, dst: []T) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const bytes = dst.len * @sizeOf(T);
        std.debug.assert(bytes <= self.len);
        if (bytes == 0) return;
        const res = rt().cuMemcpyDtoH(@ptrCast(dst.ptr), self.ptr, bytes);
        if (res != CU_SUCCESS) return error.CommandFailed;
    }
};

/// Uploaded 3D density map residing in GPU VRAM.
pub const GpuMap = struct {
    voxels: Buffer,
    meta: MapMeta,

    pub fn deinit(self: GpuMap) void {
        self.voxels.deinit();
    }
};

pub const Device = struct {
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    fn_mean_density_batch: CUfunction,
    fn_val_and_grad_batch: CUfunction,
    fn_corr_batch: CUfunction,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn isAvailable() bool {
        if (comptime !enabled) return false;
        const r = load() orelse return false;
        if (r.cuInit(0) != CU_SUCCESS) return false;
        var count: c_int = 0;
        return r.cuDeviceGetCount(&count) == CU_SUCCESS and count > 0;
    }

    pub fn open() Error!Device {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = load() orelse return error.CudaUnavailable;
        if (r.cuInit(0) != CU_SUCCESS) return error.CudaUnavailable;
        var count: c_int = 0;
        if (r.cuDeviceGetCount(&count) != CU_SUCCESS or count <= 0) return error.CudaUnavailable;

        var dev: CUdevice = 0;
        if (r.cuDeviceGet(&dev, 0) != CU_SUCCESS) return error.CudaUnavailable;
        var cu_ctx: ?CUcontext = null;
        if (r.cuDevicePrimaryCtxRetain(&cu_ctx, dev) != CU_SUCCESS or cu_ctx == null) return error.CudaUnavailable;
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        if (r.cuCtxSetCurrent(cu_ctx) != CU_SUCCESS) return error.CudaUnavailable;

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const ptx = try compilePtx(r, fit_shaders_source, cc_major, cc_minor);
        defer std.heap.page_allocator.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        const lres = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (lres != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            const msg = std.mem.sliceTo(err_log[0..log_len], 0);
            std.debug.print("CUDA PTX load failed ({s}): {s}\n", .{ cuErrText(lres), msg });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        if (r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CU_SUCCESS or stream == null) return error.CudaUnavailable;
        errdefer _ = r.cuStreamDestroy(stream.?);

        var self: Device = .{
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = module.?,
            .stream = stream.?,
            .fn_mean_density_batch = try getKernel(r, module.?, "eval_mean_density_batch"),
            .fn_val_and_grad_batch = try getKernel(r, module.?, "eval_val_and_grad_batch"),
            .fn_corr_batch = try getKernel(r, module.?, "eval_corr_batch"),
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    fn getKernel(r: *const Runtime, module: CUmodule, fn_name: [:0]const u8) Error!CUfunction {
        var func: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&func, module, fn_name.ptr);
        if (res != CU_SUCCESS or func == null) {
            std.debug.print("CUDA kernel '{s}' not found: {s}\n", .{ fn_name, cuErrText(res) });
            return error.PipelineFailed;
        }
        return func.?;
    }

    pub fn allocBuffer(self: *const Device, byte_len: usize) Error!Buffer {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        const aligned = @max(@as(usize, 16), byte_len);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, aligned);
        if (res != CU_SUCCESS) return error.BufferAllocFailed;
        return .{ .ptr = ptr, .len = aligned };
    }

    pub fn uploadSlice(self: *const Device, comptime T: type, data: []const T) Error!Buffer {
        const buf = try self.allocBuffer(data.len * @sizeOf(T));
        errdefer buf.deinit();
        try buf.writeSlice(T, data);
        return buf;
    }

    pub fn uploadMap(self: *const Device, dm: *const map_mod.DensityMap) Error!GpuMap {
        const voxels = try self.uploadSlice(f32, dm.voxels);
        return .{
            .voxels = voxels,
            .meta = MapMeta.fromDensityMap(dm),
        };
    }

    /// Batch-evaluate weighted mean trilinear map density for `poses.len` 6-DOF poses.
    pub fn evalMeanDensityBatch(
        self: *const Device,
        gpu_map: *const GpuMap,
        rel_buf: Buffer,
        weights_buf: Buffer,
        n_atoms: usize,
        pivot: [3]f64,
        w_sum: f64,
        poses: []const [6]f64,
        out_scores: []f64,
    ) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        std.debug.assert(poses.len == out_scores.len);
        if (poses.len == 0) return;

        const poses_flat: []const f64 = @as([*]const f64, @ptrCast(poses.ptr))[0 .. poses.len * 6];
        const d_poses = try self.uploadSlice(f64, poses_flat);
        defer d_poses.deinit();
        const d_out = try self.allocBuffer(poses.len * @sizeOf(f64));
        defer d_out.deinit();

        var params: DensityParams = .{
            .meta = gpu_map.meta,
            .pivot_x = pivot[0],
            .pivot_y = pivot[1],
            .pivot_z = pivot[2],
            .inv_w_sum = 1.0 / w_sum,
            .n_atoms = @intCast(n_atoms),
            .n_poses = @intCast(poses.len),
        };

        var p_vox = gpu_map.voxels.ptr;
        var p_rel = rel_buf.ptr;
        var p_w = weights_buf.ptr;
        var p_poses = d_poses.ptr;
        var p_out = d_out.ptr;
        var kernel_args = [_]?*anyopaque{ &p_vox, &p_rel, &p_w, &p_poses, &p_out, &params };

        const r = rt();
        const lres = r.cuLaunchKernel(
            self.fn_mean_density_batch,
            @intCast(poses.len),
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            &kernel_args,
            null,
        );
        if (lres != CU_SUCCESS) return error.CommandFailed;
        if (r.cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CommandFailed;
        try d_out.readSlice(f64, out_scores);
    }

    /// Batch-evaluate weighted mean trilinear map density AND exact 6-DOF analytical gradient.
    /// `out_vg` receives `[val, g0, g1, g2, g3, g4, g5]` per pose.
    pub fn evalValAndGradBatch(
        self: *const Device,
        gpu_map: *const GpuMap,
        rel_buf: Buffer,
        weights_buf: Buffer,
        n_atoms: usize,
        pivot: [3]f64,
        w_sum: f64,
        poses: []const [6]f64,
        out_vg: [][7]f64,
    ) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        std.debug.assert(poses.len == out_vg.len);
        if (poses.len == 0) return;

        const poses_flat: []const f64 = @as([*]const f64, @ptrCast(poses.ptr))[0 .. poses.len * 6];
        const d_poses = try self.uploadSlice(f64, poses_flat);
        defer d_poses.deinit();
        const d_out = try self.allocBuffer(poses.len * 7 * @sizeOf(f64));
        defer d_out.deinit();

        var params: DensityParams = .{
            .meta = gpu_map.meta,
            .pivot_x = pivot[0],
            .pivot_y = pivot[1],
            .pivot_z = pivot[2],
            .inv_w_sum = 1.0 / w_sum,
            .n_atoms = @intCast(n_atoms),
            .n_poses = @intCast(poses.len),
        };

        var p_vox = gpu_map.voxels.ptr;
        var p_rel = rel_buf.ptr;
        var p_w = weights_buf.ptr;
        var p_poses = d_poses.ptr;
        var p_out = d_out.ptr;
        var kernel_args = [_]?*anyopaque{ &p_vox, &p_rel, &p_w, &p_poses, &p_out, &params };

        const r = rt();
        const lres = r.cuLaunchKernel(
            self.fn_val_and_grad_batch,
            @intCast(poses.len),
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            &kernel_args,
            null,
        );
        if (lres != CU_SUCCESS) return error.CommandFailed;
        if (r.cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CommandFailed;
        const out_flat: []f64 = @as([*]f64, @ptrCast(out_vg.ptr))[0 .. out_vg.len * 7];
        try d_out.readSlice(f64, out_flat);
    }

    /// Batch-evaluate exact trilinear Pearson cross-correlation `corr(rho_obs(pose), rho_calc)`
    /// for `poses.len` 6-DOF poses.
    pub fn evalCorrBatch(
        self: *const Device,
        gpu_map: *const GpuMap,
        rel_buf: Buffer,
        calc_buf: Buffer,
        n_pts: usize,
        pivot: [3]f64,
        poses: []const [6]f64,
        out_cc: []f64,
    ) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        std.debug.assert(poses.len == out_cc.len);
        if (poses.len == 0) return;

        const poses_flat: []const f64 = @as([*]const f64, @ptrCast(poses.ptr))[0 .. poses.len * 6];
        const d_poses = try self.uploadSlice(f64, poses_flat);
        defer d_poses.deinit();
        const d_out = try self.allocBuffer(poses.len * @sizeOf(f64));
        defer d_out.deinit();

        var params: CorrParams = .{
            .meta = gpu_map.meta,
            .pivot_x = pivot[0],
            .pivot_y = pivot[1],
            .pivot_z = pivot[2],
            .n_pts = @intCast(n_pts),
            .n_poses = @intCast(poses.len),
        };

        var p_vox = gpu_map.voxels.ptr;
        var p_rel = rel_buf.ptr;
        var p_calc = calc_buf.ptr;
        var p_poses = d_poses.ptr;
        var p_out = d_out.ptr;
        var kernel_args = [_]?*anyopaque{ &p_vox, &p_rel, &p_calc, &p_poses, &p_out, &params };

        const r = rt();
        const lres = r.cuLaunchKernel(
            self.fn_corr_batch,
            @intCast(poses.len),
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            &kernel_args,
            null,
        );
        if (lres != CU_SUCCESS) return error.CommandFailed;
        if (r.cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CommandFailed;
        try d_out.readSlice(f64, out_cc);
    }

    fn compilePtx(r: *const Runtime, source: [:0]const u8, cc_major: c_int, cc_minor: c_int) Error![:0]u8 {
        const gpa = std.heap.page_allocator;
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);
        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;
        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zmap\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zmap\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }

        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][1][*:0]const u8{
            .{arch_flag},
            .{"--gpu-architecture=compute_80"},
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            const cr = r.nvrtcCreateProgram(&prog, source.ptr, "zmap_fit.cu", 0, null, null);
            if (cr != NVRTC_SUCCESS or prog == null) return error.ShaderCompileFailed;
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{flags[0]};
            const comp = r.nvrtcCompileProgram(prog.?, 1, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION
                var log_sz: usize = 0;
                _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
                if (log_sz > 0) {
                    if (gpa.alloc(u8, log_sz)) |log_buf| {
                        defer gpa.free(log_buf);
                        _ = r.nvrtcGetProgramLog(prog.?, log_buf.ptr);
                        std.debug.print("CUDA NVRTC compile error:\n{s}\n", .{std.mem.sliceTo(log_buf, 0)});
                    } else |_| {}
                }
                return error.ShaderCompileFailed;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) return error.ShaderCompileFailed;
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.BufferAllocFailed;
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) return error.ShaderCompileFailed;
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        unreachable;
    }

    fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 64 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        const fd = S.open(tmp_z.ptr, 577, 0o644);
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }
};

test "CUDA stub returns CudaUnavailable on non-Linux" {
    if (comptime enabled) return error.SkipZigTest;
    try std.testing.expect(!Device.isAvailable());
    try std.testing.expectError(error.CudaUnavailable, Device.open());
}

test "CUDA kernels match CPU mean density, gradient, and Pearson correlation" {
    if (comptime !enabled) return error.SkipZigTest;
    var dev = Device.open() catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer dev.deinit();

    const alloc = std.testing.allocator;
    const fit_mod = @import("fit.zig");
    const rscc_mod = @import("rscc.zig");

    // Build a smooth synthetic 3D map with non-trivial origin & anisotropic voxels.
    const nx: usize = 24;
    const ny: usize = 26;
    const nz: usize = 22;
    var dm = try map_mod.DensityMap.initEmpty(alloc, nx, ny, nz, .{ 0.75, 0.85, 0.9 }, .{ -3.5, 1.25, -2.0 });
    defer dm.deinit();

    for (0..nz) |s| {
        for (0..ny) |r| {
            for (0..nx) |c| {
                const p = dm.crsToCart(.{ @floatFromInt(c), @floatFromInt(r), @floatFromInt(s) });
                const dx = p[0] - 5.0;
                const dy = p[1] - 11.0;
                const dz = p[2] - 7.0;
                const g1 = @exp(-(dx * dx + dy * dy + dz * dz) / 14.0);
                const g2 = 0.6 * @exp(-((dx - 3.2) * (dx - 3.2) + (dy + 2.5) * (dy + 2.5) + (dz - 1.7) * (dz - 1.7)) / 9.0);
                dm.setCrs(c, r, s, @floatCast(g1 + g2));
            }
        }
    }

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    const n_atoms: usize = 640;
    const rel = try alloc.alloc([3]f64, n_atoms);
    defer alloc.free(rel);
    const weights = try alloc.alloc(f64, n_atoms);
    defer alloc.free(weights);
    const calc_vals = try alloc.alloc(f64, n_atoms);
    defer alloc.free(calc_vals);
    var w_sum: f64 = 0.0;
    for (0..n_atoms) |i| {
        rel[i] = .{
            (rng.float(f64) * 2.0 - 1.0) * 5.0,
            (rng.float(f64) * 2.0 - 1.0) * 5.0,
            (rng.float(f64) * 2.0 - 1.0) * 5.0,
        };
        weights[i] = 1.0 + rng.float(f64) * 7.0;
        w_sum += weights[i];
        calc_vals[i] = rng.float(f64);
    }

    const pivot: [3]f64 = .{ 5.5, 11.2, 7.1 };
    const n_poses: usize = 64;
    const poses = try alloc.alloc([6]f64, n_poses);
    defer alloc.free(poses);
    for (0..n_poses) |i| {
        poses[i] = .{
            (rng.float(f64) * 2.0 - 1.0) * 3.0,
            (rng.float(f64) * 2.0 - 1.0) * 3.0,
            (rng.float(f64) * 2.0 - 1.0) * 3.0,
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
        };
    }

    var gpu_map = try dev.uploadMap(&dm);
    defer gpu_map.deinit();
    const rel_flat: []const f64 = @as([*]const f64, @ptrCast(rel.ptr))[0 .. n_atoms * 3];
    const d_rel = try dev.uploadSlice(f64, rel_flat);
    defer d_rel.deinit();
    const d_weights = try dev.uploadSlice(f64, weights);
    defer d_weights.deinit();
    const d_calc = try dev.uploadSlice(f64, calc_vals);
    defer d_calc.deinit();

    // 1. Mean density batch parity
    const gpu_scores = try alloc.alloc(f64, n_poses);
    defer alloc.free(gpu_scores);
    try dev.evalMeanDensityBatch(&gpu_map, d_rel, d_weights, n_atoms, pivot, w_sum, poses, gpu_scores);

    for (poses, gpu_scores) |pose, gs| {
        const rot = fit_mod.rodrigues(.{ pose[3], pose[4], pose[5] });
        const tx = pivot[0] + pose[0];
        const ty = pivot[1] + pose[1];
        const tz = pivot[2] + pose[2];
        var sum: f64 = 0.0;
        for (rel, weights) |v, w| {
            const pos = [3]f64{
                tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            };
            if (dm.sampleTrilinear(pos)) |val| sum += w * val;
        }
        const cpu_score = sum / w_sum;
        try std.testing.expectApproxEqAbs(cpu_score, gs, 1e-11);
    }

    // 2. Value + analytical gradient batch parity
    const gpu_vg = try alloc.alloc([7]f64, n_poses);
    defer alloc.free(gpu_vg);
    try dev.evalValAndGradBatch(&gpu_map, d_rel, d_weights, n_atoms, pivot, w_sum, poses, gpu_vg);

    for (poses, gpu_vg) |pose, gvg| {
        const rot = fit_mod.rodrigues(.{ pose[3], pose[4], pose[5] });
        const tx = pivot[0] + pose[0];
        const ty = pivot[1] + pose[1];
        const tz = pivot[2] + pose[2];
        var sum: f64 = 0.0;
        var g: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
        for (rel, weights) |v, w| {
            const rx = rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2];
            const ry = rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2];
            const rz = rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2];
            if (dm.sampleTrilinearGrad(.{ tx + rx, ty + ry, tz + rz })) |vg| {
                sum += w * vg.val;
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
        const inv = 1.0 / w_sum;
        try std.testing.expectApproxEqAbs(sum * inv, gvg[0], 1e-11);
        for (0..6) |d| {
            try std.testing.expectApproxEqAbs(g[d] * inv, gvg[d + 1], 1e-10);
        }
    }

    // 3. Pearson correlation batch parity
    const gpu_cc = try alloc.alloc(f64, n_poses);
    defer alloc.free(gpu_cc);
    try dev.evalCorrBatch(&gpu_map, d_rel, d_calc, n_atoms, pivot, poses, gpu_cc);

    for (poses, gpu_cc) |pose, gcc| {
        const rot = fit_mod.rodrigues(.{ pose[3], pose[4], pose[5] });
        const tx = pivot[0] + pose[0];
        const ty = pivot[1] + pose[1];
        const tz = pivot[2] + pose[2];
        var acc = rscc_mod.PearsonAccum{};
        for (rel, calc_vals) |v, cy| {
            const pos = [3]f64{
                tx + rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                ty + rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                tz + rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            };
            if (dm.sampleTrilinear(pos)) |ox| acc.add(ox, cy);
        }
        const r = acc.finish();
        const cpu_cc = if (std.math.isFinite(r)) r else -1.0;
        try std.testing.expectApproxEqAbs(cpu_cc, gcc, 1e-11);
    }
}
