const std = @import("std");
const build_options = @import("build_options");
const zmap = @import("zmap");

const max_map_bytes: usize = 2 * 1024 * 1024 * 1024; // 2 GiB

const usage_text =
    \\zmap {s} — cryo-EM / electron density map-to-model validation & rigid-body fitting
    \\
    \\USAGE:
    \\  zmap info <map.mrc[.gz]> [OPTIONS]
    \\  zmap rscc --map <map.mrc[.gz]> --model <struct.pdb|cif> [OPTIONS]
    \\  zmap qscore --map <map.mrc[.gz]> --model <struct.pdb|cif> [OPTIONS]
    \\  zmap fit --map <map.mrc[.gz]> --model <struct.pdb|cif> --out <fitted.cif|pdb> [OPTIONS]
    \\  zmap synth --map <template.mrc> --model <struct.pdb|cif> --out <sim.mrc> [OPTIONS]
    \\
    \\COMMON OPTIONS:
    \\      --origin-mode MODE    auto (default) | origin | nstart | both
    \\      --include-hetatm      Include HETATM records (default: true)
    \\      --no-hetatm           Exclude HETATM records
    \\      --include-h           Include hydrogen atoms (default: excluded)
    \\      --all-altlocs         Keep all alternate conformations (default: primary/A)
    \\      --threads N           Worker threads (default: 0 = auto)
    \\      --json                Emit machine-readable JSON output
    \\  -h, --help                Show help
    \\  -V, --version             Show version
    \\
    \\RSCC OPTIONS:
    \\      --res R               Map resolution in Angstrom (default: 3.0)
    \\      --mask-radius R       Atomic mask radius in Angstrom (default: 2.5)
    \\      --box-padding R       CC_box margin in Angstrom (default: 2.0)
    \\      --scattering MODE     single (default) | electron5 (Peng 1996 / ITC Vol C 4.3.2.2)
    \\      --use-b               Include model isotropic B-factors
    \\      --sigma S             Override resolution Gaussian sigma in Angstrom
    \\      --per-residue         Print per-residue RSCC table
    \\      --out-tsv PATH        Write per-residue RSCC table to TSV
    \\
    \\Q-SCORE OPTIONS:
    \\      --sigma S             Reference Gaussian sigma in Angstrom (default: 0.6)
    \\      --rad-step R          Radial shell step in Angstrom (default: 0.1)
    \\      --max-rad R           Maximum radial shell in Angstrom (default: 2.0)
    \\      --points N            Fibonacci sphere points per shell (default: 32)
    \\      --interp MODE         trilinear (default) | cubic
    \\      --per-residue         Print per-residue Q-score table
    \\      --per-atom            Print per-atom Q-score table
    \\      --out-tsv PATH        Write per-atom or per-residue Q-scores to TSV
    \\
    \\FIT OPTIONS:
    \\      --out PATH            Output fitted model (.cif or .pdb)
    \\      --res R               Resolution for before/after CC_mask report (default: 3.0)
    \\      --global              Enable global SO(3) + translation pre-search
    \\      --samples N           Global random pose samples (default: 512)
    \\      --top-k K             Top global candidates to locally refine (default: 4)
    \\      --trans-radius R      Global translation radius in Angstrom (default: 4.0)
    \\      --no-multiscale       Disable coarse-to-fine Gaussian pyramid
    \\      --interp MODE         trilinear (default) | cubic
    \\      --device MODE         Compute backend: auto (default) | cuda | cpu
    \\      --no-qscore           Skip before/after Q-score evaluation
    \\
;

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("Error: " ++ fmt ++ "\n", args);
    std.process.exit(2);
}

fn nextArg(args: []const []const u8, idx: *usize, flag: []const u8) []const u8 {
    idx.* += 1;
    if (idx.* >= args.len) fail("{s} requires a value", .{flag});
    return args[idx.*];
}

fn parseFloatArg(flag: []const u8, s: []const u8) f64 {
    return std.fmt.parseFloat(f64, s) catch fail("invalid float for {s}: {s}", .{ flag, s });
}

fn parseUsizeArg(flag: []const u8, s: []const u8) usize {
    return std.fmt.parseInt(usize, s, 10) catch fail("invalid integer for {s}: {s}", .{ flag, s });
}

fn parseOriginMode(s: []const u8) zmap.map.OriginMode {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "origin")) return .origin;
    if (std.ascii.eqlIgnoreCase(s, "nstart")) return .nstart;
    if (std.ascii.eqlIgnoreCase(s, "both")) return .both;
    fail("unknown --origin-mode: {s} (expected auto|origin|nstart|both)", .{s});
}

fn parseInterpMode(s: []const u8) zmap.map.InterpMode {
    if (std.ascii.eqlIgnoreCase(s, "trilinear") or std.ascii.eqlIgnoreCase(s, "linear")) return .trilinear;
    if (std.ascii.eqlIgnoreCase(s, "cubic") or std.ascii.eqlIgnoreCase(s, "bspline")) return .cubic;
    fail("unknown --interp: {s} (expected trilinear|cubic)", .{s});
}

fn parseScattering(s: []const u8) zmap.scattering.ScatteringModel {
    if (std.ascii.eqlIgnoreCase(s, "single") or std.ascii.eqlIgnoreCase(s, "gaussian")) return .single;
    if (std.ascii.eqlIgnoreCase(s, "electron5") or std.ascii.eqlIgnoreCase(s, "peng")) return .electron5;
    fail("unknown --scattering: {s} (expected single|electron5)", .{s});
}

fn parseDevicePreference(s: []const u8) zmap.fit.DevicePreference {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "cuda") or std.ascii.eqlIgnoreCase(s, "gpu")) return .cuda;
    if (std.ascii.eqlIgnoreCase(s, "cpu")) return .cpu;
    fail("unknown --device: {s} (expected auto|cuda|cpu)", .{s});
}

fn writeStdout(io: std.Io, bytes: []const u8) !void {
    var buf: [16 * 1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try w.interface.writeAll(bytes);
    try w.interface.flush();
}

fn writeFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = f.writerStreaming(io, &buf);
    try fw.interface.writeAll(bytes);
    try fw.interface.flush();
}

fn axisChar(a: u2) u8 {
    return switch (a) {
        0 => 'X',
        1 => 'Y',
        2 => 'Z',
        else => '?',
    };
}

fn jsonFloat(w: *std.Io.Writer, v: f64) !void {
    if (std.math.isFinite(v)) {
        try w.print("{d:.6}", .{v});
    } else {
        try w.writeAll("null");
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len < 2) {
        std.debug.print(usage_text, .{build_options.version});
        std.process.exit(2);
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        std.debug.print(usage_text, .{build_options.version});
        return;
    }
    if (std.mem.eql(u8, cmd, "-V") or std.mem.eql(u8, cmd, "--version")) {
        var buf: [64]u8 = undefined;
        try writeStdout(io, std.fmt.bufPrint(&buf, "zmap {s}\n", .{build_options.version}) catch unreachable);
        return;
    }

    if (std.mem.eql(u8, cmd, "info")) {
        try cmdInfo(alloc, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "rscc")) {
        try cmdRscc(alloc, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "qscore")) {
        try cmdQscore(alloc, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "fit")) {
        try cmdFit(alloc, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "synth")) {
        try cmdSynth(alloc, io, args[2..]);
    } else {
        fail("unknown command: {s}\nRun 'zmap --help' for usage.", .{cmd});
    }
}

fn cmdInfo(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var map_path: ?[]const u8 = null;
    var origin_mode: zmap.map.OriginMode = .auto;
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--origin-mode")) {
            origin_mode = parseOriginMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--map")) {
            map_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(usage_text, .{build_options.version});
            return;
        } else if (a.len > 0 and a[0] != '-') {
            map_path = a;
        } else {
            fail("unknown flag for info: {s}", .{a});
        }
    }
    const path = map_path orelse fail("info requires <map.mrc>", .{});
    var dm = zmap.map.DensityMap.loadFile(alloc, io, path, origin_mode, max_map_bytes) catch |err| {
        fail("failed to load map '{s}': {s}", .{ path, @errorName(err) });
    };
    defer dm.deinit();

    const stats = try dm.computeStats(alloc);
    const bounds = dm.worldBounds();

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;

    if (json_out) {
        try w.writeAll("{");
        try w.print("\"dims_crs\":[{d},{d},{d}],", .{ dm.dims_crs[0], dm.dims_crs[1], dm.dims_crs[2] });
        try w.print("\"m_grid\":[{d},{d},{d}],", .{ dm.header.mx, dm.header.my, dm.header.mz });
        try w.print("\"nstart\":[{d},{d},{d}],", .{ dm.header.nxstart, dm.header.nystart, dm.header.nzstart });
        try w.print("\"mapc_mapr_maps\":[{d},{d},{d}],", .{ dm.header.mapc, dm.header.mapr, dm.header.maps });
        try w.print("\"axis_order\":\"{c}{c}{c}\",", .{ axisChar(dm.crs_to_xyz[0]), axisChar(dm.crs_to_xyz[1]), axisChar(dm.crs_to_xyz[2]) });
        try w.print("\"mode\":{d},", .{@backingInt(dm.header.mode)});
        try w.print("\"endian\":\"{s}\",", .{@tagName(dm.header.endian)});
        try w.print("\"voxel_size\":[{d:.6},{d:.6},{d:.6}],", .{ dm.voxel_size[0], dm.voxel_size[1], dm.voxel_size[2] });
        try w.print("\"header_origin\":[{d:.6},{d:.6},{d:.6}],", .{ dm.header.origin[0], dm.header.origin[1], dm.header.origin[2] });
        try w.print("\"effective_origin\":[{d:.6},{d:.6},{d:.6}],", .{ dm.origin_xyz[0], dm.origin_xyz[1], dm.origin_xyz[2] });
        try w.print("\"cell_a\":[{d:.4},{d:.4},{d:.4}],", .{ dm.header.cella[0], dm.header.cella[1], dm.header.cella[2] });
        try w.print("\"cell_b\":[{d:.4},{d:.4},{d:.4}],", .{ dm.header.cellb[0], dm.header.cellb[1], dm.header.cellb[2] });
        try w.print("\"bounds_lo\":[{d:.4},{d:.4},{d:.4}],", .{ bounds.lo[0], bounds.lo[1], bounds.lo[2] });
        try w.print("\"bounds_hi\":[{d:.4},{d:.4},{d:.4}],", .{ bounds.hi[0], bounds.hi[1], bounds.hi[2] });
        try w.print("\"stats\":{{\"count\":{d},\"min\":{d:.6},\"max\":{d:.6},\"mean\":{d:.6},\"std\":{d:.6},\"p01\":{d:.6},\"p05\":{d:.6},\"p25\":{d:.6},\"p50\":{d:.6},\"p75\":{d:.6},\"p95\":{d:.6},\"p99\":{d:.6},\"p999\":{d:.6}}}", .{
            stats.count, stats.min, stats.max,  stats.mean, stats.std_dev,
            stats.p01,   stats.p05, stats.p25,  stats.p50,  stats.p75,
            stats.p95,   stats.p99, stats.p999,
        });
        try w.writeAll("}\n");
    } else {
        try w.print("Map:             {s}\n", .{path});
        try w.print("Mode / Endian:   {d} ({s}) / {s}\n", .{ @backingInt(dm.header.mode), @tagName(dm.header.mode), @tagName(dm.header.endian) });
        try w.print("Dimensions CRS:  {d} x {d} x {d} ({d} voxels)\n", .{ dm.dims_crs[0], dm.dims_crs[1], dm.dims_crs[2], stats.count });
        try w.print("Grid M:          {d} x {d} x {d}\n", .{ dm.header.mx, dm.header.my, dm.header.mz });
        try w.print("Axis Order:      MAPC={d} ({c}), MAPR={d} ({c}), MAPS={d} ({c})\n", .{
            dm.header.mapc, axisChar(dm.crs_to_xyz[0]),
            dm.header.mapr, axisChar(dm.crs_to_xyz[1]),
            dm.header.maps, axisChar(dm.crs_to_xyz[2]),
        });
        try w.print("Cell (A, deg):   {d:.3} {d:.3} {d:.3}  |  {d:.2} {d:.2} {d:.2}\n", .{
            dm.header.cella[0], dm.header.cella[1], dm.header.cella[2],
            dm.header.cellb[0], dm.header.cellb[1], dm.header.cellb[2],
        });
        try w.print("Voxel Size (A):  {d:.5} x {d:.5} x {d:.5}\n", .{ dm.voxel_size[0], dm.voxel_size[1], dm.voxel_size[2] });
        try w.print("NSTART (CRS):    {d}, {d}, {d}\n", .{ dm.header.nxstart, dm.header.nystart, dm.header.nzstart });
        try w.print("Header Origin:   {d:.4}, {d:.4}, {d:.4}\n", .{ dm.header.origin[0], dm.header.origin[1], dm.header.origin[2] });
        try w.print("Effective Orig:  {d:.4}, {d:.4}, {d:.4} ({s})\n", .{ dm.origin_xyz[0], dm.origin_xyz[1], dm.origin_xyz[2], @tagName(origin_mode) });
        try w.print("World Bounds:    [{d:.2}, {d:.2}, {d:.2}] .. [{d:.2}, {d:.2}, {d:.2}] A\n", .{
            bounds.lo[0], bounds.lo[1], bounds.lo[2],
            bounds.hi[0], bounds.hi[1], bounds.hi[2],
        });
        try w.print("Stats:           min={d:.6} max={d:.6} mean={d:.6} std={d:.6}\n", .{ stats.min, stats.max, stats.mean, stats.std_dev });
        try w.print("Percentiles:     p01={d:.5} p05={d:.5} p25={d:.5} p50={d:.5} p75={d:.5} p95={d:.5} p99={d:.5} p999={d:.5}\n", .{
            stats.p01, stats.p05, stats.p25, stats.p50, stats.p75, stats.p95, stats.p99, stats.p999,
        });
    }
    try writeStdout(io, aw.written());
}

fn cmdRscc(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var map_path: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;
    var out_tsv: ?[]const u8 = null;
    var origin_mode: zmap.map.OriginMode = .auto;
    var model_opts: zmap.model.LoadOptions = .{};
    var rscc_opts: zmap.rscc.Options = .{};
    var per_residue = false;
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--map")) {
            map_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--res") or std.mem.eql(u8, a, "--resolution")) {
            rscc_opts.resolution = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--mask-radius")) {
            rscc_opts.mask_radius = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--box-padding")) {
            rscc_opts.box_padding = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--scattering")) {
            rscc_opts.scattering = parseScattering(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--use-b")) {
            rscc_opts.use_b_factor = true;
        } else if (std.mem.eql(u8, a, "--sigma")) {
            rscc_opts.sigma_override = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            rscc_opts.threads = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--origin-mode")) {
            origin_mode = parseOriginMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--no-hetatm")) {
            model_opts.include_hetatm = false;
        } else if (std.mem.eql(u8, a, "--include-hetatm")) {
            model_opts.include_hetatm = true;
        } else if (std.mem.eql(u8, a, "--include-h")) {
            model_opts.include_hydrogens = true;
        } else if (std.mem.eql(u8, a, "--all-altlocs")) {
            model_opts.keep_all_altlocs = true;
        } else if (std.mem.eql(u8, a, "--per-residue")) {
            per_residue = true;
        } else if (std.mem.eql(u8, a, "--out-tsv")) {
            out_tsv = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(usage_text, .{build_options.version});
            return;
        } else {
            fail("unknown flag for rscc: {s}", .{a});
        }
    }

    const mp = map_path orelse fail("rscc requires --map", .{});
    const mdp = model_path orelse fail("rscc requires --model", .{});

    var dm = zmap.map.DensityMap.loadFile(alloc, io, mp, origin_mode, max_map_bytes) catch |err| {
        fail("failed to load map '{s}': {s}", .{ mp, @errorName(err) });
    };
    defer dm.deinit();

    var mdl = zmap.model.loadFile(alloc, io, mdp, model_opts) catch |err| {
        fail("failed to load model '{s}': {s}", .{ mdp, @errorName(err) });
    };
    defer mdl.deinit();

    var res = try zmap.rscc.compute(alloc, &dm, &mdl, rscc_opts);
    defer res.deinit();

    if (out_tsv) |tp| {
        var taw: std.Io.Writer.Allocating = .init(alloc);
        defer taw.deinit();
        try taw.writer.writeAll("chain\tres_seq\ti_code\tres_name\tn_atoms\tn_voxels\trscc\n");
        for (res.per_residue) |rr| {
            const ic: u8 = if (rr.i_code == 0 or rr.i_code == ' ') '.' else rr.i_code;
            try taw.writer.print("{s}\t{d}\t{c}\t{s}\t{d}\t{d}\t{d:.6}\n", .{
                rr.chain_id, rr.res_seq, ic, rr.res_name, rr.n_atoms, rr.n_voxels, rr.rscc,
            });
        }
        try writeFile(io, tp, taw.written());
    }

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;

    if (json_out) {
        try w.writeAll("{");
        try w.print("\"n_atoms\":{d},\"n_residues\":{d},", .{ mdl.atoms.len, mdl.residues.len });
        try w.print("\"resolution\":{d:.4},\"mask_radius\":{d:.4},\"scattering\":\"{s}\",", .{
            rscc_opts.resolution, rscc_opts.mask_radius, @tagName(rscc_opts.scattering),
        });
        try w.writeAll("\"cc_mask\":");
        try jsonFloat(w, res.cc_mask);
        try w.writeAll(",\"cc_box\":");
        try jsonFloat(w, res.cc_box);
        try w.writeAll(",\"cc_volume\":");
        try jsonFloat(w, res.cc_volume);
        try w.writeAll(",\"cc_peaks\":");
        try jsonFloat(w, res.cc_peaks);
        try w.print(",\"n_mask_voxels\":{d},\"n_box_voxels\":{d},\"n_volume_voxels\":{d},\"n_peaks_voxels\":{d}", .{
            res.n_mask_voxels, res.n_box_voxels, res.n_volume_voxels, res.n_peaks_voxels,
        });
        if (per_residue) {
            try w.writeAll(",\"per_residue\":[");
            for (res.per_residue, 0..) |rr, idx| {
                if (idx > 0) try w.writeByte(',');
                try w.print("{{\"chain\":\"{s}\",\"res_seq\":{d},\"res_name\":\"{s}\",\"n_voxels\":{d},\"rscc\":", .{
                    rr.chain_id, rr.res_seq, rr.res_name, rr.n_voxels,
                });
                try jsonFloat(w, rr.rscc);
                try w.writeByte('}');
            }
            try w.writeByte(']');
        }
        try w.writeAll("}\n");
    } else {
        try w.print("RSCC Summary ({d} atoms, {d} residues, res={d:.2} A, mask={d:.2} A, {s})\n", .{
            mdl.atoms.len, mdl.residues.len, rscc_opts.resolution, rscc_opts.mask_radius, @tagName(rscc_opts.scattering),
        });
        try w.print("  CC_mask:   {d:.6}  ({d} voxels)\n", .{ res.cc_mask, res.n_mask_voxels });
        try w.print("  CC_box:    {d:.6}  ({d} voxels)\n", .{ res.cc_box, res.n_box_voxels });
        try w.print("  CC_volume: {d:.6}  ({d} voxels)\n", .{ res.cc_volume, res.n_volume_voxels });
        try w.print("  CC_peaks:  {d:.6}  ({d} voxels)\n", .{ res.cc_peaks, res.n_peaks_voxels });
        if (res.per_chain.len > 0) {
            try w.writeAll("Per-chain mean residue RSCC:\n");
            for (res.per_chain) |ch| {
                try w.print("  Chain {s}: mean={d:.4} min={d:.4} max={d:.4} ({d} residues)\n", .{
                    ch.chain_id, ch.mean_rscc, ch.min_rscc, ch.max_rscc, ch.n_residues,
                });
            }
        }
        if (per_residue) {
            try w.writeAll("Per-residue RSCC:\n");
            for (res.per_residue) |rr| {
                try w.print("  {s} {s:3} {d:5}: {d:.5} ({d} vox)\n", .{
                    rr.chain_id, rr.res_name, rr.res_seq, rr.rscc, rr.n_voxels,
                });
            }
        }
    }
    try writeStdout(io, aw.written());
}

fn cmdQscore(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var map_path: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;
    var out_tsv: ?[]const u8 = null;
    var origin_mode: zmap.map.OriginMode = .auto;
    var model_opts: zmap.model.LoadOptions = .{};
    var q_opts: zmap.qscore.Options = .{};
    var per_residue = false;
    var per_atom = false;
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--map")) {
            map_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--sigma")) {
            q_opts.sigma_ref = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--rad-step")) {
            q_opts.rad_step = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--max-rad")) {
            q_opts.max_rad = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--points")) {
            q_opts.points_per_shell = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--interp")) {
            q_opts.interp = parseInterpMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            q_opts.threads = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--origin-mode")) {
            origin_mode = parseOriginMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--no-hetatm")) {
            model_opts.include_hetatm = false;
        } else if (std.mem.eql(u8, a, "--include-hetatm")) {
            model_opts.include_hetatm = true;
        } else if (std.mem.eql(u8, a, "--include-h")) {
            model_opts.include_hydrogens = true;
        } else if (std.mem.eql(u8, a, "--all-altlocs")) {
            model_opts.keep_all_altlocs = true;
        } else if (std.mem.eql(u8, a, "--per-residue")) {
            per_residue = true;
        } else if (std.mem.eql(u8, a, "--per-atom")) {
            per_atom = true;
        } else if (std.mem.eql(u8, a, "--out-tsv")) {
            out_tsv = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(usage_text, .{build_options.version});
            return;
        } else {
            fail("unknown flag for qscore: {s}", .{a});
        }
    }

    const mp = map_path orelse fail("qscore requires --map", .{});
    const mdp = model_path orelse fail("qscore requires --model", .{});

    var dm = zmap.map.DensityMap.loadFile(alloc, io, mp, origin_mode, max_map_bytes) catch |err| {
        fail("failed to load map '{s}': {s}", .{ mp, @errorName(err) });
    };
    defer dm.deinit();

    var mdl = zmap.model.loadFile(alloc, io, mdp, model_opts) catch |err| {
        fail("failed to load model '{s}': {s}", .{ mdp, @errorName(err) });
    };
    defer mdl.deinit();

    var res = try zmap.qscore.compute(alloc, &dm, &mdl, q_opts);
    defer res.deinit();

    if (out_tsv) |tp| {
        var taw: std.Io.Writer.Allocating = .init(alloc);
        defer taw.deinit();
        if (per_atom) {
            try taw.writer.writeAll("serial\tchain\tres_seq\tres_name\tatom_name\tis_backbone\tn_samples\tq_score\n");
            for (res.per_atom) |aq| {
                try taw.writer.print("{d}\t{s}\t{d}\t{s}\t{s}\t{d}\t{d}\t{d:.6}\n", .{
                    aq.serial, aq.chain_id, aq.res_seq, aq.res_name, aq.atom_name, @intFromBool(aq.is_backbone), aq.n_samples, aq.q_score,
                });
            }
        } else {
            try taw.writer.writeAll("chain\tres_seq\ti_code\tres_name\tn_atoms\tq_mean\tq_backbone\tq_sidechain\n");
            for (res.per_residue) |rr| {
                const ic: u8 = if (rr.i_code == 0 or rr.i_code == ' ') '.' else rr.i_code;
                try taw.writer.print("{s}\t{d}\t{c}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\n", .{
                    rr.chain_id, rr.res_seq, ic, rr.res_name, rr.n_atoms, rr.q_mean, rr.q_backbone, rr.q_sidechain,
                });
            }
        }
        try writeFile(io, tp, taw.written());
    }

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;

    if (json_out) {
        try w.writeAll("{");
        try w.print("\"n_atoms\":{d},\"n_residues\":{d},\"sigma_ref\":{d:.4},\"rad_step\":{d:.4},\"max_rad\":{d:.4},\"points_per_shell\":{d},\"interp\":\"{s}\",", .{
            res.n_atoms, mdl.residues.len, q_opts.sigma_ref, q_opts.rad_step, q_opts.max_rad, q_opts.points_per_shell, @tagName(q_opts.interp),
        });
        try w.writeAll("\"mean_q\":");
        try jsonFloat(w, res.mean_q);
        try w.writeAll(",\"mean_backbone_q\":");
        try jsonFloat(w, res.mean_backbone_q);
        try w.writeAll(",\"mean_sidechain_q\":");
        try jsonFloat(w, res.mean_sidechain_q);
        try w.writeAll(",\"min_q\":");
        try jsonFloat(w, res.min_q);
        try w.writeAll(",\"max_q\":");
        try jsonFloat(w, res.max_q);
        if (per_residue) {
            try w.writeAll(",\"per_residue\":[");
            for (res.per_residue, 0..) |rr, idx| {
                if (idx > 0) try w.writeByte(',');
                try w.print("{{\"chain\":\"{s}\",\"res_seq\":{d},\"res_name\":\"{s}\",\"q_mean\":", .{
                    rr.chain_id, rr.res_seq, rr.res_name,
                });
                try jsonFloat(w, rr.q_mean);
                try w.writeByte('}');
            }
            try w.writeByte(']');
        }
        if (per_atom) {
            try w.writeAll(",\"per_atom\":[");
            for (res.per_atom, 0..) |aq, idx| {
                if (idx > 0) try w.writeByte(',');
                try w.print("{{\"serial\":{d},\"chain\":\"{s}\",\"res_seq\":{d},\"atom_name\":\"{s}\",\"n_samples\":{d},\"q_score\":", .{
                    aq.serial, aq.chain_id, aq.res_seq, aq.atom_name, aq.n_samples,
                });
                try jsonFloat(w, aq.q_score);
                try w.writeByte('}');
            }
            try w.writeByte(']');
        }
        try w.writeAll("}\n");
    } else {
        try w.print("Q-score Summary ({d} atoms, {d} residues, sigma={d:.2} A, shells=0..{d:.1}/{d:.2}, pts={d}, {s})\n", .{
            res.n_atoms, mdl.residues.len, q_opts.sigma_ref, q_opts.max_rad, q_opts.rad_step, q_opts.points_per_shell, @tagName(q_opts.interp),
        });
        try w.print("  Mean Q-score:      {d:.6}\n", .{res.mean_q});
        try w.print("  Backbone Q-score:  {d:.6}\n", .{res.mean_backbone_q});
        try w.print("  Sidechain Q-score: {d:.6}\n", .{res.mean_sidechain_q});
        try w.print("  Min / Max Q-score: {d:.6} / {d:.6}\n", .{ res.min_q, res.max_q });
        if (per_residue) {
            try w.writeAll("Per-residue Q-score:\n");
            for (res.per_residue) |rr| {
                try w.print("  {s} {s:3} {d:5}: mean={d:.5} bb={d:.5} sc={d:.5}\n", .{
                    rr.chain_id, rr.res_name, rr.res_seq, rr.q_mean, rr.q_backbone, rr.q_sidechain,
                });
            }
        }
        if (per_atom) {
            try w.writeAll("Per-atom Q-score:\n");
            for (res.per_atom) |aq| {
                try w.print("  {d:6} {s} {s:3} {d:5} {s:4}: {d:.5} ({d} pts)\n", .{
                    aq.serial, aq.chain_id, aq.res_name, aq.res_seq, aq.atom_name, aq.q_score, aq.n_samples,
                });
            }
        }
    }
    try writeStdout(io, aw.written());
}

fn cmdFit(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var map_path: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var origin_mode: zmap.map.OriginMode = .auto;
    var model_opts: zmap.model.LoadOptions = .{};
    var fit_opts: zmap.fit.Options = .{};
    var eval_res: f64 = 3.0;
    var threads: usize = 0;
    var eval_qscore = true;
    var json_out = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--map")) {
            map_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--res") or std.mem.eql(u8, a, "--resolution")) {
            eval_res = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--global")) {
            fit_opts.global_search = true;
        } else if (std.mem.eql(u8, a, "--samples")) {
            fit_opts.global_samples = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--top-k")) {
            fit_opts.global_top_k = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--trans-radius")) {
            fit_opts.global_trans_radius = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--no-multiscale")) {
            fit_opts.multiscale = false;
        } else if (std.mem.eql(u8, a, "--interp")) {
            fit_opts.interp = parseInterpMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--device")) {
            fit_opts.device = parseDevicePreference(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            threads = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--origin-mode")) {
            origin_mode = parseOriginMode(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--no-hetatm")) {
            model_opts.include_hetatm = false;
        } else if (std.mem.eql(u8, a, "--include-hetatm")) {
            model_opts.include_hetatm = true;
        } else if (std.mem.eql(u8, a, "--no-qscore")) {
            eval_qscore = false;
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(usage_text, .{build_options.version});
            return;
        } else {
            fail("unknown flag for fit: {s}", .{a});
        }
    }

    const mp = map_path orelse fail("fit requires --map", .{});
    const mdp = model_path orelse fail("fit requires --model", .{});

    var dm = zmap.map.DensityMap.loadFile(alloc, io, mp, origin_mode, max_map_bytes) catch |err| {
        fail("failed to load map '{s}': {s}", .{ mp, @errorName(err) });
    };
    defer dm.deinit();

    if (fit_opts.interp == .cubic) try dm.ensureCubicBSpline();

    var mdl = zmap.model.loadFile(alloc, io, mdp, model_opts) catch |err| {
        fail("failed to load model '{s}': {s}", .{ mdp, @errorName(err) });
    };
    defer mdl.deinit();

    fit_opts.resolution = eval_res;
    var rscc_before = try zmap.rscc.compute(alloc, &dm, &mdl, .{ .resolution = eval_res, .threads = threads });
    defer rscc_before.deinit();

    var q_before_val: f64 = std.math.nan(f64);
    if (eval_qscore) {
        var qb = try zmap.qscore.compute(alloc, &dm, &mdl, .{ .threads = threads });
        defer qb.deinit();
        q_before_val = qb.mean_q;
    }

    const fit_res = zmap.fit.fitInPlace(alloc, &dm, &mdl, fit_opts) catch |err| switch (err) {
        error.CudaUnavailable => fail("CUDA device requested (--device cuda) but unavailable", .{}),
        else => return err,
    };

    var rscc_after = try zmap.rscc.compute(alloc, &dm, &mdl, .{ .resolution = eval_res, .threads = threads });
    defer rscc_after.deinit();

    var q_after_val: f64 = std.math.nan(f64);
    if (eval_qscore) {
        var qa = try zmap.qscore.compute(alloc, &dm, &mdl, .{ .threads = threads });
        defer qa.deinit();
        q_after_val = qa.mean_q;
    }

    if (out_path) |op| {
        try mdl.writeFile(io, op);
    }

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;

    if (json_out) {
        try w.writeAll("{");
        try w.print("\"n_atoms\":{d},\"global\":{s},\"device\":\"{s}\",\"evals\":{d},", .{
            mdl.atoms.len, if (fit_opts.global_search) "true" else "false", fit_res.backend, fit_res.evals,
        });
        try w.print("\"translation\":[{d:.6},{d:.6},{d:.6}],", .{ fit_res.translation[0], fit_res.translation[1], fit_res.translation[2] });
        try w.print("\"rot_vec\":[{d:.6},{d:.6},{d:.6}],", .{ fit_res.rot_vec[0], fit_res.rot_vec[1], fit_res.rot_vec[2] });
        try w.print("\"shift_angstrom\":{d:.6},\"rotation_deg\":{d:.6},", .{ fit_res.shift_angstrom, fit_res.rotation_deg });
        try w.print("\"mean_density_before\":{d:.6},\"mean_density_after\":{d:.6},", .{ fit_res.score_before, fit_res.score_after });
        try w.writeAll("\"cc_mask_before\":");
        try jsonFloat(w, rscc_before.cc_mask);
        try w.writeAll(",\"cc_mask_after\":");
        try jsonFloat(w, rscc_after.cc_mask);
        try w.writeAll(",\"qscore_before\":");
        try jsonFloat(w, q_before_val);
        try w.writeAll(",\"qscore_after\":");
        try jsonFloat(w, q_after_val);
        try w.writeAll("}\n");
    } else {
        try w.print("Rigid-Body Fit ({d} atoms, {d} evals, global={s}, device={s})\n", .{
            mdl.atoms.len, fit_res.evals, if (fit_opts.global_search) "true" else "false", fit_res.backend,
        });
        try w.print("  Translation:   ({d:.4}, {d:.4}, {d:.4}) A  (|T| = {d:.4} A)\n", .{
            fit_res.translation[0], fit_res.translation[1], fit_res.translation[2], fit_res.shift_angstrom,
        });
        try w.print("  Rotation:      {d:.4} deg  (vec: {d:.4}, {d:.4}, {d:.4} rad)\n", .{
            fit_res.rotation_deg, fit_res.rot_vec[0], fit_res.rot_vec[1], fit_res.rot_vec[2],
        });
        try w.print("  Mean density:  {d:.6} -> {d:.6}\n", .{ fit_res.score_before, fit_res.score_after });
        try w.print("  CC_mask:       {d:.6} -> {d:.6}\n", .{ rscc_before.cc_mask, rscc_after.cc_mask });
        if (eval_qscore) {
            try w.print("  Q-score:       {d:.6} -> {d:.6}\n", .{ q_before_val, q_after_val });
        }
        if (out_path) |op| {
            try w.print("  Wrote fitted:  {s}\n", .{op});
        }
    }
    try writeStdout(io, aw.written());
}

fn cmdSynth(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var map_path: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var origin_mode: zmap.map.OriginMode = .auto;
    var rscc_opts: zmap.rscc.Options = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--map")) {
            map_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = nextArg(args, &i, a);
        } else if (std.mem.eql(u8, a, "--res") or std.mem.eql(u8, a, "--resolution")) {
            rscc_opts.resolution = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--scattering")) {
            rscc_opts.scattering = parseScattering(nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--use-b")) {
            rscc_opts.use_b_factor = true;
        } else if (std.mem.eql(u8, a, "--sigma")) {
            rscc_opts.sigma_override = parseFloatArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            rscc_opts.threads = parseUsizeArg(a, nextArg(args, &i, a));
        } else if (std.mem.eql(u8, a, "--origin-mode")) {
            origin_mode = parseOriginMode(nextArg(args, &i, a));
        } else {
            fail("unknown flag for synth: {s}", .{a});
        }
    }

    const mp = map_path orelse fail("synth requires --map", .{});
    const mdp = model_path orelse fail("synth requires --model", .{});
    const op = out_path orelse fail("synth requires --out", .{});

    var tmpl = try zmap.map.DensityMap.loadFile(alloc, io, mp, origin_mode, max_map_bytes);
    defer tmpl.deinit();
    var mdl = try zmap.model.loadFile(alloc, io, mdp, .{});
    defer mdl.deinit();
    var sim = try zmap.rscc.synthesizeDensity(alloc, &tmpl, &mdl, rscc_opts);
    defer sim.deinit();
    try sim.writeMrcFile(io, op);
}
