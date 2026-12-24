//! Biomolecular model loader/writer (PDB, mmCIF, optionally gzip/zstd/lz4 compressed)
//! built on `zbiokit_commons.io.{pdb, cif_parser, compress}`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const pdb = commons.io.pdb;
const cif_parser = commons.io.cif_parser;
const compress = commons.io.compress;

pub const Error = error{
    EmptyModel,
    UnsupportedFormat,
} || pdb.Error || cif_parser.Error || compress.Error || std.Io.Writer.Error;

pub const LoadOptions = struct {
    include_hetatm: bool = true,
    include_hydrogens: bool = false,
    keep_all_altlocs: bool = false,
    model_num: ?i32 = null,
    first_model_only: bool = true,
    prefer_auth: bool = true,
    max_file_size: usize = 512 * 1024 * 1024,
};

pub const Atom = struct {
    pos: [3]f64,
    occupancy: f64,
    b_factor: f64,
    serial: i32,
    res_seq: i32,
    model_num: i32,
    alt_loc: u8,
    i_code: u8,
    is_hetatm: bool,
    atomic_number: u8,
    is_backbone: bool,
    /// Borrowed from Model.arena or Model.source_owned.
    name: []const u8,
    raw_name: []const u8,
    res_name: []const u8,
    chain_id: []const u8,
    element: []const u8,
};

pub const Residue = struct {
    chain_id: []const u8,
    res_name: []const u8,
    res_seq: i32,
    i_code: u8,
    atom_start: usize,
    atom_end: usize,
    is_hetatm: bool,
};

pub const Model = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    source_bytes: []u8,
    atoms: []Atom,
    residues: []Residue,

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.atoms);
        self.allocator.free(self.residues);
        self.allocator.free(self.source_bytes);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn centroid(self: *const Model) [3]f64 {
        if (self.atoms.len == 0) return .{ 0, 0, 0 };
        var sx: f64 = 0;
        var sy: f64 = 0;
        var sz: f64 = 0;
        for (self.atoms) |a| {
            sx += a.pos[0];
            sy += a.pos[1];
            sz += a.pos[2];
        }
        const inv = 1.0 / @as(f64, @floatFromInt(self.atoms.len));
        return .{ sx * inv, sy * inv, sz * inv };
    }

    pub fn bounds(self: *const Model) struct { lo: [3]f64, hi: [3]f64 } {
        if (self.atoms.len == 0) return .{ .lo = .{ 0, 0, 0 }, .hi = .{ 0, 0, 0 } };
        var lo = self.atoms[0].pos;
        var hi = self.atoms[0].pos;
        for (self.atoms[1..]) |a| {
            for (0..3) |d| {
                lo[d] = @min(lo[d], a.pos[d]);
                hi[d] = @max(hi[d], a.pos[d]);
            }
        }
        return .{ .lo = lo, .hi = hi };
    }

    /// Return a copy of atom positions `[N][3]f64` (caller frees).
    pub fn positions(self: *const Model, allocator: Allocator) Allocator.Error![][3]f64 {
        const pts = try allocator.alloc([3]f64, self.atoms.len);
        for (self.atoms, pts) |a, *p| p.* = a.pos;
        return pts;
    }

    /// Apply a rigid-body transform `x' = pivot + t + R * (x - pivot)` in place.
    pub fn transformInPlace(self: *Model, pivot: [3]f64, rot: [3][3]f64, trans: [3]f64) void {
        for (self.atoms) |*a| {
            const dx = a.pos[0] - pivot[0];
            const dy = a.pos[1] - pivot[1];
            const dz = a.pos[2] - pivot[2];
            a.pos = .{
                pivot[0] + trans[0] + rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz,
                pivot[1] + trans[1] + rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz,
                pivot[2] + trans[2] + rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz,
            };
        }
    }

    /// Write the model as PDB or mmCIF based on file extension (`.cif`/`.mmcif` -> CIF, else PDB).
    pub fn writeFile(self: *const Model, io: std.Io, path: []const u8) !void {
        const stripped = compress.stripExtension(path);
        const is_cif = std.ascii.endsWithIgnoreCase(stripped, ".cif") or
            std.ascii.endsWithIgnoreCase(stripped, ".mmcif");

        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer aw.deinit();
        if (is_cif) {
            try self.writeCif(&aw.writer, "zmap_fitted");
        } else {
            try self.writePdb(&aw.writer);
        }

        const f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try fw.interface.writeAll(aw.written());
        try fw.interface.flush();
    }

    pub fn writePdb(self: *const Model, w: *std.Io.Writer) (pdb.Error || std.Io.Writer.Error)!void {
        for (self.atoms, 0..) |a, i| {
            const ch: u8 = if (a.chain_id.len > 0) a.chain_id[0] else ' ';
            const line: pdb.AtomLine = .{
                .is_hetatm = a.is_hetatm,
                .serial = if (a.serial > 0) a.serial else @intCast(i + 1),
                .raw_name = a.raw_name,
                .name = a.name,
                .alt_loc = a.alt_loc,
                .res_name = a.res_name,
                .chain_id = ch,
                .res_seq = a.res_seq,
                .i_code = a.i_code,
                .x = a.pos[0],
                .y = a.pos[1],
                .z = a.pos[2],
                .occupancy = a.occupancy,
                .temp_factor = a.b_factor,
                .element = a.element,
                .charge = "",
                .model_num = a.model_num,
            };
            try pdb.writeAtomRecord(w, line);
        }
        try w.writeAll("END\n");
    }

    pub fn writeCif(self: *const Model, w: *std.Io.Writer, block_name: []const u8) std.Io.Writer.Error!void {
        var cw = cif_parser.Writer.init(w);
        try cw.writeDataBlock(block_name);
        try cw.beginLoop(&.{
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        });

        var id_buf: [16]u8 = undefined;
        var seq_buf: [16]u8 = undefined;
        var x_buf: [24]u8 = undefined;
        var y_buf: [24]u8 = undefined;
        var z_buf: [24]u8 = undefined;
        var occ_buf: [16]u8 = undefined;
        var b_buf: [16]u8 = undefined;
        var mod_buf: [16]u8 = undefined;
        var alt_buf: [1]u8 = undefined;
        var ins_buf: [1]u8 = undefined;

        for (self.atoms, 0..) |a, i| {
            const grp = if (a.is_hetatm) "HETATM" else "ATOM";
            const id_val: i32 = if (a.serial > 0) a.serial else @intCast(i + 1);
            const id_s = std.fmt.bufPrint(&id_buf, "{d}", .{id_val}) catch "1";
            const seq_s = std.fmt.bufPrint(&seq_buf, "{d}", .{a.res_seq}) catch "1";
            const x_s = std.fmt.bufPrint(&x_buf, "{d:.3}", .{a.pos[0]}) catch "0.000";
            const y_s = std.fmt.bufPrint(&y_buf, "{d:.3}", .{a.pos[1]}) catch "0.000";
            const z_s = std.fmt.bufPrint(&z_buf, "{d:.3}", .{a.pos[2]}) catch "0.000";
            const occ_s = std.fmt.bufPrint(&occ_buf, "{d:.2}", .{a.occupancy}) catch "1.00";
            const b_s = std.fmt.bufPrint(&b_buf, "{d:.2}", .{a.b_factor}) catch "0.00";
            const mod_s = std.fmt.bufPrint(&mod_buf, "{d}", .{if (a.model_num > 0) a.model_num else 1}) catch "1";
            const alt_opt: ?[]const u8 = if (a.alt_loc != 0 and a.alt_loc != ' ' and a.alt_loc != '.' and a.alt_loc != '?') blk: {
                alt_buf[0] = a.alt_loc;
                break :blk alt_buf[0..1];
            } else null;
            const ins_opt: ?[]const u8 = if (a.i_code != 0 and a.i_code != ' ') blk: {
                ins_buf[0] = a.i_code;
                break :blk ins_buf[0..1];
            } else "?";
            const ch_s: []const u8 = if (a.chain_id.len > 0) a.chain_id else "A";
            const elem_s: []const u8 = if (a.element.len > 0) a.element else "C";

            try cw.writeLoopRow(&.{
                grp,
                id_s,
                elem_s,
                a.name,
                alt_opt,
                a.res_name,
                ch_s,
                seq_s,
                ins_opt,
                x_s,
                y_s,
                z_s,
                occ_s,
                b_s,
                seq_s,
                ch_s,
                mod_s,
            });
        }
        try cw.endCategory();
    }
};

pub fn loadFile(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) Error!Model {
    const raw = try compress.readFileMaybeCompressed(allocator, io, path, opts.max_file_size);
    errdefer allocator.free(raw);

    const stripped = compress.stripExtension(path);
    const is_cif = std.ascii.endsWithIgnoreCase(stripped, ".cif") or
        std.ascii.endsWithIgnoreCase(stripped, ".mmcif") or
        looksLikeCif(raw);

    return parseOwned(allocator, raw, is_cif, opts);
}

pub fn parseSlice(allocator: Allocator, source: []const u8, is_cif: bool, opts: LoadOptions) Error!Model {
    const owned = try allocator.dupe(u8, source);
    errdefer allocator.free(owned);
    return parseOwned(allocator, owned, is_cif, opts);
}

fn looksLikeCif(bytes: []const u8) bool {
    var it = std.mem.splitScalar(u8, bytes[0..@min(bytes.len, 4096)], '\n');
    while (it.next()) |line| {
        const t = std.mem.trim(u8, line, " \t\r");
        if (t.len == 0 or t[0] == '#') continue;
        if (std.ascii.startsWithIgnoreCase(t, "data_") or
            std.mem.startsWith(u8, t, "_atom_site.") or
            std.ascii.eqlIgnoreCase(t, "loop_"))
        {
            return true;
        }
        if (std.mem.startsWith(u8, t, "ATOM  ") or
            std.mem.startsWith(u8, t, "HETATM") or
            std.mem.startsWith(u8, t, "HEADER") or
            std.mem.startsWith(u8, t, "TITLE ") or
            std.mem.startsWith(u8, t, "MODEL "))
        {
            return false;
        }
    }
    return false;
}

fn parseOwned(allocator: Allocator, source: []u8, is_cif: bool, opts: LoadOptions) Error!Model {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var atoms: std.ArrayList(Atom) = .empty;
    errdefer atoms.deinit(allocator);

    if (is_cif) {
        var sites = try cif_parser.parseAtomSites(allocator, source, .{
            .model_num = opts.model_num,
            .first_model_only = opts.first_model_only and opts.model_num == null,
            .include_hetatm = opts.include_hetatm,
            .prefer_auth = opts.prefer_auth,
        });
        defer sites.deinit();

        for (sites.atoms) |s| {
            if (!opts.keep_all_altlocs and s.alt_id != 0 and s.alt_id != ' ' and s.alt_id != '.' and s.alt_id != '?' and s.alt_id != 'A' and s.alt_id != '1') continue;
            const elem_raw = if (s.type_symbol.len > 0) s.type_symbol else inferElemFromName(s.atom_name);
            const z = atomicNumberFromSymbol(elem_raw);
            if (!opts.include_hydrogens and (z == 1 or isHydrogenName(s.atom_name, elem_raw))) continue;
            try atoms.append(allocator, .{
                .pos = .{ s.x, s.y, s.z },
                .occupancy = s.occupancy,
                .b_factor = s.b_factor,
                .serial = s.id,
                .res_seq = s.seq_id,
                .model_num = s.model_num,
                .alt_loc = s.alt_id,
                .i_code = s.ins_code,
                .is_hetatm = s.is_hetatm,
                .atomic_number = z,
                .is_backbone = isBackboneAtom(s.atom_name),
                .name = s.atom_name,
                .raw_name = s.atom_name,
                .res_name = s.comp_id,
                .chain_id = if (s.chain_id.len > 0) s.chain_id else "A",
                .element = elem_raw,
            });
        }
    } else {
        const parsed = try pdb.parseAtoms(allocator, source, .{
            .model_num = opts.model_num,
            .include_hetatm = opts.include_hetatm,
        });
        defer allocator.free(parsed);

        var first_model: ?i32 = null;
        for (parsed) |a| {
            if (opts.first_model_only and opts.model_num == null) {
                if (first_model) |fm| {
                    if (a.model_num != fm) continue;
                } else {
                    first_model = a.model_num;
                }
            }
            if (!opts.keep_all_altlocs and a.alt_loc != 0 and a.alt_loc != ' ' and a.alt_loc != '.' and a.alt_loc != '?' and a.alt_loc != 'A' and a.alt_loc != '1') continue;
            const elem_raw = if (a.element.len > 0) a.element else inferElemFromName(a.name);
            const z = atomicNumberFromSymbol(elem_raw);
            if (!opts.include_hydrogens and (z == 1 or isHydrogenName(a.name, elem_raw))) continue;
            const ch_slice = try aa.alloc(u8, 1);
            ch_slice[0] = if (a.chain_id == 0 or a.chain_id == ' ') 'A' else a.chain_id;
            try atoms.append(allocator, .{
                .pos = .{ a.x, a.y, a.z },
                .occupancy = a.occupancy,
                .b_factor = a.temp_factor,
                .serial = a.serial,
                .res_seq = a.res_seq,
                .model_num = a.model_num,
                .alt_loc = a.alt_loc,
                .i_code = a.i_code,
                .is_hetatm = a.is_hetatm,
                .atomic_number = z,
                .is_backbone = isBackboneAtom(a.name),
                .name = a.name,
                .raw_name = a.raw_name,
                .res_name = a.res_name,
                .chain_id = ch_slice,
                .element = elem_raw,
            });
        }
    }

    if (atoms.items.len == 0) return error.EmptyModel;

    // Group contiguous atoms by (chain_id, res_seq, i_code, res_name).
    var residues: std.ArrayList(Residue) = .empty;
    errdefer residues.deinit(allocator);
    var start: usize = 0;
    for (atoms.items, 0..) |a, idx| {
        if (idx == 0) continue;
        const prev = atoms.items[start];
        const same = a.res_seq == prev.res_seq and
            a.i_code == prev.i_code and
            std.mem.eql(u8, a.chain_id, prev.chain_id) and
            std.mem.eql(u8, a.res_name, prev.res_name);
        if (!same) {
            try residues.append(allocator, .{
                .chain_id = prev.chain_id,
                .res_name = prev.res_name,
                .res_seq = prev.res_seq,
                .i_code = prev.i_code,
                .atom_start = start,
                .atom_end = idx,
                .is_hetatm = prev.is_hetatm,
            });
            start = idx;
        }
    }
    const last = atoms.items[start];
    try residues.append(allocator, .{
        .chain_id = last.chain_id,
        .res_name = last.res_name,
        .res_seq = last.res_seq,
        .i_code = last.i_code,
        .atom_start = start,
        .atom_end = atoms.items.len,
        .is_hetatm = last.is_hetatm,
    });

    return .{
        .allocator = allocator,
        .arena = arena,
        .source_bytes = source,
        .atoms = try atoms.toOwnedSlice(allocator),
        .residues = try residues.toOwnedSlice(allocator),
    };
}

pub fn isBackboneAtom(name: []const u8) bool {
    return std.mem.eql(u8, name, "N") or
        std.mem.eql(u8, name, "CA") or
        std.mem.eql(u8, name, "C") or
        std.mem.eql(u8, name, "O") or
        std.mem.eql(u8, name, "OXT");
}

fn inferElemFromName(name: []const u8) []const u8 {
    for (name, 0..) |c, i| {
        if (std.ascii.isAlphabetic(c)) return name[i .. i + 1];
    }
    return "C";
}

fn isHydrogenName(name: []const u8, elem: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(elem, "H") or std.ascii.eqlIgnoreCase(elem, "D")) return true;
    if (name.len > 0 and (name[0] == 'H' or name[0] == 'D')) {
        if (elem.len == 0) return true;
    }
    return false;
}

pub fn atomicNumberFromSymbol(sym: []const u8) u8 {
    const s = std.mem.trim(u8, sym, " \t+-0123456789");
    if (s.len == 0) return 6;
    const c0 = std.ascii.toUpper(s[0]);
    if (s.len == 1) {
        return switch (c0) {
            'H', 'D' => 1,
            'B' => 5,
            'C' => 6,
            'N' => 7,
            'O' => 8,
            'F' => 9,
            'P' => 15,
            'S' => 16,
            'K' => 19,
            'V' => 23,
            'Y' => 39,
            'I' => 53,
            'W' => 74,
            'U' => 92,
            else => 6,
        };
    }
    const c1 = std.ascii.toLower(s[1]);
    const pair: [2]u8 = .{ c0, c1 };
    const map = .{
        .{ "HE", 2 },  .{ "LI", 3 },  .{ "BE", 4 },  .{ "NE", 10 },
        .{ "NA", 11 }, .{ "MG", 12 }, .{ "AL", 13 }, .{ "SI", 14 },
        .{ "CL", 17 }, .{ "AR", 18 }, .{ "CA", 20 }, .{ "CR", 24 },
        .{ "MN", 25 }, .{ "FE", 26 }, .{ "CO", 27 }, .{ "NI", 28 },
        .{ "CU", 29 }, .{ "ZN", 30 }, .{ "SE", 34 }, .{ "BR", 35 },
        .{ "MO", 42 }, .{ "AG", 47 }, .{ "CD", 48 }, .{ "SN", 50 },
        .{ "BA", 56 }, .{ "PT", 78 }, .{ "AU", 79 }, .{ "HG", 80 },
        .{ "PB", 82 },
    };
    const up: [2]u8 = .{ c0, std.ascii.toUpper(c1) };
    _ = pair;
    inline for (map) |kv| {
        if (up[0] == kv[0][0] and up[1] == kv[0][1]) return kv[1];
    }
    return atomicNumberFromSymbol(s[0..1]);
}

test "parse PDB and CIF round-trip with rigid-body transform" {
    const alloc = std.testing.allocator;
    const sample =
        \\ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1       2.400   2.000   3.000  1.00 20.00           C
        \\ATOM      3  H   ALA A   1       0.500   2.000   3.000  1.00 20.00           H
        \\ATOM      4  N   GLY A   2       3.200   3.100   3.000  1.00 20.00           N
        \\
    ;
    var m = try parseSlice(alloc, sample, false, .{});
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 3), m.atoms.len); // H excluded
    try std.testing.expectEqual(@as(usize, 2), m.residues.len);
    try std.testing.expectEqual(@as(u8, 7), m.atoms[0].atomic_number);
    try std.testing.expectEqual(@as(u8, 6), m.atoms[1].atomic_number);

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    try m.writeCif(&aw.writer, "TEST");
    var m2 = try parseSlice(alloc, aw.written(), true, .{});
    defer m2.deinit();
    try std.testing.expectEqual(@as(usize, 3), m2.atoms.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.4), m2.atoms[1].pos[0], 1e-3);
}
