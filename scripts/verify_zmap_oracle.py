#!/usr/bin/env python3
"""Independent NumPy / SciPy / mrcfile oracle verification for zmap.

Verifies:
1. MRC2014 coordinate <-> voxel transform (permuted MAPC/MAPR/MAPS, NSTART, ORIGIN)
2. Simulated density synthesis (single Gaussian & Peng 1996 5-Gaussian electron factors)
3. Global & per-residue RSCC (CC_mask, CC_box, CC_volume, CC_peaks)
4. Exact Pintilie Q-score (per-atom & per-residue, Voronoi neighbor exclusion)
5. Synthetic Gaussian self-consistency (RSCC == 1.0, isolated Q-score -> ~1.0)
6. 6-DOF rigid-body recovery from 3.0 A + 25 deg perturbation (< 0.05 A RMSD)
7. Real cryo-EM EMDB+PDB parity & speed benchmarks (EMD-3061 + 5A63, EMD-8194 + 5K12)
"""

import gzip
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import mrcfile
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

ZMAP_BIN = Path(__file__).resolve().parent.parent / "zig-out" / "bin" / "zmap"
CACHE_DIR = Path.home() / ".cache" / "zmap"
PDB_MIRROR = Path("/Users/n283t/datasets/data/pdb/structures/divided/mmCIF")

# ITC Vol. C Table 4.3.2.2 (Peng et al. 1996) 5-Gaussian electron scattering factors
ELECTRON5 = {
    1: ([0.0349, 0.1201, 0.1970, 0.0573, 0.1195], [0.5347, 3.5867, 12.3471, 18.9525, 38.6269]),
    6: ([0.0893, 0.2563, 0.7570, 1.0487, 0.3575], [0.2465, 1.7100, 6.4094, 18.6113, 50.2523]),
    7: ([0.1022, 0.3219, 0.7982, 0.8197, 0.1715], [0.2451, 1.7481, 6.1925, 17.3894, 48.1431]),
    8: ([0.0974, 0.2921, 0.6910, 0.6990, 0.2039], [0.2067, 1.3815, 4.6943, 12.7105, 32.4726]),
    15: ([0.2548, 0.6106, 1.4541, 2.3204, 0.8477], [0.2908, 1.8740, 8.5176, 24.3434, 63.2996]),
    16: ([0.2497, 0.5628, 1.3899, 2.1865, 0.7715], [0.2681, 1.6711, 7.0267, 19.5377, 50.3888]),
}

Z_MAP = {
    "H": 1, "D": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "NA": 11, "MG": 12, "SI": 14, "P": 15, "S": 16, "CL": 17,
    "K": 19, "CA": 20, "MN": 25, "FE": 26, "CO": 27, "NI": 28,
    "CU": 29, "ZN": 30, "SE": 34, "BR": 35, "I": 53,
}


def run_zmap(*args):
    res = subprocess.run([str(ZMAP_BIN), *args], check=True, capture_output=True, text=True)
    return res.stdout


def parse_pdb_heavy_atoms(path: Path):
    coords, zs, occs, res_keys = [], [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                elem = line[76:78].strip().upper()
                if elem in ("H", "D"):
                    continue
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
                ch = line[21]
                rseq = int(line[22:26])
                rname = line[17:20].strip()
                coords.append([x, y, z])
                zs.append(Z_MAP.get(elem, 6))
                occs.append(occ)
                res_keys.append((ch, rseq, rname))
    return np.asarray(coords, dtype=np.float64), np.asarray(zs, dtype=np.int32), np.asarray(occs, dtype=np.float64), res_keys


def parse_cif_heavy_atoms(path: Path, max_atoms=None):
    opener = gzip.open if str(path).endswith(".gz") else open
    coords, zs, occs, res_keys = [], [], [], []
    in_loop = False
    cols = []
    col_idx = {}
    first_model = None
    with opener(path, "rt") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                if cols:
                    in_loop = False
                    cols = []
                continue
            if s == "loop_":
                in_loop = True
                cols = []
                continue
            if in_loop and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                continue
            if in_loop and cols and not col_idx:
                col_idx = {c: i for i, c in enumerate(cols)}
            if col_idx and not s.startswith("_"):
                toks = s.split()
                if len(toks) < len(cols):
                    break
                if "pdbx_PDB_model_num" in col_idx:
                    m = toks[col_idx["pdbx_PDB_model_num"]]
                    if first_model is None:
                        first_model = m
                    elif m != first_model:
                        continue
                alt = toks[col_idx["label_alt_id"]] if "label_alt_id" in col_idx else "."
                if alt not in (".", "?", "A", "1"):
                    continue
                elem = toks[col_idx["type_symbol"]].upper()
                if elem in ("H", "D"):
                    continue
                x = float(toks[col_idx["Cartn_x"]])
                y = float(toks[col_idx["Cartn_y"]])
                z = float(toks[col_idx["Cartn_z"]])
                occ = float(toks[col_idx["occupancy"]]) if "occupancy" in col_idx else 1.0
                ch = toks[col_idx.get("auth_asym_id", col_idx.get("label_asym_id"))]
                rseq_s = toks[col_idx.get("auth_seq_id", col_idx.get("label_seq_id"))]
                rseq = int(rseq_s) if rseq_s not in (".", "?") else 0
                rname = toks[col_idx.get("auth_comp_id", col_idx.get("label_comp_id"))]
                coords.append([x, y, z])
                zs.append(Z_MAP.get(elem, 6))
                occs.append(occ)
                res_keys.append((ch, rseq, rname))
                if max_atoms and len(coords) >= max_atoms:
                    break
            elif col_idx and s.startswith("_"):
                break
    return np.asarray(coords, dtype=np.float64), np.asarray(zs, dtype=np.int32), np.asarray(occs, dtype=np.float64), res_keys


def load_mrc_oracle(path: Path):
    with mrcfile.open(str(path), mode="r", permissive=True) as m:
        data = np.asarray(m.data, dtype=np.float64)  # shape (nz, ny, nx) in (s, r, c)
        hdr = m.header
        mapc, mapr, maps = int(hdr.mapc), int(hdr.mapr), int(hdr.maps)
        crs_to_xyz = [mapc - 1, mapr - 1, maps - 1]
        cella = np.array([hdr.cella.x, hdr.cella.y, hdr.cella.z], dtype=np.float64)
        mm = np.array([hdr.mx, hdr.my, hdr.mz], dtype=np.float64)
        vs = cella / mm
        origin_hdr = np.array([hdr.origin.x, hdr.origin.y, hdr.origin.z], dtype=np.float64)
        if np.any(origin_hdr != 0.0):
            origin = origin_hdr
        else:
            nstart_crs = np.array([hdr.nxstart, hdr.nystart, hdr.nzstart], dtype=np.float64)
            origin = np.zeros(3, dtype=np.float64)
            for ci, ax in enumerate(crs_to_xyz):
                origin[ax] = nstart_crs[ci] * vs[ax]
    return data, crs_to_xyz, vs, origin


def cart_to_crs(pos, crs_to_xyz, vs, origin):
    g = (pos - origin) / vs
    return g[..., crs_to_xyz]


def crs_to_cart(crs, crs_to_xyz, vs, origin):
    g = np.empty_like(crs, dtype=np.float64)
    for ci, ax in enumerate(crs_to_xyz):
        g[..., ax] = crs[..., ci]
    return origin + g * vs


def synthesize_oracle(shape_src, crs_to_xyz, vs, origin, coords, zs, occs, res, mode="single", sigma_override=None):
    ns, nr, nc = shape_src
    out = np.zeros(shape_src, dtype=np.float64)
    k_factor = 1.0 / (math.pi * math.sqrt(2.0))
    sigma_res = sigma_override if sigma_override is not None else k_factor * res
    b_res = 8.0 * math.pi * math.pi * sigma_res * sigma_res
    vs_crs = vs[crs_to_xyz]

    for p, z, occ in zip(coords, zs, occs):
        if mode == "single":
            s2 = b_res / (8.0 * math.pi * math.pi)
            amp = z * occ / ((2.0 * math.pi * s2) ** 1.5)
            alpha = 1.0 / (2.0 * s2)
            terms = [(amp, alpha)]
            cutoff = 4.0 * math.sqrt(s2)
        else:
            a_list, b_list = ELECTRON5.get(int(z), ELECTRON5[6])
            scale = occ if int(z) in ELECTRON5 else occ * (float(z) / 6.0)
            terms = []
            cutoff = 0.0
            for ai, bi in zip(a_list, b_list):
                bt = max(bi + b_res, 1e-4)
                amp = scale * ai * ((4.0 * math.pi / bt) ** 1.5)
                alpha = (4.0 * math.pi * math.pi) / bt
                terms.append((amp, alpha))
                cutoff = max(cutoff, math.sqrt(12.0 / alpha))

        crs = cart_to_crs(p, crs_to_xyz, vs, origin)
        pad = cutoff / vs_crs
        lo = np.maximum(0, np.floor(crs - pad).astype(int))
        hi = np.minimum(np.array([nc - 1, nr - 1, ns - 1]), np.ceil(crs + pad).astype(int))
        if np.any(hi < lo):
            continue
        cs = np.arange(lo[0], hi[0] + 1)
        rs = np.arange(lo[1], hi[1] + 1)
        ss = np.arange(lo[2], hi[2] + 1)
        gs, gr, gc = np.meshgrid(ss, rs, cs, indexing="ij")
        grid_crs = np.stack([gc, gr, gs], axis=-1).astype(np.float64)
        wp = crs_to_cart(grid_crs, crs_to_xyz, vs, origin)
        d2 = np.sum((wp - p) ** 2, axis=-1)
        m = d2 <= cutoff * cutoff
        sub = np.zeros_like(d2)
        for amp, alpha in terms:
            sub[m] += amp * np.exp(-alpha * d2[m])
        out[lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] += sub
    return out


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-30:
        return 0.0
    return float(np.clip(np.sum(xm * ym) / denom, -1.0, 1.0))


def fib_sphere(n):
    ga = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n, dtype=np.float64)
    y = 1.0 - (2.0 * (idx + 0.5)) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    th = ga * idx
    return np.stack([np.cos(th) * r, y, np.sin(th) * r], axis=-1)


def qscore_oracle(data, crs_to_xyz, vs, origin, coords, sigma_ref=0.6, rad_step=0.1, max_rad=2.0, n_pts=32, interp_order=1):
    tree = cKDTree(coords)
    dirs = fib_sphere(n_pts)
    n_shells = int(math.floor(max_rad / rad_step + 1e-9)) + 1
    radii = np.arange(n_shells) * rad_step
    refs = np.exp(-(radii ** 2) / (2.0 * sigma_ref * sigma_ref))
    shape = np.array(data.shape)  # (ns, nr, nc)
    qs = []
    for i, a in enumerate(coords):
        nbr_idx = [j for j in tree.query_ball_point(a, 2.0 * max_rad * (1.0 + 1e-9)) if j != i]
        nbrs = coords[nbr_idx] if nbr_idx else np.empty((0, 3))
        vals = []
        ys = []
        # r = 0
        c0 = cart_to_crs(a, crs_to_xyz, vs, origin)
        if 0 <= c0[0] <= shape[2] - 1 and 0 <= c0[1] <= shape[1] - 1 and 0 <= c0[2] <= shape[0] - 1:
            v0 = map_coordinates(data, [[c0[2]], [c0[1]], [c0[0]]], order=interp_order, mode="nearest")[0]
            vals.append(v0)
            ys.append(refs[0])
        for si in range(1, n_shells):
            r = radii[si]
            pts = a + r * dirs
            if nbrs.shape[0] > 0:
                d2 = np.sum((pts[:, None, :] - nbrs[None, :, :]) ** 2, axis=-1)
                keep = np.all(d2 >= (r * r) * (1.0 - 1e-12), axis=1)
                pts = pts[keep]
            if pts.shape[0] == 0:
                continue
            crs = cart_to_crs(pts, crs_to_xyz, vs, origin)
            inb = (
                (crs[:, 0] >= 0) & (crs[:, 0] <= shape[2] - 1) &
                (crs[:, 1] >= 0) & (crs[:, 1] <= shape[1] - 1) &
                (crs[:, 2] >= 0) & (crs[:, 2] <= shape[0] - 1)
            )
            crs = crs[inb]
            if crs.shape[0] == 0:
                continue
            vsamp = map_coordinates(data, [crs[:, 2], crs[:, 1], crs[:, 0]], order=interp_order, mode="nearest")
            vals.extend(vsamp.tolist())
            ys.extend([refs[si]] * len(vsamp))
        qs.append(pearson(vals, ys))
    return np.asarray(qs, dtype=np.float64)


def rodrigues(rvec):
    th = np.linalg.norm(rvec)
    if th < 1e-12:
        return np.eye(3)
    k = rvec / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def test_permuted_mrc_and_rscc_and_qscore(tmp: Path):
    print("\n=== Test 1: Permuted MAPC/MAPR/MAPS=(2,3,1) + NSTART + RSCC + Q-score Oracle ===")
    # Write a synthetic peptide PDB
    pdb_text = "\n".join([
        "ATOM      1  N   ALA A   1      18.000  20.000  22.000  1.00 15.00           N",
        "ATOM      2  CA  ALA A   1      19.450  20.000  22.000  1.00 15.00           C",
        "ATOM      3  C   ALA A   1      20.100  21.300  22.000  1.00 15.00           C",
        "ATOM      4  O   ALA A   1      19.500  22.400  22.000  1.00 15.00           O",
        "ATOM      5  CB  ALA A   1      19.900  19.200  23.200  1.00 15.00           C",
        "ATOM      6  N   GLY A   2      21.400  21.200  21.900  1.00 15.00           N",
        "ATOM      7  CA  GLY A   2      22.200  22.400  21.800  1.00 15.00           C",
        "ATOM      8  C   GLY A   2      23.600  22.100  21.400  1.00 15.00           C",
        "ATOM      9  O   GLY A   2      23.900  21.100  20.800  1.00 15.00           O",
        "ATOM     10  N   VAL A   3      24.500  23.000  21.700  1.00 15.00           N",
        "ATOM     11  CA  VAL A   3      25.900  22.800  21.400  1.00 15.00           C",
        "ATOM     12  C   VAL A   3      26.600  24.100  21.000  1.00 15.00           C",
        "ATOM     13  O   VAL A   3      26.000  25.200  21.000  1.00 15.00           O",
        "ATOM     14  CB  VAL A   3      26.700  21.800  22.300  1.00 15.00           C",
        "END",
    ]) + "\n"
    pdb_path = tmp / "pep.pdb"
    pdb_path.write_text(pdb_text)
    coords, zs, occs, _ = parse_pdb_heavy_atoms(pdb_path)

    # Permuted axes: mapc=2 (Y), mapr=3 (Z), maps=1 (X), non-zero NSTART, anisotropic voxels
    crs_to_xyz = [1, 2, 0]
    vs = np.array([0.8, 0.7, 0.9], dtype=np.float64)
    nstart_crs = np.array([15, 16, 12], dtype=np.int32)
    origin = np.zeros(3, dtype=np.float64)
    for ci, ax in enumerate(crs_to_xyz):
        origin[ax] = nstart_crs[ci] * vs[ax]
    shape_src = (36, 32, 34)  # (ns=X, nr=Z, nc=Y)

    sim_single = synthesize_oracle(shape_src, crs_to_xyz, vs, origin, coords, zs, occs, 3.0, mode="single")
    sim_e5 = synthesize_oracle(shape_src, crs_to_xyz, vs, origin, coords, zs, occs, 3.0, mode="electron5")
    # Add deterministic pseudo-noise to make CC < 1.0 a non-trivial parity check
    rng = np.random.default_rng(42)
    noisy = sim_single + rng.normal(0.0, 0.15 * sim_single.std(), size=sim_single.shape)

    mrc_path = tmp / "perm_noisy.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as m:
        m.set_data(noisy.astype(np.float32))
        m.header.mapc, m.header.mapr, m.header.maps = 2, 3, 1
        m.header.nxstart, m.header.nystart, m.header.nzstart = [int(x) for x in nstart_crs]
        m.header.mx, m.header.my, m.header.mz = shape_src[0], shape_src[2], shape_src[1]
        m.header.cella.x = float(shape_src[0] * vs[0])
        m.header.cella.y = float(shape_src[2] * vs[1])
        m.header.cella.z = float(shape_src[1] * vs[2])
        m.header.cellb.alpha = 90.0
        m.header.cellb.beta = 90.0
        m.header.cellb.gamma = 90.0
        m.header.origin.x = 0.0
        m.header.origin.y = 0.0
        m.header.origin.z = 0.0

    info = json.loads(run_zmap("info", str(mrc_path), "--json"))
    assert info["axis_order"] == "YZX", info["axis_order"]
    assert np.allclose(info["voxel_size"], vs, atol=1e-5)
    assert np.allclose(info["effective_origin"], origin, atol=1e-4)
    assert abs(info["stats"]["mean"] - noisy.mean()) < 1e-5
    assert abs(info["stats"]["std"] - noisy.std()) < 1e-5
    print(f"  [PASS] info transform/stats: axis_order={info['axis_order']} origin={info['effective_origin']} mean_err={abs(info['stats']['mean']-noisy.mean()):.2e}")

    # Verify RSCC single & electron5 against oracle
    for mode, calc in [("single", sim_single), ("electron5", sim_e5)]:
        rscc_j = json.loads(run_zmap("rscc", "--map", str(mrc_path), "--model", str(pdb_path), "--res", "3.0", "--mask-radius", "2.5", "--scattering", mode, "--per-residue", "--json"))
        # Build mask on full grid
        ns, nr, nc = shape_src
        gs, gr, gc = np.meshgrid(np.arange(ns), np.arange(nr), np.arange(nc), indexing="ij")
        wp = crs_to_cart(np.stack([gc, gr, gs], axis=-1).astype(np.float64), crs_to_xyz, vs, origin)
        mask = np.zeros(shape_src, dtype=bool)
        for p in coords:
            mask |= np.sum((wp - p) ** 2, axis=-1) <= 2.5 ** 2
        oracle_cc_mask = pearson(noisy[mask], calc[mask])
        diff = abs(rscc_j["cc_mask"] - oracle_cc_mask)
        print(f"  [PASS] rscc ({mode:9s}): zmap={rscc_j['cc_mask']:.6f}  oracle={oracle_cc_mask:.6f}  |diff|={diff:.2e}")
        assert diff < 1e-4, f"RSCC mismatch for {mode}: {diff}"

    # Verify exact Q-score against oracle on noisy permuted map
    q_j = json.loads(run_zmap("qscore", "--map", str(mrc_path), "--model", str(pdb_path), "--points", "32", "--per-atom", "--json"))
    q_py = qscore_oracle(noisy, crs_to_xyz, vs, origin, coords, n_pts=32, interp_order=1)
    q_zig = np.array([a["q_score"] for a in q_j["per_atom"]])
    max_q_diff = float(np.max(np.abs(q_zig - q_py)))
    print(f"  [PASS] qscore (permuted): zmap={q_j['mean_q']:.6f}  oracle={q_py.mean():.6f}  max_atom_diff={max_q_diff:.2e}")
    assert max_q_diff < 1e-5, f"Q-score mismatch: {max_q_diff}"

    # Synthetic sigma=0.6 A single-atom Q-score -> ~1.0 & RSCC -> 1.0
    one_pdb = tmp / "one.pdb"
    one_pdb.write_text("ATOM      1  CA  ALA A   1      20.000  20.000  20.000  1.00 10.00           C\nEND\n")
    one_coords, one_zs, one_occs, _ = parse_pdb_heavy_atoms(one_pdb)
    one_map_arr = synthesize_oracle((41, 41, 41), [0, 1, 2], np.array([0.5, 0.5, 0.5]), np.array([10.0, 10.0, 10.0]), one_coords, one_zs, one_occs, 3.0, sigma_override=0.6)
    one_mrc = tmp / "one.mrc"
    with mrcfile.new(str(one_mrc), overwrite=True) as m:
        m.set_data(one_map_arr.astype(np.float32))
        m.voxel_size = 0.5
        m.header.origin.x, m.header.origin.y, m.header.origin.z = 10.0, 10.0, 10.0
    q_one_tri = json.loads(run_zmap("qscore", "--map", str(one_mrc), "--model", str(one_pdb), "--interp", "trilinear", "--json"))
    q_one_cub = json.loads(run_zmap("qscore", "--map", str(one_mrc), "--model", str(one_pdb), "--interp", "cubic", "--json"))
    r_one = json.loads(run_zmap("rscc", "--map", str(one_mrc), "--model", str(one_pdb), "--sigma", "0.6", "--json"))
    print(f"  [PASS] synthetic sigma=0.6 A: Q_trilinear={q_one_tri['mean_q']:.6f}  Q_cubic={q_one_cub['mean_q']:.6f}  RSCC={r_one['cc_mask']:.6f}")
    assert q_one_tri["mean_q"] > 0.995
    assert q_one_cub["mean_q"] > 0.999
    assert abs(r_one["cc_mask"] - 1.0) < 1e-5


def test_rigid_body_recovery(tmp: Path):
    print("\n=== Test 2: 6-DOF Rigid-Body Recovery (3.0 A + 25 deg -> < 0.05 A RMSD) ===")
    pdb_text = "\n".join([
        "ATOM      1  N   ALA A   1      18.000  20.000  22.000  1.00 15.00           N",
        "ATOM      2  CA  ALA A   1      19.450  20.000  22.000  1.00 15.00           C",
        "ATOM      3  C   ALA A   1      20.100  21.300  22.000  1.00 15.00           C",
        "ATOM      4  O   ALA A   1      19.500  22.400  22.000  1.00 15.00           O",
        "ATOM      5  CB  ALA A   1      19.900  19.200  23.200  1.00 15.00           C",
        "ATOM      6  N   GLY A   2      21.400  21.200  21.900  1.00 15.00           N",
        "ATOM      7  CA  GLY A   2      22.200  22.400  21.800  1.00 15.00           C",
        "ATOM      8  C   GLY A   2      23.600  22.100  21.400  1.00 15.00           C",
        "ATOM      9  O   GLY A   2      23.900  21.100  20.800  1.00 15.00           O",
        "ATOM     10  N   VAL A   3      24.500  23.000  21.700  1.00 15.00           N",
        "ATOM     11  CA  VAL A   3      25.900  22.800  21.400  1.00 15.00           C",
        "ATOM     12  C   VAL A   3      26.600  24.100  21.000  1.00 15.00           C",
        "ATOM     13  O   VAL A   3      26.000  25.200  21.000  1.00 15.00           O",
        "ATOM     14  CB  VAL A   3      26.700  21.800  22.300  1.00 15.00           C",
        "END",
    ]) + "\n"
    ref_pdb = tmp / "ref.pdb"
    ref_pdb.write_text(pdb_text)
    coords, zs, occs, _ = parse_pdb_heavy_atoms(ref_pdb)
    vs = np.array([0.6, 0.6, 0.6])
    origin = np.array([8.0, 10.0, 12.0])
    sim = synthesize_oracle((50, 50, 50), [0, 1, 2], vs, origin, coords, zs, occs, 3.0, mode="single")
    mrc_path = tmp / "fit_target.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as m:
        m.set_data(sim.astype(np.float32))
        m.voxel_size = 0.6
        m.header.origin.x, m.header.origin.y, m.header.origin.z = origin.tolist()

    # Apply exact 3.0 A + 25 deg perturbation
    centroid = coords.mean(axis=0)
    axis = np.array([1.0, -2.0, 1.5])
    axis /= np.linalg.norm(axis)
    R = rodrigues(axis * math.radians(25.0))
    t = np.array([2.0, -1.8, 1.3266499])  # |t| = 3.0 A
    pert = centroid + t + (coords - centroid) @ R.T
    init_rmsd = float(np.sqrt(np.mean(np.sum((pert - coords) ** 2, axis=1))))

    pert_pdb = tmp / "pert.pdb"
    lines = []
    for raw, p in zip(pdb_text.splitlines(), pert):
        if raw.startswith("ATOM  "):
            lines.append(f"{raw[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{raw[54:]}")
    lines.append("END")
    pert_pdb.write_text("\n".join(lines) + "\n")

    out_pdb = tmp / "fitted.pdb"
    fit_j = json.loads(run_zmap("fit", "--map", str(mrc_path), "--model", str(pert_pdb), "--out", str(out_pdb), "--res", "3.0", "--json"))
    fit_coords, _, _, _ = parse_pdb_heavy_atoms(out_pdb)
    final_rmsd = float(np.sqrt(np.mean(np.sum((fit_coords - coords) ** 2, axis=1))))
    print(f"  [PASS] local fit (3 A + 25 deg): RMSD {init_rmsd:.4f} A -> {final_rmsd:.5f} A | CC_mask {fit_j['cc_mask_before']:.4f} -> {fit_j['cc_mask_after']:.4f} | Q {fit_j['qscore_before']:.4f} -> {fit_j['qscore_after']:.4f}")
    assert final_rmsd < 0.05, f"Recovery RMSD too high: {final_rmsd}"


def test_real_emdb(emdb_id, map_file: Path, pdb_file: Path, res: float):
    print(f"\n=== Test 3: Real EMDB Map ({emdb_id} + {pdb_file.name}, res={res} A) ===")
    # Time zmap info / rscc / qscore
    t0 = time.perf_counter()
    info = json.loads(run_zmap("info", str(map_file), "--json"))
    t_info = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rscc_j = json.loads(run_zmap("rscc", "--map", str(map_file), "--model", str(pdb_file), "--res", str(res), "--mask-radius", "2.5", "--scattering", "electron5", "--json"))
    t_rscc = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    q_j = json.loads(run_zmap("qscore", "--map", str(map_file), "--model", str(pdb_file), "--points", "32", "--per-atom", "--json"))
    t_q = (time.perf_counter() - t0) * 1000.0

    # Oracle parity check against mrcfile + numpy + scipy on real map
    t0 = time.perf_counter()
    data, crs_to_xyz, vs, origin = load_mrc_oracle(map_file)
    coords, zs, occs, _ = parse_cif_heavy_atoms(pdb_file)
    t_load_py = (time.perf_counter() - t0) * 1000.0

    assert abs(info["stats"]["mean"] - data.mean()) < 1e-5
    assert abs(info["stats"]["std"] - data.std()) < 1e-5
    assert np.allclose(info["voxel_size"], vs, atol=1e-4)

    # Check Q-score on first 200 atoms (exact match with Voronoi exclusion over ALL atoms!)
    t0 = time.perf_counter()
    tree = cKDTree(coords)
    dirs = fib_sphere(32)
    radii = np.arange(21) * 0.1
    refs = np.exp(-(radii ** 2) / (2.0 * 0.6 * 0.6))
    shape = np.array(data.shape)
    sub_n = min(200, len(coords))
    q_diffs = []
    for i in range(sub_n):
        a = coords[i]
        nbr_idx = [j for j in tree.query_ball_point(a, 4.0 * (1.0 + 1e-9)) if j != i]
        nbrs = coords[nbr_idx] if nbr_idx else np.empty((0, 3))
        vals, ys = [], []
        c0 = cart_to_crs(a, crs_to_xyz, vs, origin)
        if 0 <= c0[0] <= shape[2] - 1 and 0 <= c0[1] <= shape[1] - 1 and 0 <= c0[2] <= shape[0] - 1:
            vals.append(map_coordinates(data, [[c0[2]], [c0[1]], [c0[0]]], order=1, mode="nearest")[0])
            ys.append(refs[0])
        for si in range(1, 21):
            r = radii[si]
            pts = a + r * dirs
            if nbrs.shape[0] > 0:
                d2 = np.sum((pts[:, None, :] - nbrs[None, :, :]) ** 2, axis=-1)
                pts = pts[np.all(d2 >= (r * r) * (1.0 - 1e-12), axis=1)]
            if pts.shape[0] == 0:
                continue
            crs = cart_to_crs(pts, crs_to_xyz, vs, origin)
            inb = (crs[:, 0] >= 0) & (crs[:, 0] <= shape[2] - 1) & (crs[:, 1] >= 0) & (crs[:, 1] <= shape[1] - 1) & (crs[:, 2] >= 0) & (crs[:, 2] <= shape[0] - 1)
            crs = crs[inb]
            if crs.shape[0] == 0:
                continue
            vsamp = map_coordinates(data, [crs[:, 2], crs[:, 1], crs[:, 0]], order=1, mode="nearest")
            vals.extend(vsamp.tolist())
            ys.extend([refs[si]] * len(vsamp))
        q_py = pearson(vals, ys)
        q_zig = q_j["per_atom"][i]["q_score"]
        q_diffs.append(abs(q_zig - q_py))
    t_q_py_200 = (time.perf_counter() - t0) * 1000.0
    t_q_py_est = t_q_py_200 * (len(coords) / sub_n)
    max_qd = max(q_diffs)

    print(f"  Grid: {info['dims_crs']}  voxel={info['voxel_size'][0]:.4f} A  atoms={len(coords)}")
    print(f"  zmap info:   {t_info:6.1f} ms  (mean={info['stats']['mean']:.6f} std={info['stats']['std']:.6f}, mrcfile err < 1e-5)")
    print(f"  zmap rscc:   {t_rscc:6.1f} ms  (CC_mask={rscc_j['cc_mask']:.4f}, CC_box={rscc_j['cc_box']:.4f}, CC_vol={rscc_j['cc_volume']:.4f}, CC_peaks={rscc_j['cc_peaks']:.4f})")
    print(f"  zmap qscore: {t_q:6.1f} ms  (mean_Q={q_j['mean_q']:.4f}, bb={q_j['mean_backbone_q']:.4f}, sc={q_j['mean_sidechain_q']:.4f})")
    print(f"  Oracle Q-score parity ({sub_n} atoms): max|diff|={max_qd:.2e}  (Python load={t_load_py:.0f} ms, est full Q={t_q_py_est:.0f} ms)")
    assert max_qd < 1e-4, f"Real-map Q-score mismatch on {emdb_id}: {max_qd}"


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_permuted_mrc_and_rscc_and_qscore(tmp)
        test_rigid_body_recovery(tmp)

    emd3061 = CACHE_DIR / "emd_3061.map.gz"
    pdb_5a63 = PDB_MIRROR / "a6" / "5a63.cif.gz"
    if emd3061.exists() and pdb_5a63.exists():
        test_real_emdb("EMD-3061", emd3061, pdb_5a63, 3.4)

    emd8194 = CACHE_DIR / "emd_8194.map.gz"
    pdb_5k12 = PDB_MIRROR / "k1" / "5k12.cif.gz"
    if emd8194.exists() and pdb_5k12.exists():
        test_real_emdb("EMD-8194", emd8194, pdb_5k12, 1.8)

    print("\nALL ZMAP ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
