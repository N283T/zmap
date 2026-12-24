//! Atomic scattering factor models for real-space density synthesis.
//!
//! Supports:
//! 1. **Single-Gaussian (`single`)**: standard cryo-EM / Chimera `molmap` approximation
//!    `rho(r) = Z * occ * (2*pi*sigma^2)^(-3/2) * exp(-r^2 / (2*sigma^2))`
//!    where `sigma = sqrt((k * res)^2 + B / (8*pi^2))` and `k = 1 / (pi * sqrt(2)) ≈ 0.225079`.
//! 2. **5-Gaussian electron scattering (`electron5`)**: exact analytical real-space
//!    Fourier transform of International Tables for Crystallography Vol. C (2011)
//!    Table 4.3.2.2 (Peng et al. 1996, same table as CCP4 `atomsf_electron.lib` / cctbx / gemmi):
//!    `rho(r) = occ * sum_{i=1..5} a_i * (4*pi / (b_i + B_tot))^(3/2) * exp(-4*pi^2 * r^2 / (b_i + B_tot))`
//!    where `B_tot = B_atom + B_res` and `B_res = 8 * pi^2 * (k * res)^2 = 4 * res^2` (when `use_res_blur`).

const std = @import("std");

pub const ScatteringModel = enum {
    single,
    electron5,
};

pub const Gaussian5 = struct {
    a: [5]f64,
    b: [5]f64,
};

/// Default resolution-to-sigma scale factor: `1 / (pi * sqrt(2))` (Chimera `molmap` convention).
pub const default_res_sigma_factor: f64 = 1.0 / (std.math.pi * @sqrt(2.0));

/// Look up ITC Vol. C Table 4.3.2.2 (Peng et al. 1996) 5-Gaussian neutral-atom
/// electron scattering factors for common biomolecular elements.
/// Returns `null` for elements not in the compact table (caller can fall back to scaled C).
pub fn electron5Coeffs(z: u8) ?Gaussian5 {
    return switch (z) {
        1 => .{ .a = .{ 0.0349, 0.1201, 0.1970, 0.0573, 0.1195 }, .b = .{ 0.5347, 3.5867, 12.3471, 18.9525, 38.6269 } }, // H
        5 => .{ .a = .{ 0.0909, 0.2551, 0.7738, 1.2136, 0.4606 }, .b = .{ 0.2995, 2.1155, 8.3816, 24.1292, 63.1314 } }, // B
        6 => .{ .a = .{ 0.0893, 0.2563, 0.7570, 1.0487, 0.3575 }, .b = .{ 0.2465, 1.7100, 6.4094, 18.6113, 50.2523 } }, // C
        7 => .{ .a = .{ 0.1022, 0.3219, 0.7982, 0.8197, 0.1715 }, .b = .{ 0.2451, 1.7481, 6.1925, 17.3894, 48.1431 } }, // N
        8 => .{ .a = .{ 0.0974, 0.2921, 0.6910, 0.6990, 0.2039 }, .b = .{ 0.2067, 1.3815, 4.6943, 12.7105, 32.4726 } }, // O
        9 => .{ .a = .{ 0.1083, 0.3175, 0.6487, 0.5846, 0.1421 }, .b = .{ 0.2057, 1.3439, 4.2788, 11.3932, 28.7881 } }, // F
        11 => .{ .a = .{ 0.2142, 0.6853, 0.7692, 1.6589, 1.4482 }, .b = .{ 0.3334, 2.3446, 10.0830, 48.3037, 138.2700 } }, // Na
        12 => .{ .a = .{ 0.2314, 0.6866, 0.9677, 2.1882, 1.1339 }, .b = .{ 0.3278, 2.2720, 10.9241, 39.2898, 101.9748 } }, // Mg
        14 => .{ .a = .{ 0.2519, 0.6372, 1.3795, 2.5082, 1.0500 }, .b = .{ 0.3075, 2.0174, 9.6746, 29.3744, 80.4732 } }, // Si
        15 => .{ .a = .{ 0.2548, 0.6106, 1.4541, 2.3204, 0.8477 }, .b = .{ 0.2908, 1.8740, 8.5176, 24.3434, 63.2996 } }, // P
        16 => .{ .a = .{ 0.2497, 0.5628, 1.3899, 2.1865, 0.7715 }, .b = .{ 0.2681, 1.6711, 7.0267, 19.5377, 50.3888 } }, // S
        17 => .{ .a = .{ 0.2443, 0.5397, 1.3919, 2.0197, 0.6621 }, .b = .{ 0.2468, 1.5242, 6.1537, 16.6687, 42.3086 } }, // Cl
        19 => .{ .a = .{ 0.4115, 1.4031, 2.2784, 2.6742, 2.2162 }, .b = .{ 0.3703, 3.3874, 13.1029, 68.9592, 194.4329 } }, // K
        20 => .{ .a = .{ 0.4054, 1.3880, 2.1602, 3.7532, 2.2063 }, .b = .{ 0.3499, 3.0991, 11.9608, 53.9353, 142.3892 } }, // Ca
        25 => .{ .a = .{ 0.3796, 1.2094, 1.7815, 2.5420, 1.5937 }, .b = .{ 0.2699, 2.0455, 7.4726, 31.0604, 91.5622 } }, // Mn
        26 => .{ .a = .{ 0.3946, 1.2725, 1.7031, 2.3140, 1.4795 }, .b = .{ 0.2717, 2.0443, 7.6007, 29.9714, 86.2265 } }, // Fe
        27 => .{ .a = .{ 0.4118, 1.3161, 1.6493, 2.1930, 1.2830 }, .b = .{ 0.2742, 2.0372, 7.7205, 29.9680, 84.9383 } }, // Co
        28 => .{ .a = .{ 0.3860, 1.1765, 1.5451, 2.0730, 1.3814 }, .b = .{ 0.2478, 1.7660, 6.3107, 25.2204, 74.3146 } }, // Ni
        29 => .{ .a = .{ 0.4314, 1.3208, 1.5236, 1.4671, 0.8562 }, .b = .{ 0.2694, 1.9223, 7.3474, 28.9892, 90.6246 } }, // Cu
        30 => .{ .a = .{ 0.4288, 1.2646, 1.4472, 1.8294, 1.0934 }, .b = .{ 0.2593, 1.7998, 6.7500, 25.5860, 73.5284 } }, // Zn
        34 => .{ .a = .{ 0.4477, 1.1678, 1.5843, 2.8087, 1.1956 }, .b = .{ 0.2405, 1.5442, 6.3231, 19.4610, 52.0233 } }, // Se
        35 => .{ .a = .{ 0.4798, 1.1948, 1.8695, 2.6953, 0.8203 }, .b = .{ 0.2504, 1.5963, 6.9653, 19.8492, 50.3233 } }, // Br
        53 => .{ .a = .{ 0.7047, 1.9484, 2.5940, 4.1526, 1.5057 }, .b = .{ 0.2455, 1.8638, 6.7639, 21.8007, 56.4395 } }, // I
        else => null,
    };
}

/// Precomputed real-space Gaussian term `amp * exp(-alpha * r^2)`.
pub const Term = struct {
    amp: f64,
    alpha: f64,
};

pub const AtomKernel = struct {
    terms: [5]Term,
    n_terms: u8,
    cutoff_sq: f64,
};

/// Build the real-space radial density kernel for one atom.
/// - `b_factor`: atomic isotropic B-factor (only used when `use_b_factor == true`).
/// - `sigma_res`: resolution Gaussian sigma (`k * res`). If `null`, uses `default_res_sigma_factor * res`.
pub fn buildAtomKernel(
    z: u8,
    occupancy: f64,
    b_factor: f64,
    resolution: f64,
    mode: ScatteringModel,
    use_b_factor: bool,
    sigma_override: ?f64,
) AtomKernel {
    const sigma_res = sigma_override orelse (default_res_sigma_factor * resolution);
    const b_res = 8.0 * std.math.pi * std.math.pi * sigma_res * sigma_res;
    const b_atom = if (use_b_factor and b_factor > 0.0) b_factor else 0.0;
    const b_tot = @max(b_res + b_atom, 1e-4);

    switch (mode) {
        .single => {
            const sigma_sq = b_tot / (8.0 * std.math.pi * std.math.pi);
            const norm = 1.0 / std.math.pow(f64, 2.0 * std.math.pi * sigma_sq, 1.5);
            const amp = @as(f64, @floatFromInt(z)) * occupancy * norm;
            const alpha = 1.0 / (2.0 * sigma_sq);
            const cutoff = 4.0 * @sqrt(sigma_sq);
            var terms: [5]Term = undefined;
            terms[0] = .{ .amp = amp, .alpha = alpha };
            return .{ .terms = terms, .n_terms = 1, .cutoff_sq = cutoff * cutoff };
        },
        .electron5 => {
            const base = electron5Coeffs(z) orelse electron5Coeffs(6).?;
            const scale: f64 = if (electron5Coeffs(z) != null)
                occupancy
            else
                occupancy * (@as(f64, @floatFromInt(z)) / 6.0);
            const four_pi = 4.0 * std.math.pi;
            const four_pi_sq = four_pi * std.math.pi; // 4 * pi^2
            var terms: [5]Term = undefined;
            var max_cutoff_sq: f64 = 0.0;
            for (0..5) |i| {
                const bi = @max(base.b[i] + b_tot, 1e-4);
                const amp = scale * base.a[i] * std.math.pow(f64, four_pi / bi, 1.5);
                const alpha = four_pi_sq / bi;
                terms[i] = .{ .amp = amp, .alpha = alpha };
                // Truncate where exp(-alpha * r^2) = exp(-12) ≈ 6.1e-6.
                const cut_sq = 12.0 / alpha;
                if (cut_sq > max_cutoff_sq) max_cutoff_sq = cut_sq;
            }
            return .{ .terms = terms, .n_terms = 5, .cutoff_sq = max_cutoff_sq };
        },
    }
}

pub inline fn evalKernel(k: *const AtomKernel, r_sq: f64) f64 {
    if (r_sq > k.cutoff_sq) return 0.0;
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i < k.n_terms) : (i += 1) {
        sum += k.terms[i].amp * @exp(-k.terms[i].alpha * r_sq);
    }
    return sum;
}

test "electron5 integral equals f(0) and single Gaussian integrates to Z" {
    const k_s = buildAtomKernel(6, 1.0, 0.0, 3.0, .single, false, null);
    // Analytic 3D integral of amp * exp(-alpha * r^2) is amp * (pi / alpha)^(3/2) == Z.
    const int_s = k_s.terms[0].amp * std.math.pow(f64, std.math.pi / k_s.terms[0].alpha, 1.5);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), int_s, 1e-9);

    const k_e = buildAtomKernel(6, 1.0, 0.0, 2.5, .electron5, false, null);
    var sum_a: f64 = 0.0;
    var int_e: f64 = 0.0;
    const c_ref = electron5Coeffs(6).?;
    for (0..5) |i| {
        sum_a += c_ref.a[i];
        int_e += k_e.terms[i].amp * std.math.pow(f64, std.math.pi / k_e.terms[i].alpha, 1.5);
    }
    try std.testing.expectApproxEqAbs(sum_a, int_e, 1e-9);
}
