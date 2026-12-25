const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const version = "0.1.0";
    const options = b.addOptions();
    options.addOption([]const u8, "version", version);

    const commons = b.dependency("zbiokit_commons", .{
        .target = target,
        .optimize = optimize,
    });
    const commons_mod = commons.module("zbiokit_commons");

    const lib_mod = b.addModule("zmap", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zbiokit_commons", .module = commons_mod },
        },
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zmap", .module = lib_mod },
            .{ .name = "build_options", .module = options.createModule() },
            .{ .name = "zbiokit_commons", .module = commons_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "zmap",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run zmap CLI");
    run_step.dependOn(&run_cmd.step);

    const lib_tests = b.addTest(.{ .root_module = lib_mod });
    const exe_tests = b.addTest(.{ .root_module = exe_mod });
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    test_step.dependOn(&b.addRunArtifact(exe_tests).step);
}
