use crate::spec::{
    Arch, Cc, LinkerFlavor, Lld, PanicStrategy, RelocModel, Target, TargetMetadata, TargetOptions,
};

/// Special-purpose target for compiling x86-64 CPU kernels through the `mlir`
/// codegen backend's Triton/TritonCPU path (see `rustc_codegen_llvm::mlir`),
/// the x86 counterpart of `riscv64-generic`.
///
/// A separate triple rather than `x86_64-unknown-linux-gnu` with a different
/// `default_codegen_backend`, which would redirect every ordinary host build
/// into this backend. Kernels are linked into ELF shared libraries that the
/// teenygrad x86 driver dlopens in a Linux process.
///
/// `-C target-cpu` is a real LLVM cpu name. The default, `x86-64-v3`, is
/// AVX2 + FMA + F16C: every x86 laptop/desktop core since Haswell/Zen 1.
pub(crate) fn target() -> Target {
    Target {
        data_layout:
            "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
                .into(),
        metadata: TargetMetadata {
            description: Some(
                "x86-64 CPU kernels via the `mlir` codegen backend's Triton/TritonCPU path".into(),
            ),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
        },
        llvm_target: "x86_64-unknown-linux-gnu".into(),
        pointer_width: 64,
        arch: Arch::X86_64,

        options: TargetOptions {
            linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
            linker: Some("rust-lld".into()),
            cpu: "x86-64-v3".into(),
            max_atomic_width: Some(64),
            panic_strategy: PanicStrategy::Abort,
            relocation_model: RelocModel::Pic,
            emit_debug_gdb_scripts: false,
            eh_frame_header: false,
            default_codegen_backend: Some("mlir".into()),
            ..Default::default()
        },
    }
}
