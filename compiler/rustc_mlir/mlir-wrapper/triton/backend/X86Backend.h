/*
 * Copyright (c) 2026 Teenygrad.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TRITON_X86_BACKEND_H
#define TRITON_X86_BACKEND_H

#include <memory>
#include <set>
#include <string>

#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "CpuBackend.h"

namespace mlir {
namespace triton {

/// FFI-safe compilation options for the x86-64 backend. Same shape as
/// RiscvCompileOptions; mirrored by `X86CompileOptions` in rustc_mlir's ffi.rs.
struct X86CompileOptions {
  const char *target_triple; /// LLVM triple, NULL = "x86_64-unknown-linux-gnu"
  const char *cpu;           /// LLVM cpu name, NULL = "x86-64-v3"
  const char *features;      /// LLVM target features, e.g. "+avx2,+fma"
  bool debug;
};

/// x86-64 backend. CpuBackend lowers Triton IR through TritonCPU IR to LLVM IR
/// (it already selects x86 vector lowerings, AVX-512 and AMX paths from the
/// feature set); this class emits an ELF object for the host-compatible x86-64
/// target and links it into a shared library with `ld.lld`, so the
/// teenygrad x86 driver can dlopen it exactly like the RISC-V one.
///
/// Unlike RISC-V, `-C target-cpu` here is a real LLVM cpu name
/// (`x86-64-v3`, `alderlake`, `native`, ...) and is passed straight through.
class X86Backend : public CpuBackend {
public:
  X86Backend(std::string target, X86CompileOptions options);

  virtual ~X86Backend();

  virtual LogicalResult makeASM(MLIRContext &context, ModuleOp module) override;

  virtual LogicalResult makeBIN(MLIRContext &context, ModuleOp module) override;

protected:
  virtual std::string getTargetArch() const override;

  virtual std::set<std::string> getTargetFeatures() const override;

  /// Vector math goes to libm for now: kernels resolve `expf` and friends
  /// from the process (the driver loads libm globally), as on RISC-V without
  /// SLEEF. A host SLEEF build can replace this later.
  virtual bool useVecLib(const std::set<std::string> &features) const override;

  virtual std::unique_ptr<llvm::TargetMachine> createTargetMachine() override;

private:
  llvm::Triple targetTriple() const;
  std::string llvmCpu() const;
  std::string llvmFeatures() const;
  std::unique_ptr<llvm::Module> parseStoredLLVMIR(llvm::LLVMContext &context);
  LogicalResult emit(llvm::CodeGenFileType type, std::string &out);
  static std::string findLld();

  std::string m_target_triple;
  std::string m_cpu;
  std::string m_features;
};

} // namespace triton
} // namespace mlir

#endif /*! TRITON_X86_BACKEND_H */
