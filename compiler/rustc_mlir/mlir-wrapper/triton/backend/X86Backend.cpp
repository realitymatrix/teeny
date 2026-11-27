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

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "X86Backend.h"

#include <cstdlib>

namespace mlir {
namespace triton {

X86Backend::X86Backend(std::string target, X86CompileOptions options)
    : CpuBackend(target, options.debug),
      m_target_triple(options.target_triple ? options.target_triple : ""),
      m_cpu(options.cpu ? options.cpu : ""),
      m_features(options.features ? options.features : "") {}

X86Backend::~X86Backend() {}

llvm::Triple X86Backend::targetTriple() const {
  return llvm::Triple(llvm::Triple::normalize(
      m_target_triple.empty() ? "x86_64-unknown-linux-gnu" : m_target_triple));
}

std::string X86Backend::getTargetArch() const {
  return targetTriple().getArchName().str();
}

std::string X86Backend::llvmCpu() const {
  if (m_cpu.empty()) {
    return "x86-64-v3";
  }
  if (m_cpu == "native") {
    return llvm::sys::getHostCPUName().str();
  }
  return m_cpu;
}

std::string X86Backend::llvmFeatures() const {
  // rustc passes the target spec's features plus -C target-feature (see
  // resolve_x86 in rustc_codegen_llvm/src/mlir/target.rs). With `native`, add
  // whatever the host reports so CpuBackend's pass selection sees it too.
  std::string features = m_features;
  if (m_cpu == "native") {
    for (const auto &f : llvm::sys::getHostCPUFeatures()) {
      if (f.second) {
        if (!features.empty())
          features += ",";
        features += "+" + f.first().str();
      }
    }
  }
  return features;
}

std::set<std::string> X86Backend::getTargetFeatures() const {
  const std::string featureString = llvmFeatures();
  llvm::SmallVector<llvm::StringRef, 16> parts;
  llvm::StringRef(featureString).split(parts, ',', /*MaxSplit=*/-1,
                                       /*KeepEmpty=*/false);
  std::set<std::string> features;
  for (llvm::StringRef part : parts) {
    part = part.trim();
    if (part.consume_front("+")) {
      features.insert(part.str());
    }
  }
  // The cpu name implies features the string may not list (x86-64-v3 implies
  // AVX2/FMA/F16C); CpuBackend picks passes from this set, so include them.
  const std::string cpu = llvmCpu();
  if (cpu == "x86-64-v3" || cpu == "x86-64-v4") {
    for (const char *f : {"sse", "sse2", "sse4.1", "sse4.2", "avx", "avx2",
                          "fma", "f16c", "bmi", "bmi2"})
      features.insert(f);
  }
  if (cpu == "x86-64-v4") {
    for (const char *f : {"avx512f", "avx512bw", "avx512dq", "avx512vl"})
      features.insert(f);
  }
  return features;
}

bool X86Backend::useVecLib(const std::set<std::string> &) const {
  return false;
}

std::unique_ptr<llvm::TargetMachine> X86Backend::createTargetMachine() {
  initializeLLVMTargets();

  llvm::Triple triple = targetTriple();
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, targetError);
  if (!target) {
    llvm::errs() << "X86Backend: " << targetError << "\n";
    return nullptr;
  }

  // PIC: makeBIN links the object into a shared library. O3 codegen: these
  // are hot loops and compile time is cached per kernel.
  llvm::TargetOptions opts;
  // Fuse a multiply feeding an add into one FMA, as GPU backends do by default.
  // It rounds once instead of twice. TEENYC_X86_NO_FMA=1 keeps them separate.
  if (!std::getenv("TEENYC_X86_NO_FMA")) {
    opts.AllowFPOpFusion = llvm::FPOpFusion::Fast;
  }
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, llvmCpu(), llvmFeatures(), opts, llvm::Reloc::PIC_, std::nullopt,
      llvm::CodeGenOptLevel::Aggressive));
  if (!tm) {
    llvm::errs() << "X86Backend: failed to create target machine for "
                 << triple.getTriple() << " (cpu=" << llvmCpu() << ")\n";
  }
  return tm;
}

std::unique_ptr<llvm::Module>
X86Backend::parseStoredLLVMIR(llvm::LLVMContext &context) {
  auto buf = llvm::MemoryBuffer::getMemBuffer(m_llvmir, "<x86-llvm-ir>");
  llvm::SMDiagnostic err;
  auto mod = llvm::parseIR(buf->getMemBufferRef(), err, context);
  if (!mod) {
    err.print("X86Backend", llvm::errs());
  }
  return mod;
}

LogicalResult X86Backend::emit(llvm::CodeGenFileType type, std::string &out) {
  auto tm = createTargetMachine();
  if (!tm) {
    return failure();
  }
  llvm::LLVMContext llvmContext;
  auto mod = parseStoredLLVMIR(llvmContext);
  if (!mod) {
    return failure();
  }
  llvm::SmallVector<char, 0> buf;
  {
    llvm::raw_svector_ostream os(buf);
    llvm::legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr, type)) {
      llvm::errs() << "X86Backend: target cannot emit this file type\n";
      return failure();
    }
    pm.run(*mod);
  }
  out.assign(buf.data(), buf.size());
  return success();
}

LogicalResult X86Backend::makeASM(MLIRContext &context, ModuleOp module) {
  return emit(llvm::CodeGenFileType::AssemblyFile, m_asm);
}

LogicalResult X86Backend::makeBIN(MLIRContext &context, ModuleOp module) {
  // Codegen straight to an object (no reassembly as on RISC-V, where the MC
  // layer needed the RVV subtarget), then link a shared library.
  std::string obj;
  if (failed(emit(llvm::CodeGenFileType::ObjectFile, obj))) {
    return failure();
  }

  llvm::SmallString<128> objPath, soPath;
  if (auto ec = llvm::sys::fs::createTemporaryFile("x86_kernel", "o", objPath)) {
    llvm::errs() << "X86Backend: failed to create temp object file: "
                 << ec.message() << "\n";
    return failure();
  }
  if (auto ec = llvm::sys::fs::createTemporaryFile("x86_kernel", "so", soPath)) {
    llvm::errs() << "X86Backend: failed to create temp shared object file: "
                 << ec.message() << "\n";
    llvm::sys::fs::remove(objPath);
    return failure();
  }
  auto removeTemps = llvm::make_scope_exit([&] {
    llvm::sys::fs::remove(objPath);
    llvm::sys::fs::remove(soPath);
  });
  {
    std::error_code ec;
    llvm::raw_fd_ostream objFile(objPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "X86Backend: failed to write temp object file: "
                   << ec.message() << "\n";
      return failure();
    }
    objFile << obj;
  }

  std::string lldPath = findLld();
  if (lldPath.empty()) {
    llvm::errs() << "X86Backend: could not find `ld.lld` to link the kernel "
                    "(set $TEENYC_LLD_PATH, or put ld.lld on PATH)\n";
    return failure();
  }
  llvm::SmallVector<llvm::StringRef, 8> args = {
      lldPath, "-shared", "-m", "elf_x86_64", "-o", soPath, objPath};
  std::string errMsg;
  int rc = llvm::sys::ExecuteAndWait(lldPath, args, std::nullopt, {}, 0, 0,
                                     &errMsg);
  if (rc != 0) {
    llvm::errs() << "X86Backend: ld.lld failed (exit " << rc << "): " << errMsg
                 << "\n";
    return failure();
  }
  auto soBuf = llvm::MemoryBuffer::getFile(soPath);
  if (!soBuf) {
    llvm::errs() << "X86Backend: failed to read linked shared library: "
                 << soBuf.getError().message() << "\n";
    return failure();
  }
  m_bin.assign((*soBuf)->getBufferStart(), (*soBuf)->getBufferEnd());
  return success();
}

/// `$TEENYC_LLD_PATH`, else the toolchain's bundled
/// `lib/rustlib/<host>/bin/gcc-ld/ld.lld` (see RiscvBackend's findToolchainLld
/// for why that path), else `ld.lld` on PATH.
std::string X86Backend::findLld() {
  if (const char *p = std::getenv("TEENYC_LLD_PATH")) {
    if (llvm::sys::fs::exists(p))
      return p;
  }
  std::string exePath = llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&X86Backend::findLld));
  if (!exePath.empty()) {
    llvm::SmallString<256> dir(exePath);
    llvm::sys::path::remove_filename(dir);
    llvm::sys::path::remove_filename(dir);
    llvm::sys::path::append(dir, "lib", "rustlib");
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      llvm::SmallString<256> c(it->path());
      llvm::sys::path::append(c, "bin", "gcc-ld", "ld.lld");
      if (llvm::sys::fs::exists(c))
        return std::string(c);
    }
  }
  if (auto found = llvm::sys::findProgramByName("ld.lld"))
    return *found;
  return {};
}

} // namespace triton
} // namespace mlir
