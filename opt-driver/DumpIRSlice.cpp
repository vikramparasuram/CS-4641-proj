// DumpIRSlice.cpp
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include <limits>
#include <optional>
#include <string>

using namespace llvm;

static cl::opt<uint64_t> BBGlobalID(
  "bb-id", cl::init(std::numeric_limits<uint64_t>::max()),
  cl::desc("Select basic block by !bb.global (written by 'assign-bbid').")
);

static cl::opt<uint64_t> RowIdxStart(
  "row-idx-start", cl::init(0),
  cl::desc("Start (inclusive) of DebugLoc line window.")
);

static cl::opt<uint64_t> RowIdxEnd(
  "row-idx-end", cl::init(UINT64_MAX),
  cl::desc("End (inclusive) of DebugLoc line window.")
);

static cl::opt<std::string> SliceOutPath(
  "slice-out", cl::init(""),
  cl::desc("If set, write IR slice to this path. Otherwise print to stdout with markers.")
);

// --- helpers ---
static std::optional<uint64_t> getBBGlobalIDFromMD(const BasicBlock &BB) {
  if (const Instruction *T = BB.getTerminator()) {
    if (MDNode *N = T->getMetadata("bb.global")) {
      if (auto *CM = dyn_cast<ConstantAsMetadata>(N->getOperand(0))) {
        if (auto *CI = dyn_cast<ConstantInt>(CM->getValue()))
          return CI->getZExtValue();
      }
    }
  }
  return std::nullopt;
}

int getInstrIndexInBB(const Instruction &I) {
    const BasicBlock *BB = I.getParent();
    int idx = 0;
    for (const Instruction &Inst : *BB) {
        if (&Inst == &I)
            return idx;
        idx++;
    }
    return -1;
}


static bool shouldContinue(const Instruction &I) {
  if (BBGlobalID == std::numeric_limits<uint64_t>::max()) {
    return false;
  }

  int instrInd = getInstrIndexInBB(I);

  const BasicBlock *Parent = I.getParent();

  if (RowIdxStart > 0 && RowIdxEnd > Parent->size()) { // If we have already called our fixed-sized window on this part of the IR once, and it exceeds the total length of our IR, exit our program (templates would be redundant)
    exit(64); // exit with code to let python caller we are out of bounds
  }

  if (getBBGlobalIDFromMD(*Parent) != BBGlobalID)
    return true;

  if (instrInd < RowIdxStart) {
    return true;
  }

  if (instrInd >= RowIdxEnd) {
    return true;
  }
  return false;
}

static void dumpIRSliceForBB(const BasicBlock &BB,
                             uint64_t StartL, uint64_t EndL,
                             raw_ostream &OS) {
  // Header (comment, for context)
  const Function *F = BB.getParent();
  std::string BBName = BB.hasName() ? BB.getName().str() : "(unnamed)";
  if (auto gid = getBBGlobalIDFromMD(BB))
    // OS << "; !bb.global = " << *gid << "\n";

  // Just print the selected instructions in canonical form.
  for (const Instruction &I : BB) {
    if (shouldContinue(I))
      continue;
    // Include the source line as a comment for clarity.
    I.print(OS);
    OS << "\n";
  }
}

// --- pass ---
namespace {
struct DumpIRSlicePass : public PassInfoMixin<DumpIRSlicePass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (BBGlobalID == std::numeric_limits<uint64_t>::max()) {
      errs() << "dump-ir-slice: require -bb-id to select a block\n";
      return PreservedAnalyses::all();
    }

    const BasicBlock *Target = nullptr;
    for (const Function &F : M) {
      if (F.isDeclaration()) continue;
      for (const BasicBlock &BB : F) {
        auto gid = getBBGlobalIDFromMD(BB);
        if (gid && *gid == BBGlobalID) {
          Target = &BB;
          break;
        }
      }
      if (Target) break;
    }

    if (!Target) {
      errs() << "dump-ir-slice: no basic block with !bb.global == "
             << BBGlobalID << "\n";
      // non-fatal: nothing dumped
      return PreservedAnalyses::all();
    }

    if (!SliceOutPath.empty()) {
      std::error_code EC;
      ToolOutputFile Out(SliceOutPath, EC, sys::fs::OF_Text);
      if (EC) {
        errs() << "dump-ir-slice: cannot open " << SliceOutPath
               << " : " << EC.message() << "\n";
        return PreservedAnalyses::all();
      }
      dumpIRSliceForBB(*Target, RowIdxStart, RowIdxEnd, Out.os());
      Out.keep();
    } else {
      dumpIRSliceForBB(*Target, RowIdxStart, RowIdxEnd, outs());
    }

    // Read-only pass
    return PreservedAnalyses::all();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "dump-ir-slice", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "dump-ir-slice") {
                    MPM.addPass(DumpIRSlicePass());
                    return true;
                  }
                  return false;
                });
          }};
}
