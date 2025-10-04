// AssignBBID.cpp
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace {

struct AssignBBIDPass : public PassInfoMixin<AssignBBIDPass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &Ctx = M.getContext();

    uint64_t GlobalCounter = 0;
    for (Function &F : M) {
      if (F.isDeclaration()) continue;

      uint64_t FuncIdx = 0;
      for (BasicBlock &BB : F) {
        Instruction *T = BB.getTerminator();        // always exists
        if (!T) continue;

        // Build IDs
        std::string StrID = (F.getName() + ":" + Twine(FuncIdx)).str();
        auto *Str = MDString::get(Ctx, StrID);

        auto *GlobalI64 = ConstantAsMetadata::get(
            ConstantInt::get(Type::getInt64Ty(Ctx), GlobalCounter));
        auto *FuncI64 = ConstantAsMetadata::get(
            ConstantInt::get(Type::getInt64Ty(Ctx), FuncIdx));

        // Attach as metadata to the terminator
        T->setMetadata("bb.id", MDNode::get(Ctx, Str));
        T->setMetadata("bb.global", MDNode::get(Ctx, GlobalI64));
        T->setMetadata("bb.funcidx", MDNode::get(Ctx, FuncI64));

        ++GlobalCounter;
        ++FuncIdx;
      }
    }
    // We mutate the IR (metadata), so don’t claim everything preserved.
    return PreservedAnalyses::none();
  }
};

} // namespace

// Plugin plumbing (new PM)
extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {
    LLVM_PLUGIN_API_VERSION, "assign-bbid", LLVM_VERSION_STRING,
    [](PassBuilder &PB) {
      PB.registerPipelineParsingCallback(
          [](StringRef Name, ModulePassManager &MPM,
             ArrayRef<PassBuilder::PipelineElement>) {
            if (Name == "assign-bbid") {
              MPM.addPass(AssignBBIDPass());
              return true;
            }
            return false;
          });
    }
  };
}
