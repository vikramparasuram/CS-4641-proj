// ApplyPeepholes.cpp
// Build: clang++ -std=c++20 -fPIC -shared -I$LLVM/include -L$LLVM/lib \
//        ApplyPeepholes.cpp -o libapply_peeps.so -lLLVM
//
// Run:   opt -load-pass-plugin=./libapply_peeps.so \
//            -passes=apply-peeps \
//            -peep-allow=mul2shl,andmask2trunc,add0,xor_self_zero \
//            -peep-tag=     \
//            -S in.ll -o out.ll

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Passes/PassPlugin.h"
#include <iostream>
#include <limits> 

using namespace llvm;
using namespace PatternMatch;

static cl::list<std::string> PeepAllow(
    "peep-allow", cl::CommaSeparated, cl::ZeroOrMore,
    cl::desc("Comma-separated list of peephole rule ids to enable "
             "(e.g. mul2shl,andmask2trunc,add0,xor_self_zero)"));

static cl::opt<std::string> PeepTag(
    "peep-tag", cl::init(""),
    cl::desc("If set, only apply rules at instructions tagged with !peep !\"<tag>\" "
             "(empty = no tag required)."));

static cl::opt<uint64_t> BBGlobalID(
  "bb-id", cl::init(std::numeric_limits<uint64_t>::max()),
  cl::desc("Apply only to the basic block with metadata !bb.global == <id> "
           "(written by 'assign-bbid'). Omit to apply to all blocks.")
);

static cl::opt<uint64_t> RowIdxStart(
  "row-idx-start", cl::init(0),
  cl::desc("start index to apply optimizations to")
);

static cl::opt<uint64_t> RowIdxEnd(
  "row-idx-end", cl::init(UINT64_MAX),
  cl::desc("end index to apply optimizations to")
);

static bool ranPass = false;

namespace {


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
    ranPass = true;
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

  ranPass = true;
  return false;
}

static bool hasPeepTag(const Instruction &I, StringRef Want) {
  if (Want.empty()) return true; // no gating
  if (auto *N = I.getMetadata("peep"))
    if (auto *S = dyn_cast<MDString>(N->getOperand(0)))
      return S->getString() == Want;
  return false;
}

static void copyArithmeticFlags(Instruction *From, Instruction *To) {
  if (auto *FPI = dyn_cast<FPMathOperator>(From))
    if (auto *ToFP = dyn_cast<Instruction>(To))
      ToFP->copyFastMathFlags(FPI->getFastMathFlags());
  if (auto *BO = dyn_cast<PossiblyExactOperator>(From))
    if (auto *ToBO = dyn_cast<BinaryOperator>(To))
      ToBO->setIsExact(BO->isExact());
}

// Base interface: each rule returns true if it rewrote something.
using RuleFn = bool (*)(Instruction &);

/// Rule: mul2shl  —  mul iN X, 2  →  shl iN X, 1    (integer only)
static bool rule_mul2shl(Instruction &I) {

  if (shouldContinue(I))
    return false;
  if (!isa<MulOperator>(&I)) return false;
  Value *X = nullptr;
  if (!(match(&I, m_Mul(m_Value(X), m_SpecificInt(2))) ||
        match(&I, m_Mul(m_SpecificInt(2), m_Value(X)))))
    return false;
  if (!X->getType()->isIntegerTy()) return false;

  IRBuilder<> B(&I);
  auto *Sh = B.CreateShl(X, ConstantInt::get(X->getType(), 1), "shl1");
  copyArithmeticFlags(&I, cast<Instruction>(Sh));
  I.replaceAllUsesWith(Sh);
  I.eraseFromParent();
  return true;
}

/// Rule: add0  —  add x, 0  →  x
static bool rule_add0(Instruction &I) {
  if (shouldContinue(I))
    return false;
  if (!isa<AddOperator>(&I)) return false;
  Value *X = nullptr;
  if (match(&I, m_Add(m_Value(X), m_SpecificInt(0)))) {
    I.replaceAllUsesWith(X);
    I.eraseFromParent();
    return true;
  }
  return false;
}

/// Rule: xor_self_zero  —  xor x, x  →  0
static bool rule_xor_self_zero(Instruction &I) {
  if (shouldContinue(I))
    return false;
  if (I.getOpcode() != Instruction::Xor) return false;
  Value *X = nullptr, *Y = nullptr;
  if (match(&I, m_Xor(m_Value(X), m_Value(Y))) && X == Y) {
    IRBuilder<> B(&I);
    auto *C0 = Constant::getNullValue(I.getType());
    I.replaceAllUsesWith(C0);
    I.eraseFromParent();
    return true;
  }
  return false;
}

/// Rule: andmask2trunc  —  and x, (2^k-1)  →  trunc(x) (when type/width allow)
/// Requires x to be a zero-extended wider int feeding into uses compatible with trunc.
static bool rule_andmask2trunc(Instruction &I) {
  if (shouldContinue(I))
    return false;
  if (I.getOpcode() != Instruction::And) return false;

  Value *X = nullptr;
  const APInt *C = nullptr;
  if (!(match(&I, m_And(m_Value(X), m_APInt(C))) ||
        match(&I, m_And(m_APInt(C), m_Value(X)))))
    return false;

  if (!X->getType()->isIntegerTy()) return false;
  unsigned SrcW = X->getType()->getIntegerBitWidth();

  // Check if C is a lowbits mask (2^k - 1), and compute k.
  if (!C->isMask()) return false; // APInt::isMask: true if value == (1<<k)-1 for some k>0
  unsigned K = C->countTrailingOnes(); // for masks, trailing ones equals k
  if (K == 0 || K >= SrcW) return false;

  // Form iK type
  Type *DstTy = IntegerType::get(I.getContext(), K);
  IRBuilder<> B(&I);

  // If X is known to be non-negative zero-extended or we accept truncation,
  // we can convert: trunc(X) : iK, and (optionally) zext back to original use type.
  // Here we replace the AND itself with zext(trunc(X)) to original type, which equals mask.
  Value *T = B.CreateTrunc(X, DstTy, "tr");
  Value *Z = B.CreateZExt(T, I.getType(), "z");
  I.replaceAllUsesWith(Z);
  // Old AND removed automatically by I.eraseFromParent at caller if desired; replace+erase now:
  I.eraseFromParent();
  return true;
}

// Registry of rules
static std::pair<StringRef, RuleFn> kRules[] = {
    {"mul2shl",        &rule_mul2shl},
    {"add0",           &rule_add0},
    {"xor_self_zero",  &rule_xor_self_zero},
    {"andmask2trunc",  &rule_andmask2trunc},
};

struct ApplyPeepholesPass : public PassInfoMixin<ApplyPeepholesPass> {
  StringSet<> Enabled;

  ApplyPeepholesPass() {
    for (auto &S : PeepAllow) Enabled.insert(S);
  }

  bool isEnabled(StringRef Name) const {
    if (Enabled.empty()) return true; // empty = enable all compiled rules
    return Enabled.contains(Name);
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;

    // Single basic-block scan; restart BB when we mutate.
    for (BasicBlock &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        Instruction &I = *It++;
        if (!hasPeepTag(I, PeepTag)) continue;

        // Try rules in a deterministic order.
        for (auto &[Name, Fn] : kRules) {
          if (!isEnabled(Name)) continue;
          // Protect iterator if we erase I inside Fn:
          if (Fn(I)) { Changed = true; break; }
          if (I.getParent() == nullptr) break; // erased
        }
      }
    }

    if (Changed && verifyFunction(F, &errs())) {
      WithColor::error() << "Verifier failed after ApplyPeepholesPass\n";
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

} // namespace

// Plugin plumbing
extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
    LLVM_PLUGIN_API_VERSION, "apply-peeps", LLVM_VERSION_STRING,
    [](PassBuilder &PB) {
      PB.registerPipelineParsingCallback(
        [](StringRef Name, FunctionPassManager &FPM,
           ArrayRef<PassBuilder::PipelineElement>) {
          if (Name == "apply-peeps") {
            FPM.addPass(ApplyPeepholesPass());

            if (!ranPass) { // If our basic block index is out of range, exit with code 128 to let our python code know to stop applying opt
              exit(128);
            }
            return true;
          }
          return false;
        });
    }
  };
}
