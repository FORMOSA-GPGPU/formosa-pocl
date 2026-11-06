#include "formosa-llvm-util.h"

#include <algorithm>
#include <cstdlib>
#include <iterator>

#include "pocl_debug.h"
#include "pocl_llvm_api.h"

#if LLVM_MAJOR >= 17
#include <llvm/Transforms/IPO/Internalize.h>
#endif

#include <LLVMUtils.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsRISCV.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Object/SymbolicFile.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>

namespace {
// Offsets of the uint32_t fields in struct WGInfo, checked in
// kernel/formosa/wg_info.h.
constexpr uint64_t kWGInfoGroupId = 0x4;
constexpr uint64_t kWGInfoLocalSize = 0x10;
constexpr uint64_t kWGInfoGlobalOffset = 0x28;
constexpr uint64_t kWGInfoNumThreads = 0x34;

// Work-item CSRs (machine-mode custom read/write). Kernels read them through
// these intrinsics; each kernel's <kernel>_wrapper writes the ones it reads,
// loaded from WGInfo at WGInfoOffset, or computed if WGInfoOffset is 0.
struct WorkItemCsr {
  llvm::Intrinsic::ID Intrinsic;
  const char *Name;
  uint64_t WGInfoOffset;
};
constexpr WorkItemCsr WorkItemCsrs[] = {
    {llvm::Intrinsic::riscv_fsa_sub_group_size, "xsgsize", 0},
    {llvm::Intrinsic::riscv_fsa_local_id_x, "xlocalid_x", 0},
    {llvm::Intrinsic::riscv_fsa_local_id_y, "xlocalid_y", 0},
    {llvm::Intrinsic::riscv_fsa_local_id_z, "xlocalid_z", 0},
    {llvm::Intrinsic::riscv_fsa_group_id_x, "xgroupid_x", kWGInfoGroupId},
    {llvm::Intrinsic::riscv_fsa_group_id_y, "xgroupid_y", kWGInfoGroupId + 4},
    {llvm::Intrinsic::riscv_fsa_group_id_z, "xgroupid_z", kWGInfoGroupId + 8},
    {llvm::Intrinsic::riscv_fsa_local_size_x, "xlocalsize_x", kWGInfoLocalSize},
    {llvm::Intrinsic::riscv_fsa_local_size_y, "xlocalsize_y",
     kWGInfoLocalSize + 4},
    {llvm::Intrinsic::riscv_fsa_local_size_z, "xlocalsize_z",
     kWGInfoLocalSize + 8},
    {llvm::Intrinsic::riscv_fsa_global_offset_x, "xglobaloffset_x",
     kWGInfoGlobalOffset},
    {llvm::Intrinsic::riscv_fsa_global_offset_y, "xglobaloffset_y",
     kWGInfoGlobalOffset + 4},
    {llvm::Intrinsic::riscv_fsa_global_offset_z, "xglobaloffset_z",
     kWGInfoGlobalOffset + 8},
};

constexpr unsigned indexOf(llvm::Intrinsic::ID ID) {
  unsigned I = 0;
  while (I < std::size(WorkItemCsrs) && WorkItemCsrs[I].Intrinsic != ID) ++I;
  return I;
}
// The entries that <kernel>_wrapper computes.
constexpr unsigned kSubGroupSize =
    indexOf(llvm::Intrinsic::riscv_fsa_sub_group_size);
constexpr unsigned kLocalId[] = {
    indexOf(llvm::Intrinsic::riscv_fsa_local_id_x),
    indexOf(llvm::Intrinsic::riscv_fsa_local_id_y),
    indexOf(llvm::Intrinsic::riscv_fsa_local_id_z)};
static_assert(std::max({kSubGroupSize, kLocalId[0], kLocalId[1], kLocalId[2]}) <
                  std::size(WorkItemCsrs),
              "WorkItemCsrs lacks a computed work-item CSR");

// Returns a bit mask of the WorkItemCsrs that F, or a function it calls, may
// read. A call to anything but a function defined in the module may read any
// of them, except fsa_local_alloc (kernel_util.cl), which every trampoline
// calls, and __translate_sampler_initializer, which
// HandleSamplerInitialization replaces with a constant.
uint32_t reachableWorkItemCsrs(llvm::Function &F) {
  const uint32_t All = (1u << std::size(WorkItemCsrs)) - 1;
  uint32_t Mask = 0;
  llvm::SmallPtrSet<llvm::Function *, 16> Seen = {&F};
  llvm::SmallVector<llvm::Function *, 16> Worklist = {&F};
  while (!Worklist.empty() && Mask != All) {
    for (auto &I : llvm::instructions(*Worklist.pop_back_val())) {
      auto *CB = llvm::dyn_cast<llvm::CallBase>(&I);
      if (CB == nullptr || CB->isInlineAsm()) continue;
      auto *Callee = llvm::dyn_cast<llvm::Function>(
          CB->getCalledOperand()->stripPointerCastsAndAliases());
      if (Callee == nullptr) {
        Mask = All;
      } else if (Callee->isIntrinsic()) {
        for (unsigned I = 0; I < std::size(WorkItemCsrs); ++I)
          if (Callee->getIntrinsicID() == WorkItemCsrs[I].Intrinsic)
            Mask |= 1u << I;
      } else if (Callee->isDeclaration()) {
        if (Callee->getName() != "fsa_local_alloc" &&
            Callee->getName() != "__translate_sampler_initializer")
          Mask = All;
      } else if (Seen.insert(Callee).second) {
        Worklist.push_back(Callee);
      }
    }
  }
  return Mask;
}

// Returns a bit mask of the WorkItemCsrs that Entry, or a function it calls,
// may read. Work-item functions are mostly called with a constant dimension,
// so look at a copy with the calls that reach them inlined and constant
// branches folded.
uint32_t usedWorkItemCsrs(llvm::Function &Entry) {
  const uint32_t All = (1u << std::size(WorkItemCsrs)) - 1;
  uint32_t Mask = reachableWorkItemCsrs(Entry);
  if (Mask == 0 || Mask == All) return Mask;

  llvm::ValueToValueMapTy VMap;
  llvm::Function *Copy = llvm::CloneFunction(&Entry, VMap);
  llvm::DenseMap<llvm::Function *, bool> Reaches;
  llvm::SmallVector<llvm::CallBase *, 16> Calls;
  for (auto &I : llvm::instructions(*Copy))
    if (auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) Calls.push_back(CB);
  for (unsigned Budget = 1000; !Calls.empty() && Budget > 0;) {
    llvm::CallBase *Call = Calls.pop_back_val();
    llvm::Function *Callee = Call->getCalledFunction();
    if (Callee == nullptr || Callee == Copy || Callee->isDeclaration())
      continue;
    auto [It, New] = Reaches.try_emplace(Callee);
    if (New) It->second = reachableWorkItemCsrs(*Callee) != 0;
    llvm::InlineFunctionInfo IFI;
    if (!It->second || !llvm::InlineFunction(*Call, IFI).isSuccess()) continue;
    --Budget;
    Calls.append(IFI.InlinedCallSites.begin(), IFI.InlinedCallSites.end());
  }
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto &BB : *Copy) {
      Changed |= llvm::SimplifyInstructionsInBlock(&BB);
      Changed |= llvm::ConstantFoldTerminator(&BB, true);
    }
    Changed |= llvm::removeUnreachableBlocks(*Copy);
  }

  Mask = reachableWorkItemCsrs(*Copy);
  Copy->eraseFromParent();
  return Mask;
}

// Adds <kernel>_wrapper, which writes the work-item CSRs in Mask and then calls
// Trampoline. Trampoline stays out of line so that none of its reads can move
// ahead of the writes.
void writeWorkItemCsrsBefore(llvm::Function *Trampoline,
                             llvm::StringRef KernelName, uint32_t Mask) {
  auto *M = Trampoline->getParent();
  Trampoline->setLinkage(llvm::GlobalValue::InternalLinkage);
  Trampoline->addFnAttr(llvm::Attribute::NoInline);
  auto *Wrapper = llvm::Function::Create(Trampoline->getFunctionType(),
                                         llvm::GlobalValue::ExternalLinkage,
                                         KernelName + "_wrapper", M);

  llvm::IRBuilder<> B(
      llvm::BasicBlock::Create(M->getContext(), "entry", Wrapper));
  auto *I64 = B.getInt64Ty();
  // The CSRs read here do not change while the kernel runs, so the compiler
  // may merge repeated reads.
  auto Read = [&](const char *Csr) -> llvm::Value * {
    auto *Asm =
        llvm::InlineAsm::get(llvm::FunctionType::get(I64, false),
                             std::string("csrr $0, ") + Csr, "=r", false);
    auto *Call = B.CreateCall(Asm);
    Call->setDoesNotAccessMemory();
    return Call;
  };
  auto Write = [&](unsigned Index, llvm::Value *V) {
    auto *Asm = llvm::InlineAsm::get(
        llvm::FunctionType::get(B.getVoidTy(), {I64}, false),
        std::string("csrw ") + WorkItemCsrs[Index].Name + ", $0", "r", true);
    B.CreateCall(Asm, {V});
  };
  auto Has = [&](unsigned Index) {
    return (Mask >> Index) & 1;
  };
  llvm::Value *Info = B.CreateIntToPtr(Read("mscratch"), B.getPtrTy());
  auto Load = [&](uint64_t Offset) {
    auto *Ptr = B.CreateConstGEP1_64(B.getInt8Ty(), Info, Offset);
    return B.CreateZExt(B.CreateLoad(B.getInt32Ty(), Ptr), I64);
  };

  for (unsigned I = 0; I < std::size(WorkItemCsrs); ++I)
    if (Has(I) && WorkItemCsrs[I].WGInfoOffset != 0)
      Write(I, Load(WorkItemCsrs[I].WGInfoOffset));

  // Split the local linear id (mhartid) with x varying fastest.
  bool NeedYZ = Has(kLocalId[1]) || Has(kLocalId[2]);
  if (Has(kLocalId[0]) || NeedYZ) {
    llvm::Value *Id = Read("mhartid");
    llvm::Value *SizeX = Load(kWGInfoLocalSize);
    llvm::Value *Rest = NeedYZ ? B.CreateUDiv(Id, SizeX) : nullptr;
    if (Has(kLocalId[0]))
      Write(kLocalId[0], Rest ? B.CreateSub(Id, B.CreateMul(Rest, SizeX))
                              : B.CreateURem(Id, SizeX));
    if (NeedYZ) {
      llvm::Value *SizeY = Load(kWGInfoLocalSize + 4);
      if (Has(kLocalId[1])) Write(kLocalId[1], B.CreateURem(Rest, SizeY));
      if (Has(kLocalId[2])) Write(kLocalId[2], B.CreateUDiv(Rest, SizeY));
    }
  }

  // Sub-group size: the work-items from the warp's first one to the end of
  // the work-group, at most xlanes.
  if (Has(kSubGroupSize)) {
    llvm::Value *First = B.CreateSub(Read("mhartid"), Read("xlaneid"));
    llvm::Value *Left = B.CreateSub(Load(kWGInfoNumThreads), First);
    Write(kSubGroupSize,
          B.CreateBinaryIntrinsic(llvm::Intrinsic::umin, Left, Read("xlanes")));
  }

  auto *Call = B.CreateCall(Trampoline, {Wrapper->getArg(0)});
  Call->setTailCall();
  B.CreateRetVoid();
}

int createArgumentLayout(llvm::Function *F, llvm::Module *M,
                         size_t ArgBufferOffset,
                         formosa_kernel_layout_t &Layout) {
  const auto &DL = M->getDataLayout();
  Layout.num_args = F->arg_size();
  Layout.args = static_cast<formosa_kernel_arg_layout_t *>(
      calloc(Layout.num_args, sizeof(*Layout.args)));
  if (Layout.num_args != 0 && Layout.args == nullptr)
    return CL_OUT_OF_HOST_MEMORY;

  // Align slots in the full buffer, after printf and local-size metadata.
  // Store offsets relative to the trampoline argument after the printf prefix.
  size_t Offset = ArgBufferOffset + sizeof(uint64_t);
  Layout.alignment = sizeof(uint64_t);
  for (auto &Arg : F->args()) {
    auto *StorageTy =
        Arg.hasByValAttr() ? Arg.getParamByValType() : Arg.getType();
    if (pocl::isLocalMemFunctionArg(F, Arg.getArgNo()))
      StorageTy = llvm::Type::getInt64Ty(M->getContext());
    auto Alignment = DL.getABITypeAlign(StorageTy);
    if (Arg.hasByValAttr() && Arg.getParamAlign())
      Alignment = *Arg.getParamAlign();
    Layout.alignment = std::max(Layout.alignment, size_t(Alignment.value()));
    auto &Slot = Layout.args[Arg.getArgNo()];
    Offset = llvm::alignTo(Offset, Alignment);
    Slot.offset = Offset - ArgBufferOffset;
    Slot.size = DL.getTypeAllocSize(StorageTy).getFixedValue();
    Offset += Slot.size;
  }
  Layout.size = Offset - ArgBufferOffset;
  Layout.uses_subgroup_scratch = F->hasFnAttribute("formosa-subgroup-scratch");
  return CL_SUCCESS;
}

bool createTrampolineFunction(llvm::Function *F, llvm::Module *M,
                              const formosa_kernel_layout_t &Layout,
                              llvm::SmallVector<std::string, 8> &FuncNames) {
  auto &Context = M->getContext();
  llvm::IRBuilder<> Builder(Context);

  // Get the function's argument types
  llvm::FunctionType *FuncType = F->getFunctionType();
  llvm::ArrayRef<llvm::Type *> ArgTypes = FuncType->params();

  // Create the trampoline function type: `void trampoline(i8*)`
  llvm::Type *VoidTy = llvm::Type::getVoidTy(Context);
  auto I8Ty = llvm::Type::getInt8Ty(Context);
  auto I8PtrTy = llvm::PointerType::get(I8Ty->getContext(), 0);
  auto I64Ty = llvm::Type::getInt64Ty(Context);
  llvm::FunctionType *TrampolineTy =
      llvm::FunctionType::get(VoidTy, {I8PtrTy}, false);

  // Create the trampoline function
  auto TrampolineFunction =
      llvm::Function::Create(TrampolineTy, llvm::Function::ExternalLinkage,
                             F->getName() + "_trampolined", M);

  // Create a basic block in the trampoline function
  auto EntryBlock =
      llvm::BasicBlock::Create(Context, "entry", TrampolineFunction);
  Builder.SetInsertPoint(EntryBlock);

  // Get the trampoline's argument (the `i8*` pointer)
  auto ArgPtr = TrampolineFunction->getArg(0);

  auto FTY = llvm::FunctionType::get(I8PtrTy, {}, false);
  auto FSALocalAllocFunc = M->getOrInsertFunction("fsa_local_alloc", FTY);
  llvm::Value *LocalMemPtr =
      Builder.CreateCall(FSALocalAllocFunc, {}, "allocated_local_mem");

  // Use the same byte offsets that the host uses to pack this kernel.
  std::vector<llvm::Value *> ExtractedArgs;
  for (unsigned i = 0; i < ArgTypes.size(); ++i) {
    auto ArgGEP =
        Builder.CreateGEP(I8Ty, ArgPtr, Builder.getInt64(Layout.args[i].offset),
                          "arg" + std::to_string(i) + "__gep");
    if (pocl::isLocalMemFunctionArg(F, i)) {
      // Load argument __offset
      auto OffsetName = "arg" + std::to_string(i) + "__offset";
      auto OffsetValue = Builder.CreateLoad(I64Ty, ArgGEP, OffsetName);
      // Apply pointer offset
      auto OffsetByteGEP =
          Builder.CreateGEP(I8Ty, LocalMemPtr, OffsetValue,
                            "arg" + std::to_string(i) + "_lmem__gep");
      ExtractedArgs.push_back(Builder.CreatePointerCast(
          OffsetByteGEP, ArgTypes[i], "arg" + std::to_string(i) + "_lmem"));
    } else if (F->getArg(i)->hasByValAttr()) {
      // The buffer contains the object itself, not a pointer to it. Keep
      // byval on the call so inlining creates a private copy per work-item.
      ExtractedArgs.push_back(ArgGEP);
    } else {
      auto ArgValue = Builder.CreateLoad(ArgTypes[i], ArgGEP,
                                         "arg" + std::to_string(i) + "__value");
      ExtractedArgs.push_back(ArgValue);
    }
  }

  // Call the target function with the extracted arguments and finish the
  // wrapper CFG before inlining. InlineFunction rewrites the call site and may
  // split blocks, so appending the return after inlining can leave malformed
  // CFG.
  auto CallInst = Builder.CreateCall(F, ExtractedArgs);
  CallInst->setCallingConv(F->getCallingConv());
  for (unsigned i = 0; i < ArgTypes.size(); ++i)
    for (auto Attr : F->getAttributes().getParamAttrs(i))
      CallInst->addParamAttr(i, Attr);

  if (FuncType->getReturnType()->isVoidTy()) {
    Builder.CreateRetVoid();
  } else {
    Builder.CreateRet(CallInst);
  }

  // Inline the kernel into the trampoline to avoid the kernel calling
  // convention overhead.
  bool HadNoInline = F->hasFnAttribute(llvm::Attribute::NoInline);
  bool HadOptimizeNone = F->hasFnAttribute(llvm::Attribute::OptimizeNone);
  F->removeFnAttr(llvm::Attribute::NoInline);
  F->removeFnAttr(llvm::Attribute::OptimizeNone);
  CallInst->removeFnAttr(llvm::Attribute::NoInline);

  llvm::InlineFunctionInfo IFI;
  llvm::InlineResult InlineRes = llvm::InlineFunction(*CallInst, IFI);
  if (!InlineRes.isSuccess()) {
    if (HadNoInline) F->addFnAttr(llvm::Attribute::NoInline);
    if (HadOptimizeNone) F->addFnAttr(llvm::Attribute::OptimizeNone);
    POCL_MSG_WARN("Failed to inline %s into trampoline: %s\n",
                  F->getName().str().c_str(), InlineRes.getFailureReason());
  }

  FuncNames.push_back(F->getName().str());

  // The runtime starts every kernel at <kernel>_wrapper. With no work-item
  // CSR to write, it is another name for the trampoline.
  if (uint32_t Mask = usedWorkItemCsrs(*TrampolineFunction))
    writeWorkItemCsrsBefore(TrampolineFunction, F->getName(), Mask);
  else
    llvm::GlobalAlias::create(F->getName() + "_wrapper", TrampolineFunction);

  return InlineRes.isSuccess();
}

int generateTrampolineForKernels(llvm::SmallVector<std::string, 8> &FuncNames,
                                 llvm::Module *M,
                                 formosa_program_data_t *ProgramData) {
  llvm::SmallVector<llvm::Function *, 8> Kernels;
  for (auto &F : M->functions())
    if (pocl::isKernelToProcess(F)) Kernels.push_back(&F);
  ProgramData->num_kernels = Kernels.size();
  ProgramData->kernel_layouts = static_cast<formosa_kernel_layout_t *>(
      calloc(Kernels.size(), sizeof(*ProgramData->kernel_layouts)));
  if (!Kernels.empty() && ProgramData->kernel_layouts == nullptr)
    return CL_OUT_OF_HOST_MEMORY;

  llvm::SmallVector<llvm::Function *, 8> FunctionsToErase;
  for (unsigned i = 0; i < Kernels.size(); ++i) {
    auto *F = Kernels[i];
    auto &Layout = ProgramData->kernel_layouts[i];
    int Err =
        createArgumentLayout(F, M, ProgramData->arg_buffer_offset, Layout);
    if (Err != CL_SUCCESS) return Err;
    bool Inlined = createTrampolineFunction(F, M, Layout, FuncNames);
    if (!Inlined) continue;
    if (F->use_empty())
      FunctionsToErase.push_back(F);
    else
      F->setLinkage(llvm::GlobalValue::InternalLinkage);
  }
  // remove original functions if inlined to save code size
  for (auto *F : FunctionsToErase) F->eraseFromParent();

  // Check the trampolines and the work-item CSR wrappers generated above.
  // Debug-info problems are not a reason to fail the build.
  std::string Errors;
  llvm::raw_string_ostream ErrorStream(Errors);
  bool BrokenDebugInfo = false;
  if (llvm::verifyModule(*M, &ErrorStream, &BrokenDebugInfo)) {
    POCL_MSG_ERR("Invalid module after generating trampolines:\n%s\n",
                 ErrorStream.str().c_str());
    return CL_BUILD_PROGRAM_FAILURE;
  }
  return CL_SUCCESS;
}

char *convertToCharArray(const llvm::SmallVector<std::string, 8> &Names) {
  // Calculate the total length required for the buffer
  size_t TotalLength = 0;
  for (const auto &Name : Names) {
    TotalLength += Name.size() + 1;  // +1 for the null terminator
  }

  // Allocate buffer
  char *Buffer = static_cast<char *>(malloc(TotalLength ? TotalLength : 1));
  if (Buffer == nullptr) {
    POCL_MSG_ERR("Host memory allocation failed\n");
    return nullptr;
  }

  // Copy names into buffer with null separation
  size_t Position = 0;
  for (const auto &Name : Names) {
    std::copy(Name.begin(), Name.end(), Buffer + Position);
    Position += Name.size();
    Buffer[Position] = '\0';  // Null terminator
    Position += 1;
  }

  return Buffer;
}

}  // namespace

int pocl_fsa_run_passes_on_program(cl_program program, unsigned device_i) {
  {
    auto *ctx =
        static_cast<PoclLLVMContextData *>(program->context->llvm_context_data);
    POCL_LOCK(ctx->Lock);
    auto *module = static_cast<llvm::Module *>(program->llvm_irs[device_i]);
    llvm::SmallVector<llvm::Function *, 8> callers;
    if (auto *scratch = module->getFunction("__pocl_formosa_subgroup_scratch"))
      callers.push_back(scratch);
    // Preserve scratch use before inlining removes the helper calls.
    while (!callers.empty()) {
      auto *function = callers.pop_back_val();
      if (function->hasFnAttribute("formosa-subgroup-scratch")) continue;
      function->addFnAttr("formosa-subgroup-scratch");
      for (auto *user : function->users())
        if (auto *call = llvm::dyn_cast<llvm::CallBase>(user))
          callers.push_back(call->getFunction());
    }
    POCL_UNLOCK(ctx->Lock);
  }
  return pocl_llvm_run_passes_on_program(program, device_i);
}

int pocl_fsa_build_kernel(void *LLVMModule, char *BitcodePath,
                          formosa_program_data_t *ProgramData) {
  auto M = (llvm::Module *)LLVMModule;
  llvm::SmallVector<std::string, 8> KernelNames;
  int Err = generateTrampolineForKernels(KernelNames, M, ProgramData);
  if (Err != CL_SUCCESS) return Err;
  ProgramData->kernel_names = convertToCharArray(KernelNames);
  if (ProgramData->kernel_names == nullptr) return CL_OUT_OF_HOST_MEMORY;

  std::error_code EC;
  llvm::raw_fd_ostream File(BitcodePath, EC, llvm::sys::fs::OF_None);
  llvm::WriteBitcodeToFile(*M, File);
  File.close();

  if (POCL_DEBUGGING_ON) {
    std::error_code EC;
    llvm::raw_fd_ostream File("program.ll", EC, llvm::sys::fs::OF_None);
    M->print(File, nullptr);
    File.close();
  }
  return CL_SUCCESS;
}

uint64_t pocl_fsa_get_symbol_pc(const char *ELFPath, const char *SymbolName) {
  /* 0 is a valid symbol address (Formosa kernels place _start at .org 0x0).
   * Use UINT64_MAX as the not-found / error sentinel. */
  if (ELFPath == nullptr || SymbolName == nullptr) {
    POCL_MSG_ERR("pocl_fsa_get_symbol_pc: invalid arguments\n");
    return UINT64_MAX;
  }

  auto BufferOrError = llvm::MemoryBuffer::getFile(std::string(ELFPath));
  if (!BufferOrError) {
    POCL_MSG_ERR("pocl_fsa_get_symbol_pc: failed to open ELF file %s\n",
                 ELFPath);
    return UINT64_MAX;
  }

  auto ObjOrError = llvm::object::ObjectFile::createELFObjectFile(
      BufferOrError.get()->getMemBufferRef());
  if (!ObjOrError) {
    POCL_MSG_ERR("pocl_fsa_get_symbol_pc: failed to parse ELF file %s\n",
                 ELFPath);
    llvm::consumeError(ObjOrError.takeError());
    return UINT64_MAX;
  }

  std::unique_ptr<llvm::object::ObjectFile> Obj = std::move(ObjOrError.get());
  for (const llvm::object::SymbolRef &Symbol : Obj->symbols()) {
    llvm::Expected<llvm::object::SymbolRef::Type> TypeOrError =
        Symbol.getType();
    if (!TypeOrError) {
      POCL_MSG_ERR("pocl_fsa_get_symbol_pc: failed to get symbol type\n");
      llvm::consumeError(TypeOrError.takeError());
      return UINT64_MAX;
    }

    llvm::Expected<llvm::StringRef> NameOrError = Symbol.getName();
    if (!NameOrError) {
      POCL_MSG_ERR("pocl_fsa_get_symbol_pc: failed to get symbol name\n");
      llvm::consumeError(NameOrError.takeError());
      return UINT64_MAX;
    }
    if (NameOrError.get().str() == SymbolName) {
      llvm::Expected<uint64_t> AddrOrError = Symbol.getAddress();
      if (!AddrOrError) {
        POCL_MSG_ERR(
            "pocl_fsa_get_symbol_pc: failed to get address for symbol %s\n",
            SymbolName);
        llvm::consumeError(AddrOrError.takeError());
        return UINT64_MAX;
      }
      POCL_MSG_PRINT_LLVM("Found symbol %s at 0x%lx\n", SymbolName,
                          AddrOrError.get());
      return AddrOrError.get();
    }
  }
  POCL_MSG_PRINT_LLVM("Symbol %s not found in %s\n", SymbolName, ELFPath);
  return UINT64_MAX;
}
