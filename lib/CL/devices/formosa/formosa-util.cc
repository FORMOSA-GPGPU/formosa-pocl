#include "formosa-util.h"

#include <elf.h>
#include <unistd.h>

#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "formosa-hal/hal.h"
#include "formosa-llvm-util.h"
#include "pocl-formosa-internal.h"
#include "pocl.h"
#include "pocl_cache.h"
#include "pocl_debug.h"
#include "pocl_file_util.h"
#include "pocl_llvm_api.h"
#include "pocl_runtime_config.h"
#include "pocl_util.h"

#ifndef R_RISCV_NONE
#define R_RISCV_NONE 0
#endif

#ifndef R_RISCV_RELATIVE
#define R_RISCV_RELATIVE 3
#endif

namespace {
void read_kernel_traps(const uint8_t *raw, uint64_t *mcause, uint64_t *mepc,
                       uint64_t *mtval) {
  *mcause = *reinterpret_cast<const uint64_t *>(
      raw + offsetof(FsaKernelStatus, mcause));
  *mepc = *reinterpret_cast<const uint64_t *>(raw +
                                              offsetof(FsaKernelStatus, mepc));
  *mtval = *reinterpret_cast<const uint64_t *>(
      raw + offsetof(FsaKernelStatus, mtval));
}

int apply_kernel_relocations(FILE *elf, const Elf64_Ehdr &ehdr,
                             uint8_t *host_image, uint64_t image_size,
                             uint64_t image_base) {
  if (ehdr.e_shoff == 0 || ehdr.e_shnum == 0) return 0;

  for (int i = 0; i < ehdr.e_shnum; ++i) {
    if (fseek(elf, ehdr.e_shoff + i * ehdr.e_shentsize, SEEK_SET) != 0)
      return -1;

    Elf64_Shdr shdr;
    if (fread(&shdr, sizeof(shdr), 1, elf) != 1) return -1;

    if (shdr.sh_type == SHT_RELA) {
      if (shdr.sh_entsize != 0 && shdr.sh_entsize != sizeof(Elf64_Rela)) {
        POCL_MSG_ERR("Unexpected RELA entry size %lu in kernel ELF\n",
                     (unsigned long)shdr.sh_entsize);
        return -1;
      }

      const size_t num_entries = shdr.sh_size / sizeof(Elf64_Rela);
      if (fseek(elf, shdr.sh_offset, SEEK_SET) != 0) return -1;

      for (size_t j = 0; j < num_entries; ++j) {
        Elf64_Rela rela;
        if (fread(&rela, sizeof(rela), 1, elf) != 1) return -1;

        const uint32_t type = ELF64_R_TYPE(rela.r_info);
        switch (type) {
          case R_RISCV_RELATIVE: {
            if (rela.r_offset + sizeof(uint64_t) > image_size) {
              POCL_MSG_ERR("Kernel relocation target 0x%lx is out of bounds\n",
                           (unsigned long)rela.r_offset);
              return -1;
            }
            const uint64_t relocated = image_base + rela.r_addend;
            memcpy(host_image + rela.r_offset, &relocated, sizeof(relocated));
            break;
          }
          case R_RISCV_NONE:
            break;
          default:
            POCL_MSG_ERR(
                "Unsupported kernel relocation type %u in kernel ELF\n", type);
            return -1;
        }
      }
    } else if (shdr.sh_type == SHT_REL) {
      POCL_MSG_ERR("REL relocations are not supported in kernel ELF\n");
      return -1;
    }
  }

  return 0;
}
}  // namespace

int pocl_fsa_get_elf_name(cl_program program, cl_uint device_i,
                          char *elf_name) {
  if (program == nullptr || elf_name == nullptr) return -1;

  char program_bc[POCL_MAX_PATHNAME_LENGTH];
  pocl_cache_program_bc_path(program_bc, program, device_i);

  // remove extension name
  char *last_dot = strrchr(program_bc, '.');
  if (last_dot != nullptr) *last_dot = '\0';

  strcpy(elf_name, program_bc);
  strncat(elf_name, ".fsa.bin", POCL_MAX_PATHNAME_LENGTH - 1);
  return 0;
}

int pocl_fsa_upload_kernel(const char *elf_data, size_t elf_size,
                           uint64_t *kernel_dev_addr) {
  if (elf_data == nullptr || kernel_dev_addr == nullptr) return -1;
  uint64_t kernel_size = 0;
  FILE *elf = fmemopen(const_cast<char *>(elf_data), elf_size, "rb");
  if (elf == nullptr) {
    POCL_MSG_ERR("pocl_fsa_upload_kernel: failed to open ELF data\n");
    return -1;
  }
  Elf64_Ehdr ehdr;
  [[maybe_unused]] size_t read_size;
  read_size = fread(&ehdr, sizeof(ehdr), 1, elf);
  if (read_size != 1) {
    POCL_MSG_ERR("pocl_fsa_upload_kernel: failed to read ELF header\n");
    fclose(elf);
    return -1;
  }
  // 1st pass, iterate all program headers to find the minimum base address
  for (int i = 0; i < ehdr.e_phnum; i++) {
    if (fseek(elf, ehdr.e_phoff + i * (ehdr.e_phentsize), SEEK_SET) != 0) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fseek program header failed\n");
      fclose(elf);
      return -1;
    }
    Elf64_Phdr phdr;
    // read prog header from elf
    if (fread(&phdr, sizeof(phdr), 1, elf) != 1) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fread program header failed\n");
      fclose(elf);
      return -1;
    }
    if (phdr.p_type != PT_LOAD) continue;
    uint64_t addr = phdr.p_paddr;
    if (addr + phdr.p_memsz > kernel_size) kernel_size = addr + phdr.p_memsz;
  }
  void *kernel_start_addr = nullptr;
  if (fsa_malloc(&kernel_start_addr, kernel_size)) {
    POCL_MSG_ERR(
        "Failed to allocate FSA device side memory in fsa_upload_kernel");
    fclose(elf);
    return -1;
  }

  *kernel_dev_addr = (uint64_t)kernel_start_addr;
  // move file pointer to beginning of file
  rewind(elf);
  uint8_t *host_ptr = (uint8_t *)calloc(1, sizeof(uint8_t) * kernel_size);
  if (host_ptr == nullptr) {
    POCL_MSG_ERR("pocl_fsa_upload_kernel: host image allocation failed\n");
    fsa_free(kernel_start_addr);
    *kernel_dev_addr = 0;
    fclose(elf);
    return -1;
  }

  // 2nd pass, load all PT_LOAD segments into the host-side image.
  for (int i = 0; i < ehdr.e_phnum; i++) {
    if (fseek(elf, ehdr.e_phoff + i * (ehdr.e_phentsize), SEEK_SET) != 0) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fseek program header failed\n");
      goto FAIL;
    }
    Elf64_Phdr phdr;
    if (fread(&phdr, sizeof(phdr), 1, elf) != 1) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fread program header failed\n");
      goto FAIL;
    }
    if (phdr.p_type != PT_LOAD) continue;
    uint64_t size = phdr.p_filesz;
    uint64_t offset = phdr.p_paddr;  // ORIGIN in link.ld is zero
    if (fseek(elf, phdr.p_offset, SEEK_SET) != 0) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fseek segment failed\n");
      goto FAIL;
    }
    if (size) {
      if (fread(host_ptr + offset, size, 1, elf) != 1) {
        POCL_MSG_ERR("pocl_fsa_upload_kernel: fread segment failed\n");
        goto FAIL;
      }
    }
  }

  if (apply_kernel_relocations(elf, ehdr, host_ptr, kernel_size,
                               *kernel_dev_addr) != 0) {
    goto FAIL;
  }

  // 3rd pass, copy the relocated loadable image to device memory.
  for (int i = 0; i < ehdr.e_phnum; i++) {
    if (fseek(elf, ehdr.e_phoff + i * (ehdr.e_phentsize), SEEK_SET) != 0) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fseek program header failed\n");
      goto FAIL;
    }
    Elf64_Phdr phdr;
    if (fread(&phdr, sizeof(phdr), 1, elf) != 1) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: fread program header failed\n");
      goto FAIL;
    }
    if (phdr.p_type != PT_LOAD) continue;

    uint64_t size = phdr.p_memsz;
    uint64_t offset = phdr.p_paddr;  // ORIGIN in link.ld is zero

    POCL_MSG_PRINT_INFO("Copy %lx to %lx with size %lx\n",
                        (uint64_t)host_ptr + offset,
                        (uint64_t)kernel_start_addr + offset, size);
    if (fsa_copy_to_dev((uint64_t)kernel_start_addr + offset, host_ptr + offset,
                        size) != 0) {
      POCL_MSG_ERR("pocl_fsa_upload_kernel: device copy failed\n");
      goto FAIL;
    }
  }

  free(host_ptr);
  fclose(elf);
  return 0;

FAIL:
  free(host_ptr);
  fsa_free(kernel_start_addr);
  *kernel_dev_addr = 0;
  fclose(elf);
  return -1;
}

FsaCommandSubmitStatus pocl_fsa_submit_with_backpressure(
    pocl_fsa_submit_fn submit, void *context, FsaCompletionToken *token) {
  if (submit == nullptr || token == nullptr)
    return kFsaCommandSubmitInvalidArgument;
  *token = 0;
  while (true) {
    const FsaCommandSubmitStatus status = submit(context, token);
    if (status != kFsaCommandSubmitWouldBlock) return status;
    if (!fsa_hal_is_available()) {
      formosa_mark_unavailable();
      return kFsaCommandSubmitTransportError;
    }
    /* Copies keep their completion slots until a host thread retires them. */
    const cl_bool retired = formosa_retire_pending_copy();
    if (!retired) usleep(1000);
  }
}

cl_int pocl_fsa_wait_completion_result(FsaCompletionToken token,
                                       FsaCompletionResult *result) {
  if (token == 0) return CL_FAILED;
  FsaCompletionResult ignored_result = FSA_COMPLETION_RESULT_PENDING;
  if (result == nullptr) result = &ignored_result;
  const FsaCompletionWaitStatus wait_status =
      fsa_wait_completion(token, 0, result);
  if (wait_status == kFsaCompletionWaitTransportError ||
      *result == FSA_COMPLETION_RESULT_FIRMWARE_REBOOT) {
    formosa_mark_unavailable();
    return CL_DEVICE_NOT_AVAILABLE;
  }
  return wait_status == kFsaCompletionWaitSuccess ? CL_SUCCESS : CL_FAILED;
}

cl_int pocl_fsa_wait_completion(FsaCompletionToken token,
                                uintptr_t device_kernel_status_addr) {
  FsaCompletionResult result = FSA_COMPLETION_RESULT_PENDING;
  const cl_int wait_status = pocl_fsa_wait_completion_result(token, &result);
  if (wait_status != CL_SUCCESS) return wait_status;

  const bool result_is_okay = result == FSA_COMPLETION_RESULT_SUCCESS;
  const bool result_is_known = result == FSA_COMPLETION_RESULT_SUCCESS ||
                               result == kFsaKernelCompletionBadDimension ||
                               result == kFsaKernelCompletionException ||
                               result == kFsaKernelCompletionUnknownError;
  if (!result_is_known) {
    POCL_MSG_ERR("Unexpected kernel completion result %u\n", (unsigned)result);
  }

  uint64_t mcause = 0;
  uint64_t mepc = 0;
  uint64_t mtval = 0;
  if (device_kernel_status_addr != 0) {
    uint8_t status_raw[sizeof(FsaKernelStatus)];
    int err = fsa_copy_from_dev(device_kernel_status_addr, status_raw,
                                sizeof(status_raw));
    if (err != 0) {
      POCL_MSG_ERR("Failed to read kernel status from device (%d)\n", err);
      return fsa_hal_is_available() ? CL_FAILED : CL_DEVICE_NOT_AVAILABLE;
    }
    read_kernel_traps(status_raw, &mcause, &mepc, &mtval);

    switch (result) {
      case FSA_COMPLETION_RESULT_SUCCESS:
        break;
      case kFsaKernelCompletionBadDimension:
        POCL_MSG_ERR("Bad dimension\n");
        break;
      case kFsaKernelCompletionException:
        POCL_MSG_ERR(
            "\nException occurs:\n"
            "\tmcause: 0x%08lx\n"
            "\tmepc:   0x%08lx\n"
            "\tmtval:  0x%08lx\n",
            mcause, mepc, mtval);
        break;
      case kFsaKernelCompletionUnknownError:
      default:
        POCL_MSG_ERR(
            "Unknown error occurred in kernel execution\n"
            "\tmcause: 0x%08lx\n"
            "\tmepc:   0x%08lx\n"
            "\tmtval:  0x%08lx\n",
            mcause, mepc, mtval);
        break;
    }
  }

  if (!result_is_known) return CL_FAILED;
  return result_is_okay ? CL_SUCCESS : CL_FAILED;
}

static int exec(const char *cmd, std::ostream &out) {
  char buffer[128];
  auto pipe = popen(cmd, "r");
  if (!pipe) {
    return -1;
  }
  while (!feof(pipe)) {
    if (fgets(buffer, 128, pipe) != nullptr) out << buffer;
  }
  return pclose(pipe);
}

std::stringstream generate_command(std::vector<std::string> &args) {
  std::stringstream ss_cmd;
  for (const auto &arg : args) {
    ss_cmd << arg << " ";
  }
  return ss_cmd;
}

std::tuple<int, std::stringstream> compile_source(char *src_path,
                                                  const char *obj_path,
                                                  std::string clang_path,
                                                  std::string build_cflags) {
  int err;
  std::stringstream ss_cmd, ss_out;
  std::vector<std::string> args = {clang_path, build_cflags, src_path,
                                   "-c",       "-o",         obj_path};
  ss_cmd = generate_command(args);
  POCL_MSG_PRINT_LLVM("Running \"%s\"\n", ss_cmd.str().c_str());
  err = exec(ss_cmd.str().c_str(), ss_out);
  return std::make_tuple(err, std::move(ss_out));
}

int pocl_fsa_compile_program(formosa_program_data_t *program_data,
                             char *str_program_fsa_bin, char *compiler_options,
                             void *llvm_module, cl_context ctx) {
  int err;
  std::string llvm_path = FORMOSA_LLVM;
  std::string llvm_objdump_path = llvm_path + "/bin/llvm-objdump";
  std::string build_cflags = "-mcpu=formosa-gpgpu ";
  std::string extra_cflags = pocl_get_string_option("POCL_FORMOSA_CFLAGS", "");
  if (compiler_options != nullptr) {
    std::istringstream options(compiler_options);
    std::string option;
    while (options >> option) {
      if (option.rfind("-cl-std=", 0) != 0) build_cflags += option + " ";
    }
  }
  if (extra_cflags == "") {
    POCL_MSG_WARN(
        "Environment variable 'POCL_FORMOSA_CFLAGS' is not set, default to "
        "-O2\n");
    build_cflags += "-O2";
  } else {
    if (extra_cflags.find("-fsa-ics-first") != std::string::npos)
      build_cflags += " -Xclang -fsa-ics-first-cg ";
    build_cflags += extra_cflags;
  }

  std::string build_ldflags = "-lm ";
  std::string extra_ldflags =
      pocl_get_string_option("POCL_FORMOSA_LDFLAGS", "");
  if (extra_ldflags == "") {
    POCL_MSG_WARN(
        "Environment variable 'POCL_FORMOSA_LDFLAGS' is not set, default to "
        "-fuse-ld=lld -nostartfiles\n");
    build_ldflags += "-fuse-ld=lld -nostartfiles";
  } else {
    build_ldflags += extra_ldflags;
  }

  char bitcode_path[POCL_MAX_PATHNAME_LENGTH];
  err = pocl_mk_tempname(bitcode_path, "/tmp/pocl_formosa_program", ".bc",
                         nullptr);
  if (err != 0) return err;

  char elf_path[POCL_MAX_PATHNAME_LENGTH];
  memcpy(elf_path, str_program_fsa_bin, strlen(str_program_fsa_bin) + 1);

  {
    auto *llvm_context =
        static_cast<PoclLLVMContextData *>(ctx->llvm_context_data);
    POCL_LOCK(llvm_context->Lock);
    err = pocl_fsa_build_kernel(llvm_module, bitcode_path, program_data);
    POCL_UNLOCK(llvm_context->Lock);
  }
  if (err != CL_SUCCESS) return err;

  const char *default_clang = CLANGCC;
#ifdef FORMOSA_CLANG_PATH
  default_clang = FORMOSA_CLANG_PATH;
#endif
  std::string clang_path =
      pocl_get_string_option("FORMOSA_CLANG", default_clang);
  if (clang_path.empty() && !llvm_path.empty()) {
    clang_path = llvm_path + "/bin/clang";
  }

  char kernel_util_path[POCL_MAX_PATHNAME_LENGTH];
  char start_file_path[POCL_MAX_PATHNAME_LENGTH];
  char linker_script_path[POCL_MAX_PATHNAME_LENGTH];
  pocl_get_srcdir_or_datadir(kernel_util_path, "/lib/kernel", "",
                             "/formosa/kernel_util.cl");
  pocl_get_srcdir_or_datadir(start_file_path, "/lib/kernel", "",
                             "/formosa/start.S");
  pocl_get_srcdir_or_datadir(linker_script_path, "/lib/kernel", "",
                             "/formosa/link.ld");
  std::stringstream ss_out;

  // Link kernel program with predefined kernel functions and libprintf.a
  std::stringstream ss_cmd;
  std::vector<std::string> args = {clang_path,       build_cflags + " -fPIE ",
                                   start_file_path,  bitcode_path,
                                   kernel_util_path, build_ldflags,
                                   " -T ",           linker_script_path,
                                   " -Wl,-pie -o ",  elf_path};
  ss_cmd = generate_command(args);
  POCL_MSG_PRINT_LLVM("Running \"%s\"\n", ss_cmd.str().c_str());
  err = exec(ss_cmd.str().c_str(), ss_out);
  if (err != 0) {
    // err is a wait status, not an OpenCL error code.
    POCL_MSG_ERR("Linking the kernel program failed (status %d)\n%s\n", err,
                 ss_out.str().c_str());
    return CL_BUILD_PROGRAM_FAILURE;
  }

  if (POCL_DEBUGGING_ON) {
    std::string objdump_path(llvm_objdump_path);

    std::stringstream ss_cmd, ss_out;
    std::vector<std::string> args = {objdump_path, "-d", elf_path, ">",
                                     "program.dump"};
    ss_cmd = generate_command(args);
    POCL_MSG_PRINT_LLVM("Running \"%s\"\n", ss_cmd.str().c_str());
    err = exec(ss_cmd.str().c_str(), ss_out);
    if (err != 0) {
      POCL_MSG_ERR("Disassembling the kernel program failed (status %d)\n%s\n",
                   err, ss_out.str().c_str());
      return CL_BUILD_PROGRAM_FAILURE;
    }
  }
  return CL_SUCCESS;
}
