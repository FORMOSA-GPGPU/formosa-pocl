#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "CL/cl_ext.h"
#include "common.h"
#include "common_driver.h"
#include "config.h"
#include "formosa-hal/api.h"
#include "formosa-hal/hal.h"
#include "formosa-image.h"
#include "formosa-llvm-util.h"
#include "formosa-memory.h"
#include "formosa-util.h"
#include "pocl-formosa-internal.h"
#include "pocl_llvm.h"
#include "pocl_util.h"
#include "spirv_queries.h"

static const struct pocl_stack_remap_ops pocl_formosa_stack_remap_ops = {
    .set_kernel_stack_remap = pocl_formosa_set_kernel_stack_remap,
};

static const void *pocl_formosa_get_extension_ops(const char *extension_name) {
  if (extension_name == NULL) return NULL;

  if (strcmp(extension_name, CL_FORMOSA_STACK_REMAP_EXTENSION_NAME) == 0)
    return &pocl_formosa_stack_remap_ops;

  return NULL;
}

static cl_int formosa_copy_buf(void *data, pocl_mem_identifier *dst_mem_id,
                               cl_mem dst_buf, pocl_mem_identifier *src_mem_id,
                               cl_mem src_buf, size_t dst_offset,
                               size_t src_offset, size_t size);
cl_int pocl_formosa_alloc_subbuffer(cl_device_id device, cl_mem sub_buf);
void pocl_formosa_free_subbuffer(cl_device_id device, cl_mem sub_buf);
static cl_int formosa_submit_read_buf(void *data, void *__restrict__ host_ptr,
                                      pocl_mem_identifier *src_mem_id,
                                      cl_mem src_buf, size_t offset,
                                      size_t size, FsaCompletionToken *token);
static cl_int formosa_submit_write_buf(void *data,
                                       const void *__restrict__ host_ptr,
                                       pocl_mem_identifier *dst_mem_id,
                                       cl_mem dst_buf, size_t offset,
                                       size_t size, FsaCompletionToken *token);
static cl_int formosa_submit_copy_buf(
    void *data, pocl_mem_identifier *dst_mem_id, cl_mem dst_buf,
    pocl_mem_identifier *src_mem_id, cl_mem src_buf, size_t dst_offset,
    size_t src_offset, size_t size, FsaCompletionToken *token);

typedef struct {
  FsaKernelLaunchInfo info;
} formosa_kernel_submit_args_t;

static FsaCommandSubmitStatus formosa_submit_kernel(void *context,
                                                    FsaCompletionToken *token) {
  const formosa_kernel_submit_args_t *args =
      (const formosa_kernel_submit_args_t *)context;
  return fsa_cmd_start_kernel(&args->info, token);
}

static cl_int formosa_validate_host_pointer(const void *host_ptr, size_t size) {
  return host_ptr == NULL && size != 0 ? CL_INVALID_VALUE : CL_SUCCESS;
}

static void formosa_release_pending_staging(formosa_pending_copy_t *pending) {
  if (pending == NULL || pending->owned_staging == NULL) return;
  pocl_aligned_free(pending->owned_staging);
  pending->owned_staging = NULL;
}

static void formosa_init_subgroup_info(
    cl_device_id device, pocl_formosa_data_t *data,
    const FsaDeviceDescription *description) {
  data->subgroup_size = description->threads_per_warp;
  device->preferred_wg_size_multiple = data->subgroup_size;
  device->max_num_sub_groups =
      description->max_threads_per_work_group / data->subgroup_size;
}

static cl_int pocl_formosa_get_subgroup_info(
    cl_device_id device, cl_kernel kernel, unsigned program_device_i,
    cl_kernel_sub_group_info param_name, size_t input_value_size,
    const void *input_value, size_t param_value_size, void *param_value,
    size_t *param_value_size_ret) {
  (void)program_device_i;
  const pocl_formosa_data_t *data = device->data;
  const size_t width = data->subgroup_size;
  switch (param_name) {
    case CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE:
    case CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE: {
      POCL_RETURN_ERROR_ON(input_value == NULL ||
                               input_value_size < sizeof(size_t) ||
                               input_value_size > 3 * sizeof(size_t) ||
                               input_value_size % sizeof(size_t) != 0,
                           CL_INVALID_VALUE, "Invalid local work size array\n");
      const size_t *local = input_value;
      size_t count = 1;
      for (size_t i = 0; i < input_value_size / sizeof(size_t); ++i) {
        POCL_RETURN_ERROR_ON(
            local[i] == 0 || local[i] > device->max_work_item_sizes[i] ||
                local[i] > device->max_work_group_size / count,
            CL_INVALID_VALUE, "Local work size exceeds device limits\n");
        count *= local[i];
      }
      if (param_name == CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE)
        POCL_RETURN_GETINFO(size_t, width);
      POCL_RETURN_GETINFO(size_t, count / width + (count % width != 0));
    }
    case CL_KERNEL_LOCAL_SIZE_FOR_SUB_GROUP_COUNT: {
      POCL_RETURN_ERROR_ON(
          input_value == NULL || input_value_size != sizeof(size_t),
          CL_INVALID_VALUE, "Invalid subgroup count\n");
      POCL_RETURN_ERROR_ON(
          param_value != NULL && (param_value_size < sizeof(size_t) ||
                                  param_value_size > 3 * sizeof(size_t) ||
                                  param_value_size % sizeof(size_t) != 0),
          CL_INVALID_VALUE, "Invalid local work size output array\n");
      const size_t count = *(const size_t *)input_value;
      size_t local[3] = {0, 0, 0};
      if (count > 0 && count <= device->max_num_sub_groups) {
        local[0] = count * width;
        local[1] = local[2] = 1;
        const size_t *required = kernel->meta->reqd_wg_size;
        if (required[0] != 0 &&
            (required[0] != local[0] || required[1] != 1 || required[2] != 1))
          local[0] = local[1] = local[2] = 0;
      }
      const size_t dims =
          param_value == NULL ? 3 : param_value_size / sizeof(size_t);
      POCL_RETURN_GETINFO_ARRAY(size_t, dims, local);
    }
    default:
      return CL_INVALID_VALUE;
  }
}

void pocl_formosa_init_device_ops(struct pocl_device_ops *ops) {
  ops->device_name = "formosa";
  ops->build_hash = pocl_formosa_build_hash;
  ops->probe = pocl_formosa_probe;
  ops->init = pocl_formosa_init;
  ops->get_subgroup_info_ext = pocl_formosa_get_subgroup_info;
  ops->uninit = pocl_formosa_uninit;
  ops->reinit = pocl_formosa_reinit;

  ops->init_context = pocl_formosa_init_context;
  ops->free_context = pocl_formosa_free_context;

  ops->run = pocl_formosa_run;
  ops->run_native = NULL;

  ops->alloc_mem_obj = pocl_formosa_alloc_mem_obj;
  ops->free = pocl_formosa_free;
  ops->alloc_subbuffer = pocl_formosa_alloc_subbuffer;
  ops->free_subbuffer = pocl_formosa_free_subbuffer;

  ops->init_build = pocl_formosa_init_build;
  ops->build_source = pocl_driver_build_source;
  ops->link_program = pocl_driver_link_program;
  ops->build_binary = pocl_driver_build_binary;
  ops->count_kernels = pocl_driver_count_kernels;
  ops->setup_metadata = pocl_driver_setup_metadata;
  ops->supports_binary = pocl_driver_supports_binary;
  ops->build_builtin = pocl_driver_build_opencl_builtins;

  ops->post_build_program = pocl_formosa_post_build_program;
  ops->free_program = pocl_formosa_free_program;

  ops->create_kernel = pocl_formosa_create_kernel;
  ops->free_kernel = pocl_formosa_free_kernel;

  ops->submit = pocl_formosa_submit;
  ops->join = pocl_formosa_join;
  ops->flush = pocl_formosa_flush;
  ops->notify = pocl_formosa_notify;
  ops->broadcast = pocl_broadcast;
  ops->get_synchronized_timestamps = pocl_driver_get_synchronized_timestamps;

  ops->read = pocl_formosa_read;
  ops->write = pocl_formosa_write;
  ops->copy = pocl_formosa_copy;
  ops->memfill = pocl_formosa_memfill;
  ops->map_mem = pocl_formosa_map_mem;
  ops->unmap_mem = pocl_formosa_unmap_mem;
  ops->copy_image_rect = pocl_formosa_copy_image_rect;
  ops->write_image_rect = pocl_formosa_write_image_rect;
  ops->read_image_rect = pocl_formosa_read_image_rect;
  ops->map_image = pocl_formosa_map_image;
  ops->unmap_image = pocl_formosa_unmap_image;
  ops->fill_image = pocl_formosa_fill_image;

  ops->get_mapping_ptr = pocl_formosa_get_mapping_ptr;
  ops->free_mapping_ptr = pocl_driver_free_mapping_ptr;

  ops->get_extension_ops = pocl_formosa_get_extension_ops;
}

/*
 * Formosa stores an opaque host-side formosa_buffer_data_t in mem_ptr.  The
 * actual buffer payload lives in device memory at buf_address, so the generic
 * pocl_driver_copy() (which memcpy()s mem_ptr) cannot be used here.
 *
 * The unified HAL command is submitted through the firmware command stream.
 * The scheduler uses the submit_* variants below so completion is reported
 * by the event adapter rather than by this low-level callback.
 */
static cl_int formosa_copy_buf(void *data, pocl_mem_identifier *dst_mem_id,
                               cl_mem dst_buf, pocl_mem_identifier *src_mem_id,
                               cl_mem src_buf, size_t dst_offset,
                               size_t src_offset, size_t size) {
  (void)data;
  (void)dst_buf;
  (void)src_buf;

  formosa_memory_copy_addresses_t addresses = {};
  cl_int err = formosa_memory_resolve_copy_addresses(
      dst_mem_id, src_mem_id, dst_offset, src_offset, size, &addresses);
  if (err != CL_SUCCESS) return err;

  return formosa_memory_copy(kFsaMemoryDomainDevice, addresses.src_addr,
                             kFsaMemoryDomainDevice, addresses.dst_addr, size);
}

static cl_int formosa_submit_copy_buf(
    void *data, pocl_mem_identifier *dst_mem_id, cl_mem dst_buf,
    pocl_mem_identifier *src_mem_id, cl_mem src_buf, size_t dst_offset,
    size_t src_offset, size_t size, FsaCompletionToken *token) {
  (void)data;
  (void)dst_buf;
  (void)src_buf;
  formosa_memory_copy_addresses_t addresses = {};
  cl_int err = formosa_memory_resolve_copy_addresses(
      dst_mem_id, src_mem_id, dst_offset, src_offset, size, &addresses);
  if (err != CL_SUCCESS) return err;
  return formosa_memory_submit_copy(kFsaMemoryDomainDevice, addresses.src_addr,
                                    kFsaMemoryDomainDevice, addresses.dst_addr,
                                    size, token);
}

static cl_int formosa_submit_read_buf(void *data, void *__restrict__ host_ptr,
                                      pocl_mem_identifier *src_mem_id,
                                      cl_mem src_buf, size_t offset,
                                      size_t size, FsaCompletionToken *token) {
  (void)data;
  (void)src_buf;
  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(src_mem_id, offset, size,
                                                     &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(host_ptr, size);
  if (err != CL_SUCCESS) return err;
  return formosa_memory_submit_copy(kFsaMemoryDomainDevice, device_addr,
                                    kFsaMemoryDomainHost, (uintptr_t)host_ptr,
                                    size, token);
}

static cl_int formosa_submit_write_buf(void *data,
                                       const void *__restrict__ host_ptr,
                                       pocl_mem_identifier *dst_mem_id,
                                       cl_mem dst_buf, size_t offset,
                                       size_t size, FsaCompletionToken *token) {
  (void)data;
  (void)dst_buf;
  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(dst_mem_id, offset, size,
                                                     &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(host_ptr, size);
  if (err != CL_SUCCESS) return err;
  return formosa_memory_submit_copy(kFsaMemoryDomainHost, (uintptr_t)host_ptr,
                                    kFsaMemoryDomainDevice, device_addr, size,
                                    token);
}

/* Keep the generic device-op ABI usable for callers that invoke ops->copy
 * directly.  The Formosa scheduler uses formosa_copy_buf() so it can report
 * the error through the command event. */
void pocl_formosa_copy(void *data, pocl_mem_identifier *dst_mem_id,
                       cl_mem dst_buf, pocl_mem_identifier *src_mem_id,
                       cl_mem src_buf, size_t dst_offset, size_t src_offset,
                       size_t size) {
  cl_int err = formosa_copy_buf(data, dst_mem_id, dst_buf, src_mem_id, src_buf,
                                dst_offset, src_offset, size);
  if (err != CL_SUCCESS) POCL_MSG_ERR("pocl_formosa_copy: failed (%d)\n", err);
}

/**************************
 * Probe & Initialization *
 **************************/

static cl_bool formosa_available = CL_TRUE;
static cl_device_id formosa_owned_device = NULL;
static cl_bool formosa_atexit_registered = CL_FALSE;
static char *formosa_build_hash = "formosa-riscv64-unknown-unknwon-elf";
static void formosa_finish_fn(void);

void formosa_mark_unavailable(void) { formosa_available = CL_FALSE; }

static cl_int formosa_hal_error(cl_int fallback) {
  if (!fsa_hal_is_available()) {
    formosa_mark_unavailable();
    return CL_DEVICE_NOT_AVAILABLE;
  }
  return fallback;
}

// atexit function to cleanup formosa device
static void formosa_finish_fn(void) {
  if (formosa_owned_device != NULL)
    (void)pocl_formosa_uninit(0, formosa_owned_device);
}

unsigned int pocl_formosa_probe(struct pocl_device_ops *ops) {
  int err = fsa_probe();
  if (err != 0) {
    formosa_mark_unavailable();
    return 0;
  }
  return strncmp(ops->device_name, "formosa", 7) == 0;
}

char *pocl_formosa_build_hash(cl_device_id device) {
  char *res = (char *)calloc(strlen(formosa_build_hash) + 1, sizeof(char));
  strncpy(res, formosa_build_hash, strlen(formosa_build_hash));
  return res;
}

cl_int pocl_formosa_init(unsigned j, cl_device_id device,
                         const char *parameters) {
  pocl_formosa_data_t *dd;
  FsaDeviceDescription description = {};

  assert(device->data == NULL);

  pocl_init_default_device_infos(device, FORMOSA_DEVICE_EXTENSIONS);
  device->features = FORMOSA_DEVICE_FEATURES_30;

  if (strstr(FORMOSA_DEVICE_EXTENSIONS, "cl_khr_kernel_clock") != NULL) {
    device->kernel_clock_caps = CL_DEVICE_KERNEL_CLOCK_SCOPE_DEVICE_KHR |
                                CL_DEVICE_KERNEL_CLOCK_SCOPE_WORK_GROUP_KHR |
                                CL_DEVICE_KERNEL_CLOCK_SCOPE_SUB_GROUP_KHR;
  }

  SETUP_DEVICE_CL_VERSION(device, FORMOSA_DEVICE_CL_VERSION_MAJOR,
                          FORMOSA_DEVICE_CL_VERSION_MINOR);

  dd = (pocl_formosa_data_t *)calloc(1, sizeof(pocl_formosa_data_t));
  if (dd == NULL) {
    return CL_OUT_OF_HOST_MEMORY;
  }

  device->vendor = "CASLab";
  device->long_name = "Formosa Open RISC-V ML-Oriented SIMT Architecture";
  device->short_name = "FORMOSA";
  device->vendor_id = 0;
  device->type = CL_DEVICE_TYPE_GPU;

  device->spmd = CL_TRUE;
  device->run_workgroup_pass = CL_FALSE;
  device->execution_capabilities = CL_EXEC_KERNEL;
  device->autolocals_to_args = POCL_AUTOLOCALS_TO_ARGS_ALWAYS;
  device->device_alloca_locals = CL_FALSE;
  device->device_side_printf = CL_TRUE;
  device->printf_buffer_size = PRINTF_BUFFER_SIZE * 1024;
  device->has_64bit_long = CL_TRUE;

  device->address_bits = 64;
  device->llvm_target_triplet = "riscv64-unknown-unknown-elf";
  device->llvm_abi = "lp64";
  device->llvm_cpu = "formosa-gpgpu";
  device->kernellib_name = "kernel-riscv64-formosa";
  device->kernellib_fallback_name = NULL;
  device->kernellib_subdir = "formosa";

  device->image_support = CL_TRUE;
  device->max_read_write_image_args = 0;

#if defined(ENABLE_SPIRV)
  device->supported_spir_v_versions =
      "SPIR-V_1.5 SPIR-V_1.4 SPIR-V_1.3 SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0";
  device->supported_spirv_extensions =
      "+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_shader_clock";
#endif

  pocl_setup_opencl_c_with_version(device);
  pocl_setup_features_with_version(device);
  pocl_setup_extensions_with_version(device);
  pocl_setup_ils_with_version(device);
  pocl_setup_builtin_kernels_with_version(device);
  pocl_setup_spirv_queries(device);

  dd->context_ref_count = 0;

  POCL_INIT_LOCK(dd->compile_lock);
  POCL_INIT_LOCK(dd->cq_lock);
  POCL_INIT_LOCK(dd->copy_lock);

  device->data = dd;
  device->available = &formosa_available;

  formosa_available = CL_TRUE;

  int err = fsa_hal_init(&description);
  if (err != 0) {
    formosa_available = CL_FALSE;
    POCL_DESTROY_LOCK(dd->compile_lock);
    POCL_DESTROY_LOCK(dd->cq_lock);
    POCL_DESTROY_LOCK(dd->copy_lock);
    POCL_MEM_FREE(dd);
    device->data = NULL;
    POCL_MSG_ERR("pocl_formosa_init: HAL initialization failed (%d)\n", err);
    return CL_DEVICE_NOT_AVAILABLE;
  }

  const size_t max_work_group_size =
      (size_t)description.max_threads_per_work_group;
  device->global_mem_cache_type = CL_READ_WRITE_CACHE;
  device->global_mem_cacheline_size = description.cache_line_size;
  device->global_mem_cache_size = description.cache_size;
  device->global_mem_size = description.global_mem_size;
  device->max_mem_alloc_size = description.max_allocation_size;
  device->local_mem_type = CL_LOCAL;
  device->max_constant_buffer_size = 64 * 1024;
  device->local_mem_size = description.local_mem_size_per_core;
  device->max_work_group_size = max_work_group_size;
  device->max_work_item_sizes[0] = max_work_group_size;
  device->max_work_item_sizes[1] = max_work_group_size;
  device->max_work_item_sizes[2] = max_work_group_size;
  device->max_compute_units = description.num_cores;
  device->mem_base_addr_align = MAX_EXTENDED_ALIGNMENT;

  formosa_init_subgroup_info(device, dd, &description);
  formosa_owned_device = device;
  if (!formosa_atexit_registered) {
    atexit(formosa_finish_fn);
    formosa_atexit_registered = CL_TRUE;
  }

  return CL_SUCCESS;
}

cl_int pocl_formosa_uninit(unsigned j, cl_device_id device) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return CL_SUCCESS;
  if (formosa_owned_device == device) formosa_owned_device = NULL;

  while (dd->copy_pending != NULL) {
    formosa_pending_copy_t *pending = dd->copy_pending;
    dd->copy_pending = pending->next;
    (void)fsa_release_completion(pending->token);
    formosa_release_pending_staging(pending);
    POCL_MEM_FREE(pending);
  }
  dd->copy_pending_tail = NULL;

  POCL_DESTROY_LOCK(dd->compile_lock);
  POCL_DESTROY_LOCK(dd->cq_lock);
  POCL_DESTROY_LOCK(dd->copy_lock);
  if (fsa_hal_cleanup() != 0) {
    POCL_MSG_ERR("pocl_formosa_uninit: HAL cleanup failed\n");
  }
  POCL_MEM_FREE(device->data);
  device->data = NULL;
  return CL_SUCCESS;
}

cl_int pocl_formosa_reinit(unsigned j, cl_device_id device,
                           const char *parameters) {
  pocl_formosa_data_t *dd;
  FsaDeviceDescription description = {};

  assert(device->data == NULL);

  dd = (pocl_formosa_data_t *)calloc(1, sizeof(pocl_formosa_data_t));
  if (dd == NULL) {
    return CL_OUT_OF_HOST_MEMORY;
  }

  POCL_INIT_LOCK(dd->compile_lock);
  POCL_INIT_LOCK(dd->cq_lock);
  POCL_INIT_LOCK(dd->copy_lock);

  int err = fsa_hal_init(&description);
  if (err != 0) {
    formosa_available = CL_FALSE;
    POCL_DESTROY_LOCK(dd->compile_lock);
    POCL_DESTROY_LOCK(dd->cq_lock);
    POCL_DESTROY_LOCK(dd->copy_lock);
    POCL_MEM_FREE(dd);
    POCL_MSG_ERR("pocl_formosa_reinit: HAL initialization failed (%d)\n", err);
    return CL_DEVICE_NOT_AVAILABLE;
  }

  formosa_init_subgroup_info(device, dd, &description);
  device->data = dd;
  formosa_available = CL_TRUE;
  formosa_owned_device = device;
  if (!formosa_atexit_registered) {
    atexit(formosa_finish_fn);
    formosa_atexit_registered = CL_TRUE;
  }
  return CL_SUCCESS;
}

static size_t formosa_subgroup_scratch_size(
    cl_device_id device, const formosa_kernel_layout_t *layout) {
  return layout->uses_subgroup_scratch
             ? device->max_work_group_size * sizeof(cl_ulong)
             : 0;
}

/* Read the file at path into a buffer allocated to its size. Returns NULL on
 * failure. */
static char *formosa_read_elf(const char *path, uint64_t *size_out) {
  FILE *f = fopen(path, "rb");
  if (f == NULL) return NULL;
  long size = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
  char *elf = size > 0 && fseek(f, 0, SEEK_SET) == 0 ? malloc(size) : NULL;
  if (elf != NULL && fread(elf, 1, size, f) != (size_t)size) {
    free(elf);
    elf = NULL;
  }
  fclose(f);
  if (elf != NULL) *size_out = size;
  return elf;
}

/* Make pdata's image match the program's cached ELF, then submit the kernel
 * with its entry and trampoline PCs. The caller holds compile_lock. The file is
 * read on every launch, as the target branch does, and uploaded only when it
 * differs from pdata's image: another build with the same hash may have
 * rewritten it. A failed read or upload fails this launch, as on the target
 * branch; an uploaded image is kept, and the next launch reads the file again.
 * A replaced image is freed at once; the next device command that
 * could reuse its memory starts with a copy, which waits for submitted kernels
 * to drain. */
static cl_int formosa_upload_and_submit(cl_kernel kernel, cl_uint device_i,
                                        formosa_program_data_t *pdata,
                                        formosa_kernel_submit_args_t *args,
                                        FsaCompletionToken *token) {
  char path[POCL_MAX_PATHNAME_LENGTH];
  if (pocl_fsa_get_elf_name(kernel->program, device_i, path) != 0) {
    POCL_MSG_ERR("pocl_formosa_run: failed to resolve kernel ELF path\n");
    return CL_INVALID_PROGRAM_EXECUTABLE;
  }
  POCL_MSG_PRINT_INFO("elf path: %s\n", path);

  uint64_t elf_size = 0;
  char *elf = formosa_read_elf(path, &elf_size);
  if (elf == NULL) {
    POCL_MSG_ERR("pocl_formosa_run: kernel upload failed\n");
    return formosa_hal_error(CL_OUT_OF_RESOURCES);
  }
  if (pdata->image_addr != 0 &&
      (elf_size != pdata->elf_size || memcmp(elf, pdata->elf, elf_size))) {
    if (fsa_free((void *)(uintptr_t)pdata->image_addr) != 0)
      POCL_MSG_ERR("pocl_formosa_run: image free failed\n");
    pdata->image_addr = 0;
  }
  if (pdata->image_addr == 0) {
    free(pdata->elf);
    pdata->elf = elf;
    pdata->elf_size = elf_size;
    elf = NULL;
    pocl_fsa_upload_kernel(pdata->elf, pdata->elf_size, &pdata->image_addr);
  }
  free(elf);
  if (pdata->image_addr == 0) {
    POCL_MSG_ERR("pocl_formosa_run: kernel upload failed\n");
    return formosa_hal_error(CL_OUT_OF_RESOURCES);
  }

  /* _start is placed at .org 0x0 — address 0 is valid. UINT64_MAX means
   * lookup failure. */
  uint64_t start_off =
      pocl_fsa_get_symbol_pc(pdata->elf, pdata->elf_size, "_start");
  if (start_off == UINT64_MAX) {
    POCL_MSG_ERR("pocl_formosa_run: _start symbol not found in kernel ELF\n");
    return CL_INVALID_PROGRAM_EXECUTABLE;
  }
  args->info.kernel_entry = start_off + pdata->image_addr;
  POCL_MSG_PRINT_INFO("entry_pc: %lx\n", args->info.kernel_entry);

  /* <kernel>_wrapper writes the work-item CSRs the kernel reads, if any,
   * and runs <kernel>_trampolined. */
  char *trampoline_name = malloc(strlen(kernel->name) + sizeof("_wrapper"));
  if (trampoline_name == NULL) return CL_OUT_OF_HOST_MEMORY;
  sprintf(trampoline_name, "%s_wrapper", kernel->name);
  uint64_t tramp_off =
      pocl_fsa_get_symbol_pc(pdata->elf, pdata->elf_size, trampoline_name);
  if (tramp_off == UINT64_MAX) {
    POCL_MSG_ERR("pocl_formosa_run: trampoline symbol %s not found\n",
                 trampoline_name);
    free(trampoline_name);
    return CL_INVALID_PROGRAM_EXECUTABLE;
  }
  free(trampoline_name);
  args->info.kernel_trampoline = tramp_off + pdata->image_addr;
  POCL_MSG_PRINT_INFO("trampoline_pc: %lx\n", args->info.kernel_trampoline);

  if (pocl_fsa_submit_with_backpressure(formosa_submit_kernel, (void *)args,
                                        token) != kFsaCommandSubmitAccepted) {
    POCL_MSG_ERR("pocl_formosa_run: kernel launch failed\n");
    return formosa_hal_error(CL_OUT_OF_RESOURCES);
  }
  return CL_SUCCESS;
}

/* Execute an NDRange on Formosa. Returns an OpenCL error code; does not
 * update the command event (the Formosa scheduler does that). */
static cl_int formosa_run_kernel(void *data, _cl_command_node *cmd) {
  pocl_formosa_data_t *dd;
  cl_uint device_i = cmd->program_device_i;
  cl_kernel kernel = cmd->command.run.kernel;
  cl_program program = kernel->program;
  pocl_kernel_metadata_t *meta = kernel->meta;
  struct pocl_context *pc = &cmd->command.run.pc;
  cl_int errcode = CL_SUCCESS;
  int err = 0;

  uint8_t *host_kargs_base_ptr = NULL;
  void *device_args_buffer_addr = NULL;
  void *device_kernel_status_addr = NULL;
  void *device_image_descriptors = NULL;
  void *device_printf_buffer_addr = NULL;
  void *device_printf_position_addr = NULL;
  char *host_printf_buffer = NULL;

  uint32_t num_groups = 1;
  uint32_t group_size = 1;
  for (uint32_t i = 0; i < pc->work_dim; ++i) {
    num_groups *= pc->num_groups[i];
    group_size *= pc->local_size[i];
  }
  if (num_groups == 0 || group_size == 0) return CL_SUCCESS;

  assert(data != NULL);
  dd = (pocl_formosa_data_t *)data;

  formosa_program_data_t *pdata =
      (formosa_program_data_t *)program->data[device_i];
  formosa_kernel_data_t *kdata =
      (formosa_kernel_data_t *)meta->devices[device_i].driver_data;
  if (pdata == NULL || kdata == NULL || pdata->kernel_layouts == NULL) {
    errcode = CL_INVALID_PROGRAM_EXECUTABLE;
    goto FAIL;
  }
  const formosa_kernel_layout_t *layout =
      &pdata->kernel_layouts[kdata->kernel_id];
  if (layout->num_args != (size_t)meta->num_args + meta->num_locals) {
    POCL_MSG_ERR(
        "pocl_formosa_run: kernel argument layout does not match metadata\n");
    errcode = CL_INVALID_PROGRAM_EXECUTABLE;
    goto FAIL;
  }

  const uint32_t ptr_size = 8;
  const uint32_t word_size = 8;
  /* Firmware consumes a kernarg prefix when this launch uses device-side
   * printf. pocl_context.printf_* is host-kernel state and is not the
   * Formosa launch option. */
  const size_t printf_meta_size = pdata->arg_buffer_offset;
  const uint32_t has_printf_meta = printf_meta_size != 0;

  // kernel arguments buffer size
  // it contains:
  // 0. optional PoCL device-side printf metadata consumed by firmware/CP
  // 1. local memory size (8 bytes)
  // 2. other arguments
  size_t kargs_buffer_size = printf_meta_size + layout->size;
  size_t image_count = 0;

  for (int i = 0; i < meta->num_args; ++i) {
    if (meta->arg_info[i].type == POCL_ARG_TYPE_IMAGE) ++image_count;
  }

  // allocate arguments host buffer
  host_kargs_base_ptr = (uint8_t *)malloc(kargs_buffer_size);
  if (host_kargs_base_ptr == NULL) {
    errcode = CL_OUT_OF_HOST_MEMORY;
    goto FAIL;
  }
  memset(host_kargs_base_ptr, 0, kargs_buffer_size);

  // Align each local block to MAX_EXTENDED_ALIGNMENT: the explicit __local
  // arguments first, then the automatic locals.
  uint64_t local_mem_size = formosa_subgroup_scratch_size(cmd->device, layout);
  for (size_t i = 0; i < layout->num_args; ++i) {
    size_t block_size;
    if (i < meta->num_args) {
      if (!ARG_IS_LOCAL(meta->arg_info[i])) continue;
      block_size = cmd->command.run.arguments[i].size;
    } else {
      block_size = meta->local_sizes[i - meta->num_args];
    }
    uint64_t local_mem_offset =
        pocl_align_value(local_mem_size, MAX_EXTENDED_ALIGNMENT);
    memcpy(host_kargs_base_ptr + printf_meta_size + layout->args[i].offset,
           &local_mem_offset, word_size);
    local_mem_size = local_mem_offset + block_size;
  }
  memcpy(host_kargs_base_ptr + printf_meta_size, &local_mem_size, word_size);

  if (local_mem_size > cmd->device->local_mem_size) {
    POCL_MSG_ERR("pocl_formosa_run: kernel needs %" PRIu64
                 " bytes of local memory, the device has %" PRIu64 "\n",
                 local_mem_size, (uint64_t)cmd->device->local_mem_size);
    errcode = CL_OUT_OF_RESOURCES;
    goto FAIL;
  }

  // check occupancy
  uint64_t available_local_mem = 0;
  err =
      fsa_hal_check_occupancy(group_size, local_mem_size, &available_local_mem);
  if (err != 0) {
    POCL_MSG_ERR(
        "pocl_formosa_run: occupancy check failed "
        "(group_size=%" PRIu32 ", local_mem_size=%" PRIu64
        ", available_local_mem=%" PRIu64 ")\n",
        group_size, local_mem_size, available_local_mem);
    errcode = formosa_hal_error(CL_INVALID_WORK_GROUP_SIZE);
    goto FAIL;
  }

  // allocate kernel arguments buffer
  formosa_buffer_data_t fsa_kargs_buffer;
  memset(&fsa_kargs_buffer, 0, sizeof(formosa_buffer_data_t));
  // Keep the raw allocation for free(), and align the uploaded buffer itself.
  // A byval object's ABI alignment can exceed the HAL allocator's cache line.
  err = fsa_malloc(&device_args_buffer_addr,
                   kargs_buffer_size + layout->alignment - 1);
  if (err != 0) {
    POCL_MSG_ERR("pocl_formosa_run: device kargs allocation failed\n");
    errcode = CL_OUT_OF_RESOURCES;
    goto FAIL;
  }
  if (image_count != 0) {
    err = fsa_malloc(&device_image_descriptors,
                     image_count * sizeof(dev_image_t));
    if (err != 0) {
      errcode = CL_OUT_OF_RESOURCES;
      goto FAIL;
    }
  }
  err = fsa_malloc(&device_kernel_status_addr, sizeof(FsaKernelStatus));
  if (err != 0) {
    POCL_MSG_ERR("pocl_formosa_run: device kernel status allocation failed\n");
    errcode = CL_OUT_OF_RESOURCES;
    goto FAIL;
  }
  if (has_printf_meta) {
    err =
        fsa_malloc(&device_printf_buffer_addr, cmd->device->printf_buffer_size);
    if (err != 0) {
      POCL_MSG_ERR(
          "pocl_formosa_run: device printf buffer allocation failed\n");
      errcode = CL_OUT_OF_RESOURCES;
      goto FAIL;
    }
    POCL_MSG_PRINT_INFO(
        "Device printf buffer allocated at address %p with size %zu "
        "bytes\n",
        device_printf_buffer_addr, cmd->device->printf_buffer_size);
    err = fsa_malloc(&device_printf_position_addr, sizeof(uint32_t));
    if (err != 0) {
      POCL_MSG_ERR(
          "pocl_formosa_run: device printf position allocation failed\n");
      errcode = CL_OUT_OF_RESOURCES;
      goto FAIL;
    }
  }
  fsa_kargs_buffer.buf_address =
      ((uint64_t)device_args_buffer_addr + layout->alignment - 1) &
      ~(uint64_t)(layout->alignment - 1);
  fsa_kargs_buffer.buf_size = kargs_buffer_size;

  // write arguments
  if (has_printf_meta) {
    FsaKernelDispatchPrintfMeta printf_meta = {
        .printf_buffer = (uint64_t)device_printf_buffer_addr,
        .printf_buffer_position = (uint64_t)device_printf_position_addr,
        .printf_buffer_capacity = (uint32_t)cmd->device->printf_buffer_size,
        .reserved = 0,
    };
    memcpy(host_kargs_base_ptr, &printf_meta, sizeof(printf_meta));

    uint32_t zero_printf_position = 0;
    err = fsa_copy_to_dev((uintptr_t)device_printf_position_addr,
                          &zero_printf_position, sizeof(zero_printf_position));
    if (err != 0) {
      POCL_MSG_ERR("pocl_formosa_run: device printf position reset failed\n");
      errcode = formosa_hal_error(CL_OUT_OF_RESOURCES);
      goto FAIL;
    }
  }

  size_t image_index = 0;
  for (int i = 0; i < meta->num_args; ++i) {
    struct pocl_argument *al = &(cmd->command.run.arguments[i]);
    size_t host_args_offset = printf_meta_size + layout->args[i].offset;
    if (ARG_IS_LOCAL(meta->arg_info[i])) {
      continue;  // local memory offsets are written above
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_POINTER) {
      if (al->value == NULL) {
        memset(host_kargs_base_ptr + host_args_offset, 0,
               ptr_size);  // NULL pointer value
      } else {
        cl_mem m = (*(cl_mem *)(al->value));
        formosa_buffer_data_t *buf_data =
            (formosa_buffer_data_t *)m->device_ptrs[cmd->device->global_mem_id]
                .mem_ptr;
        if (buf_data == NULL) {
          POCL_MSG_ERR(
              "pocl_formosa_run: buffer argument has no device allocation\n");
          errcode = CL_INVALID_MEM_OBJECT;
          goto FAIL;
        }
        uint64_t dev_mem_addr = buf_data->buf_address + al->offset;
        memcpy(host_kargs_base_ptr + host_args_offset, &dev_mem_addr,
               ptr_size);  // pointer value
      }
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_IMAGE) {
      if (al->value == NULL) {
        errcode = CL_INVALID_KERNEL_ARGS;
        goto FAIL;
      }
      cl_mem image = *(cl_mem *)al->value;
      cl_mem backing = image;
      IMAGE1D_TO_BUFFER(backing);
      formosa_buffer_data_t *buffer =
          (formosa_buffer_data_t *)backing
              ->device_ptrs[cmd->device->global_mem_id]
              .mem_ptr;
      if (buffer == NULL) {
        errcode = CL_INVALID_MEM_OBJECT;
        goto FAIL;
      }
      dev_image_t descriptor = {0};
      pocl_fill_dev_image_t(&descriptor, al, cmd->device);
      descriptor._data = (void *)(uintptr_t)buffer->buf_address;
      uint64_t descriptor_addr = (uintptr_t)device_image_descriptors +
                                 image_index++ * sizeof(descriptor);
      err = fsa_copy_to_dev(descriptor_addr, &descriptor, sizeof(descriptor));
      if (err != 0) {
        errcode = formosa_hal_error(CL_OUT_OF_RESOURCES);
        goto FAIL;
      }
      memcpy(host_kargs_base_ptr + host_args_offset, &descriptor_addr,
             ptr_size);
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_SAMPLER) {
      if (al->value == NULL) {
        errcode = CL_INVALID_KERNEL_ARGS;
        goto FAIL;
      }
      dev_sampler_t sampler;
      pocl_fill_dev_sampler_t(&sampler, al);
      memcpy(host_kargs_base_ptr + host_args_offset, &sampler, ptr_size);
    } else {
      // Scalar and by-value aggregate arguments contain their bytes inline.
      if (al->value == NULL) {
        POCL_MSG_ERR("pocl_formosa_run: missing scalar kernel argument\n");
        errcode = CL_INVALID_KERNEL_ARGS;
        goto FAIL;
      }
      if (al->size != layout->args[i].size) {
        POCL_MSG_ERR(
            "pocl_formosa_run: kernel argument %d has incorrect size\n", i);
        errcode = CL_INVALID_KERNEL_ARGS;
        goto FAIL;
      }
      memcpy(host_kargs_base_ptr + host_args_offset, al->value,
             al->size);  // scalar value
    }
  }

  // upload kernel arguments buffer
  err = fsa_copy_to_dev(fsa_kargs_buffer.buf_address, host_kargs_base_ptr,
                        kargs_buffer_size);
  if (err != 0) {
    POCL_MSG_ERR("pocl_formosa_run: kernel argument copy to device failed\n");
    errcode = formosa_hal_error(CL_OUT_OF_RESOURCES);
    goto FAIL;
  }

  // release argument host buffer
  free(host_kargs_base_ptr);
  host_kargs_base_ptr = NULL;

  // launch kernel execution
  FsaCompletionToken token = 0;
  formosa_kernel_submit_args_t submit_args;
  memset(&submit_args, 0, sizeof(submit_args));
  if (pc->work_dim < 1 || pc->work_dim > 3 || local_mem_size > UINT32_MAX) {
    POCL_MSG_ERR("pocl_formosa_run: launch geometry does not fit descriptor\n");
    errcode = CL_INVALID_WORK_DIMENSION;
    goto FAIL;
  }
  submit_args.info.struct_size = sizeof(submit_args.info);
  submit_args.info.dimensions = pc->work_dim;
  for (cl_uint dim = 0; dim < pc->work_dim; ++dim) {
    if (pc->local_size[dim] > UINT32_MAX || pc->num_groups[dim] > UINT32_MAX) {
      POCL_MSG_ERR("pocl_formosa_run: launch geometry exceeds descriptor\n");
      errcode = CL_INVALID_WORK_GROUP_SIZE;
      goto FAIL;
    }
    submit_args.info.local_size[dim] = (uint32_t)pc->local_size[dim];
    submit_args.info.num_groups[dim] = (uint32_t)pc->num_groups[dim];
    submit_args.info.global_offset[dim] = pc->global_offset[dim];
  }
  submit_args.info.local_mem_size = (uint32_t)local_mem_size;
  submit_args.info.has_printf_meta = has_printf_meta;
  submit_args.info.enable_stack_remap =
      pocl_formosa_kernel_stack_remap_enabled(kernel, cmd->device) ? 1u : 0u;
  submit_args.info.kernarg_address = fsa_kargs_buffer.buf_address;
  submit_args.info.kernel_status = (FsaDeviceAddress)device_kernel_status_addr;
  /* Names the command in the simulator's device trace. */
  submit_args.info.label = kernel->name;
  // Upload the program image once; launches share it, so globals persist.
  // The lock is held until the kernel is submitted, so no other launch can
  // free this program's image or ELF before then.
  POCL_LOCK(dd->compile_lock);
  errcode =
      formosa_upload_and_submit(kernel, device_i, pdata, &submit_args, &token);
  POCL_UNLOCK(dd->compile_lock);
  if (errcode != CL_SUCCESS) goto FAIL;

  /* Wait for execution to complete; terminal wait releases the token. */
  errcode =
      pocl_fsa_wait_completion(token, (uintptr_t)device_kernel_status_addr);
  if (errcode != CL_SUCCESS) {
    POCL_MSG_ERR("pocl_formosa_run: kernel execution failed\n");
    if (errcode == CL_DEVICE_NOT_AVAILABLE) formosa_mark_unavailable();
    goto FAIL;
  }

  if (has_printf_meta) {
    uint32_t printf_position = 0;
    err = fsa_copy_from_dev((uintptr_t)device_printf_position_addr,
                            &printf_position, sizeof(printf_position));
    if (err != 0) {
      POCL_MSG_ERR(
          "pocl_formosa_run: reading printf position from device failed\n");
      errcode = formosa_hal_error(CL_OUT_OF_RESOURCES);
      goto FAIL;
    }
    if (printf_position > cmd->device->printf_buffer_size) {
      POCL_MSG_ERR(
          "pocl_formosa_run: invalid printf buffer position %u (capacity "
          "%zu)\n",
          printf_position, cmd->device->printf_buffer_size);
      errcode = CL_OUT_OF_RESOURCES;
      goto FAIL;
    }
    if (printf_position > 0) {
      host_printf_buffer = (char *)malloc(printf_position);
      if (host_printf_buffer == NULL) {
        errcode = CL_OUT_OF_HOST_MEMORY;
        goto FAIL;
      }
      err = fsa_copy_from_dev((uintptr_t)device_printf_buffer_addr,
                              host_printf_buffer, printf_position);
      if (err != 0) {
        POCL_MSG_ERR(
            "pocl_formosa_run: reading printf buffer from device failed\n");
        errcode = formosa_hal_error(CL_OUT_OF_RESOURCES);
        goto FAIL;
      }
      pocl_write_printf_buffer(host_printf_buffer, printf_position);
      free(host_printf_buffer);
      host_printf_buffer = NULL;
    }
  }

  // release arguments device buffer
  if (device_args_buffer_addr && fsa_free(device_args_buffer_addr) != 0)
    POCL_MSG_ERR("pocl_formosa_run: kernel argument free failed\n");
  if (device_image_descriptors && fsa_free(device_image_descriptors) != 0)
    POCL_MSG_ERR("pocl_formosa_run: image descriptor free failed\n");
  // release kernel status device buffer
  if (device_kernel_status_addr && fsa_free(device_kernel_status_addr) != 0)
    POCL_MSG_ERR("pocl_formosa_run: kernel status free failed\n");
  if (device_printf_buffer_addr && fsa_free(device_printf_buffer_addr) != 0)
    POCL_MSG_ERR("pocl_formosa_run: printf buffer free failed\n");
  if (device_printf_position_addr && fsa_free(device_printf_position_addr) != 0)
    POCL_MSG_ERR("pocl_formosa_run: printf position free failed\n");
  return CL_SUCCESS;

FAIL:
  free(host_kargs_base_ptr);
  free(host_printf_buffer);
  if (device_args_buffer_addr) fsa_free(device_args_buffer_addr);
  if (device_image_descriptors) fsa_free(device_image_descriptors);
  if (device_kernel_status_addr) fsa_free(device_kernel_status_addr);
  if (device_printf_buffer_addr) fsa_free(device_printf_buffer_addr);
  if (device_printf_position_addr) fsa_free(device_printf_position_addr);
  return errcode;
}

void pocl_formosa_run(void *data, _cl_command_node *cmd) {
  /* Prefer formosa_command_scheduler for NDRange (it fails/completes the
   * event). This ops entry is only used if something calls ops->run directly.
   */
  cl_int err = formosa_run_kernel(data, cmd);
  if (err != CL_SUCCESS)
    POCL_MSG_ERR("pocl_formosa_run: kernel execution failed (%d)\n", err);
}

/**************************
 * Program                *
 **************************/

char *pocl_formosa_init_build(void *data) {
  // clang -cc1 options
  const char *pocl_cflags = pocl_get_string_option("POCL_FORMOSA_CFLAGS", "");
  if (strstr(pocl_cflags, "-fsa-ics-first") != NULL)
    return strdup("-fsa-ics-first-cg -target-feature +xformosapri");
  return strdup("");
}

static void formosa_free_program_data(formosa_program_data_t *pdata,
                                      cl_bool release_image) {
  if (pdata == NULL) return;
  if (release_image && pdata->image_addr != 0 &&
      fsa_free((void *)(uintptr_t)pdata->image_addr) != 0)
    POCL_MSG_ERR("formosa_free_program_data: image free failed\n");
  free(pdata->elf);
  if (pdata->kernel_layouts != NULL) {
    for (int i = 0; i < pdata->num_kernels; ++i)
      free(pdata->kernel_layouts[i].args);
    free(pdata->kernel_layouts);
  }
  free(pdata->kernel_names);
  free(pdata);
}

/* CL_KERNEL_LOCAL_MEM_SIZE adds only the explicit __local argument sizes to
 * this value, so include the most padding formosa_run_kernel can add. */
static void formosa_setup_local_mem_size(pocl_kernel_metadata_t *meta,
                                         cl_uint device_i,
                                         size_t scratch_size) {
  if (meta->devices == NULL) return;
  uint64_t size = scratch_size;
  for (cl_uint i = 0; i < meta->num_locals; ++i) {
    size =
        pocl_align_value(size, MAX_EXTENDED_ALIGNMENT) + meta->local_sizes[i];
  }
  // Explicit sizes are unknown here, so assume the most padding after each.
  uint64_t padded_args = 0;
  for (cl_uint i = 0; i < meta->num_args; ++i) {
    if (ARG_IS_LOCAL(meta->arg_info[i])) ++padded_args;
  }
  if (padded_args != 0 && meta->num_locals == 0 && scratch_size == 0)
    --padded_args;
  meta->devices[device_i].local_mem_size =
      size + padded_args * (MAX_EXTENDED_ALIGNMENT - 1);
}

int pocl_formosa_post_build_program(cl_program program, cl_uint device_i) {
  if (program->binary_type == CL_PROGRAM_BINARY_TYPE_LIBRARY) return CL_SUCCESS;

  cl_device_id dev = program->devices[device_i];
  pocl_formosa_data_t *ddata = (pocl_formosa_data_t *)dev->data;
  formosa_program_data_t *pdata = NULL;

  POCL_LOCK(ddata->compile_lock);

  // An IL or binary rebuild skips free_program, so free the old build here.
  formosa_free_program_data(program->data[device_i], CL_TRUE);
  program->data[device_i] = NULL;

  int err = pocl_fsa_run_passes_on_program(program, device_i);
  if (err != CL_SUCCESS) {
    POCL_MSG_ERR("LLVM passes failed for program\n");
    goto POST_BUILD_PROGRAM_FINALLY;
  }

  pdata = (formosa_program_data_t *)calloc(1, sizeof(formosa_program_data_t));
  if (pdata == NULL) {
    err = CL_OUT_OF_HOST_MEMORY;
    goto POST_BUILD_PROGRAM_FINALLY;
  }
  pdata->arg_buffer_offset =
      dev->device_side_printf ? sizeof(FsaKernelDispatchPrintfMeta) : 0;

  char fsa_program_bin[POCL_MAX_PATHNAME_LENGTH];
  err = pocl_fsa_get_elf_name(program, device_i, fsa_program_bin);
  if (err != 0) {
    POCL_MSG_ERR("Get ELF name failed\n");
    goto POST_BUILD_PROGRAM_FINALLY;
  }
  err = pocl_fsa_compile_program(pdata, fsa_program_bin,
                                 program->compiler_options,
                                 program->llvm_irs[device_i], program->context);
  if (err != CL_SUCCESS) goto POST_BUILD_PROGRAM_FINALLY;

  // setup_kernel_metadata ran before this hook.
  const char *name = pdata->kernel_names;
  for (int i = 0; i < pdata->num_kernels; ++i) {
    size_t scratch_size =
        formosa_subgroup_scratch_size(dev, &pdata->kernel_layouts[i]);
    for (size_t j = 0; j < program->num_kernels; ++j)
      if (strcmp(program->kernel_meta[j].name, name) == 0)
        formosa_setup_local_mem_size(&program->kernel_meta[j], device_i,
                                     scratch_size);
    name += strlen(name) + 1;
  }

POST_BUILD_PROGRAM_FINALLY:
  if (err != CL_SUCCESS) {
    formosa_free_program_data(pdata, CL_TRUE);
    pdata = NULL;
  }
  program->data[device_i] = pdata;

  POCL_UNLOCK(ddata->compile_lock);

  return err;
}

int pocl_formosa_free_program(cl_device_id device, cl_program program,
                              unsigned program_device_i) {
  formosa_program_data_t *pdata =
      (formosa_program_data_t *)program->data[program_device_i];

  pocl_driver_free_program(device, program, program_device_i);

  // After the atexit uninit has shut down the HAL, free host memory only.
  formosa_free_program_data(pdata, device->data != NULL);
  program->data[program_device_i] = NULL;

  return CL_SUCCESS;
}

/**************************
 * Kernel                 *
 **************************/

cl_int pocl_formosa_create_kernel(cl_device_id device, cl_program program,
                                  cl_kernel kernel, unsigned program_device_i) {
  pocl_kernel_metadata_t *meta = kernel->meta;
  assert(meta->devices != NULL);
  assert(kernel->data != NULL);
  assert(kernel->data[program_device_i] == NULL);

  formosa_kernel_instance_data_t *instance_data =
      (formosa_kernel_instance_data_t *)calloc(1, sizeof(*instance_data));
  if (instance_data == NULL) return CL_OUT_OF_HOST_MEMORY;
  /* LSAR is enabled by default; CL_FALSE can opt this kernel out. */
  instance_data->stack_remap = CL_TRUE;
  kernel->data[program_device_i] = instance_data;

  // device-specific kernel metadata
  formosa_kernel_data_t *kdata =
      (formosa_kernel_data_t *)meta->devices[program_device_i].driver_data;
  if (kdata != NULL) {
    ++kdata->ref_count;
    return CL_SUCCESS;
  }

  // device-specific program data
  formosa_program_data_t *pdata =
      (formosa_program_data_t *)program->data[program_device_i];
  assert(pdata != NULL);

  const char *current = pdata->kernel_names;
  int i = 0;
  int found = 0;
  for (; i < pdata->num_kernels; ++i) {
    if (strcmp(current, kernel->name) == 0) {
      found = 1;
      break;
    }
    current += strlen(current) + 1;
  }
  assert(found);
  kdata = (void *)calloc(1, sizeof(formosa_kernel_data_t));
  if (kdata == NULL) {
    POCL_MEM_FREE(kernel->data[program_device_i]);
    return CL_OUT_OF_HOST_MEMORY;
  }
  kdata->kernel_id = i;
  ++kdata->ref_count;

  meta->devices[program_device_i].driver_data = kdata;

  return CL_SUCCESS;
}

cl_int pocl_formosa_free_kernel(cl_device_id device, cl_program program,
                                cl_kernel kernel, unsigned program_device_i) {
  pocl_kernel_metadata_t *meta = kernel->meta;
  assert(meta->devices != NULL);

  if (kernel->data != NULL) POCL_MEM_FREE(kernel->data[program_device_i]);

  formosa_kernel_data_t *kdata =
      (formosa_kernel_data_t *)meta->devices[program_device_i].driver_data;
  if (kdata == NULL) return CL_SUCCESS;

  --kdata->ref_count;
  if (kdata->ref_count == 0) {
    POCL_MEM_FREE(kdata);
    meta->devices[program_device_i].driver_data = NULL;
  }

  return CL_SUCCESS;
}

cl_int pocl_formosa_set_kernel_stack_remap(cl_device_id device,
                                           unsigned program_device_i,
                                           cl_kernel kernel,
                                           cl_bool designate) {
  if (device == NULL || kernel == NULL || kernel->program == NULL ||
      kernel->data == NULL ||
      program_device_i >= kernel->program->num_devices ||
      pocl_real_dev(kernel->program->devices[program_device_i]) != device ||
      kernel->data[program_device_i] == NULL)
    return CL_INVALID_KERNEL;

  formosa_kernel_instance_data_t *instance_data =
      (formosa_kernel_instance_data_t *)kernel->data[program_device_i];
  instance_data->stack_remap = designate;
  return CL_SUCCESS;
}

cl_bool pocl_formosa_kernel_stack_remap_enabled(cl_kernel kernel,
                                                cl_device_id device) {
  if (kernel == NULL || kernel->program == NULL || kernel->data == NULL ||
      device == NULL)
    return CL_FALSE;

  cl_device_id realdev = pocl_real_dev(device);
  for (cl_uint i = 0; i < kernel->program->num_devices; ++i) {
    if (pocl_real_dev(kernel->program->devices[i]) != realdev) continue;

    formosa_kernel_instance_data_t *instance_data =
        (formosa_kernel_instance_data_t *)kernel->data[i];
    return instance_data != NULL && instance_data->stack_remap;
  }
  return CL_FALSE;
}

/**************************
 * Context                *
 **************************/

cl_int pocl_formosa_init_context(cl_device_id device, cl_context context) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return CL_SUCCESS;

  dd->context_ref_count++;

  return CL_SUCCESS;
}

cl_int pocl_formosa_free_context(cl_device_id device, cl_context context) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return CL_SUCCESS;
  dd->context_ref_count--;
  return CL_SUCCESS;
}

/**************************
 * Memory Allocation      *
 **************************/

cl_int pocl_formosa_alloc_mem_obj(cl_device_id device, cl_mem mem_obj,
                                  void *host_ptr) {
  pocl_mem_identifier *p = &mem_obj->device_ptrs[device->global_mem_id];

  const size_t alignment = MAX_EXTENDED_ALIGNMENT;
  if (mem_obj->size > SIZE_MAX - (alignment - 1))
    return CL_MEM_OBJECT_ALLOCATION_FAILURE;

  void *addr;
  int err = fsa_malloc(&addr, mem_obj->size + alignment - 1);
  if (err) {
    return CL_MEM_OBJECT_ALLOCATION_FAILURE;
  }

  formosa_buffer_data_t *temp = malloc(sizeof(formosa_buffer_data_t));
  if (temp == NULL) {
    if (fsa_free((void *)addr) != 0) {
      POCL_MSG_ERR(
          "pocl_formosa_alloc_mem_obj: failed to free device memory after "
          "host allocation failure\n");
    }
    return CL_OUT_OF_HOST_MEMORY;
  }
  memset(temp, 0, sizeof(formosa_buffer_data_t));
  temp->allocation_address = (uint64_t)addr;
  temp->buf_address = pocl_align_value((uintptr_t)addr, alignment);
  temp->buf_size = mem_obj->size;
  if (host_ptr) {
    err = formosa_memory_copy(kFsaMemoryDomainHost, (uintptr_t)host_ptr,
                              kFsaMemoryDomainDevice, temp->buf_address,
                              mem_obj->size);
    if (err != 0) {
      fsa_free(addr);
      POCL_MEM_FREE(temp);
      return err;
    }
  }

  p->mem_ptr = temp;
  return CL_SUCCESS;
}

void pocl_formosa_free(cl_device_id device, cl_mem mem_obj) {
  pocl_mem_identifier *p = &mem_obj->device_ptrs[device->global_mem_id];
  cl_mem_flags flags = mem_obj->flags;
  formosa_buffer_data_t *fb = (formosa_buffer_data_t *)p->mem_ptr;
  if (!fb) {
    POCL_MSG_ERR("pocl_formosa_free: buffer has no device allocation\n");
    return;
  }
  if (flags & CL_MEM_ALLOC_HOST_PTR) {
    pocl_release_mem_host_ptr(mem_obj);
  }
  if (fsa_free((void *)fb->allocation_address) != 0) {
    POCL_MSG_ERR("pocl_formosa_free: device free failed for buffer %p\n",
                 (void *)fb->allocation_address);
  }
  POCL_MEM_FREE(fb);
  p->mem_ptr = NULL;
}

/* A sub-buffer aliases its parent allocation.  PoCL may pre-populate
 * mem_ptr with parent metadata plus origin, which is not a
 * formosa_buffer_data_t.  Materialize a small metadata object so every copy
 * callback receives the same deep representation and no callback has to know
 * about PoCL's internal pointer encoding. */
cl_int pocl_formosa_alloc_subbuffer(cl_device_id device, cl_mem sub_buf) {
  if (sub_buf == NULL || sub_buf->parent == NULL) return CL_INVALID_MEM_OBJECT;
  pocl_mem_identifier *p = &sub_buf->device_ptrs[device->global_mem_id];
  p->mem_ptr = NULL;
  pocl_mem_identifier *parent_p =
      &sub_buf->parent->device_ptrs[device->global_mem_id];
  formosa_buffer_data_t *parent_data =
      (formosa_buffer_data_t *)parent_p->mem_ptr;
  if (parent_data == NULL || sub_buf->origin > parent_data->buf_size ||
      sub_buf->size > parent_data->buf_size - sub_buf->origin)
    return CL_INVALID_VALUE;

  formosa_buffer_data_t *sub_data =
      (formosa_buffer_data_t *)calloc(1, sizeof(*sub_data));
  if (sub_data == NULL) return CL_OUT_OF_HOST_MEMORY;
  sub_data->buf_address = parent_data->buf_address + sub_buf->origin;
  sub_data->buf_size = sub_buf->size;
  sub_data->msg_id = parent_data->msg_id;
  p->mem_ptr = sub_data;
  return CL_SUCCESS;
}

void pocl_formosa_free_subbuffer(cl_device_id device, cl_mem sub_buf) {
  if (sub_buf == NULL) return;
  pocl_mem_identifier *p = &sub_buf->device_ptrs[device->global_mem_id];
  POCL_MEM_FREE(p->mem_ptr);
  p->mem_ptr = NULL;
}

void pocl_formosa_memfill(void *data, pocl_mem_identifier *dst_mem_id,
                          cl_mem dst_buf, size_t size, size_t offset,
                          const void *__restrict__ pattern,
                          size_t pattern_size) {
  (void)data;
  (void)dst_buf;
  if (size == 0) return;

  void *staging = pocl_aligned_malloc(MAX_EXTENDED_ALIGNMENT, size);
  if (staging == NULL) {
    POCL_MSG_ERR("pocl_formosa_memfill: staging allocation failed\n");
    return;
  }

  pocl_fill_aligned_buf_with_pattern(staging, 0, size, pattern, pattern_size);

  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(dst_mem_id, offset, size,
                                                     &device_addr);
  if (err == CL_SUCCESS)
    err = formosa_memory_copy(kFsaMemoryDomainHost, (uintptr_t)staging,
                              kFsaMemoryDomainDevice, device_addr, size);
  if (err != CL_SUCCESS)
    POCL_MSG_ERR("pocl_formosa_memfill: copy to device failed (%d)\n", err);

  pocl_aligned_free(staging);
}

cl_int pocl_formosa_map_mem(void *data, pocl_mem_identifier *src_mem_id,
                            cl_mem src_buf, mem_mapping_t *map) {
  (void)data;
  (void)src_buf;
  if (map == NULL) return CL_INVALID_VALUE;
  if (map->map_flags & CL_MAP_WRITE_INVALIDATE_REGION) return CL_SUCCESS;

  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(src_mem_id, map->offset,
                                                     map->size, &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(map->host_ptr, map->size);
  if (err != CL_SUCCESS) return err;
  err = formosa_memory_copy(kFsaMemoryDomainDevice, device_addr,
                            kFsaMemoryDomainHost, (uintptr_t)map->host_ptr,
                            map->size);
  if (err != CL_SUCCESS)
    POCL_MSG_ERR("pocl_formosa_map_mem: copy from device failed (%d)\n", err);
  return err;
}

cl_int pocl_formosa_unmap_mem(void *data, pocl_mem_identifier *dst_mem_id,
                              cl_mem dst_buf, mem_mapping_t *map) {
  (void)data;
  (void)dst_buf;
  if (map == NULL) return CL_INVALID_VALUE;
  if ((map->map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) == 0)
    return CL_SUCCESS;

  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(dst_mem_id, map->offset,
                                                     map->size, &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(map->host_ptr, map->size);
  if (err != CL_SUCCESS) return err;
  err = formosa_memory_copy(kFsaMemoryDomainHost, (uintptr_t)map->host_ptr,
                            kFsaMemoryDomainDevice, device_addr, map->size);
  if (err != CL_SUCCESS)
    POCL_MSG_ERR("pocl_formosa_unmap_mem: copy to device failed (%d)\n", err);
  return err;
}

/**************************
 * Event Handling         *
 **************************/

static cl_int formosa_read_buf(void *data, void *__restrict__ host_ptr,
                               pocl_mem_identifier *src_mem_id, cl_mem src_buf,
                               size_t offset, size_t size) {
  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(src_mem_id, offset, size,
                                                     &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(host_ptr, size);
  if (err != CL_SUCCESS) return err;
  cl_int copy_status =
      formosa_memory_copy(kFsaMemoryDomainDevice, device_addr,
                          kFsaMemoryDomainHost, (uintptr_t)host_ptr, size);
  if (copy_status != CL_SUCCESS) {
    POCL_MSG_ERR("pocl_formosa_read: copy from device failed\n");
    return copy_status;
  }
  return CL_SUCCESS;
}

static cl_int formosa_write_buf(void *data, const void *__restrict__ host_ptr,
                                pocl_mem_identifier *dst_mem_id, cl_mem dst_buf,
                                size_t offset, size_t size) {
  uint64_t device_addr = 0;
  cl_int err = formosa_memory_resolve_buffer_address(dst_mem_id, offset, size,
                                                     &device_addr);
  if (err != CL_SUCCESS) return err;
  err = formosa_validate_host_pointer(host_ptr, size);
  if (err != CL_SUCCESS) return err;
  cl_int copy_status =
      formosa_memory_copy(kFsaMemoryDomainHost, (uintptr_t)host_ptr,
                          kFsaMemoryDomainDevice, device_addr, size);
  if (copy_status != CL_SUCCESS) {
    POCL_MSG_ERR("pocl_formosa_write: copy to device failed\n");
    return copy_status;
  }
  return CL_SUCCESS;
}

/* Formosa-local finish: on error mark the event failed (negative OpenCL
 * status) instead of completing as success. Do not use pocl_exec_command for
 * these types — it always COMPLETE after ops->run/read/write. */
static void formosa_finish_command(cl_event event, cl_int err,
                                   const char *ok_msg, const char *fail_msg) {
  if (err != CL_SUCCESS)
    POCL_UPDATE_EVENT_FAILED_MSG(err, event, fail_msg);
  else
    POCL_UPDATE_EVENT_COMPLETE_MSG(event, ok_msg);
}

static void formosa_enqueue_pending_copy(pocl_formosa_data_t *dd,
                                         formosa_pending_copy_t *pending) {
  POCL_LOCK(dd->copy_lock);
  /* The Formosa command stream is globally in-order, so append records in
   * submission order.  Firmware serializes the actual copy phases, while
   * PoCL may keep submitting later commands; a host thread inside an OpenCL
   * call retires the records later. */
  pending->next = NULL;
  if (dd->copy_pending_tail != NULL)
    dd->copy_pending_tail->next = pending;
  else
    dd->copy_pending = pending;
  dd->copy_pending_tail = pending;
  POCL_UNLOCK(dd->copy_lock);
}

/* Pending copies are polled only by a host thread inside an OpenCL call
 * (clFlush, which clFinish and clWaitForEvents start with, or a submit that
 * needs a completion slot), never by a background worker.  A worker would poll
 * while the application thread runs host code, so the device-visible timing of
 * later requests would depend on host scheduling; on a simulated device with a
 * synchronous host agent, that makes cycle counts vary between identical runs.
 *
 * As a consequence, clFlush and a notification that submits a command, such as
 * clSetUserEventStatus, return only after the pending copies complete, which
 * lets the commands queued behind them reach the device; kernels already run to
 * completion in the scheduler. */
static cl_bool formosa_retire_oldest_copy(pocl_formosa_data_t *dd) {
  POCL_LOCK(dd->copy_lock);
  formosa_pending_copy_t *pending = dd->copy_pending;
  if (pending != NULL) {
    dd->copy_pending = pending->next;
    if (dd->copy_pending == NULL) dd->copy_pending_tail = NULL;
  }
  POCL_UNLOCK(dd->copy_lock);
  if (pending == NULL) return CL_FALSE;

  FsaCompletionResult completion_result = FSA_COMPLETION_RESULT_PENDING;
  const FsaCompletionWaitStatus wait_status =
      fsa_wait_completion(pending->token, 0, &completion_result);
  if (wait_status == kFsaCompletionWaitTransportError)
    formosa_mark_unavailable();
  const cl_int event_status =
      wait_status == kFsaCompletionWaitSuccess
          ? formosa_memory_copy_outcome_to_cl(completion_result)
          : CL_DEVICE_NOT_AVAILABLE;
  formosa_finish_command(pending->node->sync.event.event, event_status,
                         "Event Memory Copy            ",
                         "Formosa Memory Copy");
  /* fsa_wait_completion releases a terminal token before returning. */
  formosa_release_pending_staging(pending);
  POCL_MEM_FREE(pending);
  return CL_TRUE;
}

cl_bool formosa_retire_pending_copy(void) {
  if (formosa_owned_device == NULL || formosa_owned_device->data == NULL)
    return CL_FALSE;
  return formosa_retire_oldest_copy(
      (pocl_formosa_data_t *)formosa_owned_device->data);
}

static void formosa_retire_pending_copies(pocl_formosa_data_t *dd) {
  /* Completing an event can release its queue, which flushes again, or submit
   * the next copy.  Leave the remaining copies to the outermost call, so a long
   * chain of queued copies cannot grow the stack. */
  static __thread cl_bool retiring = CL_FALSE;
  if (retiring) return;
  retiring = CL_TRUE;
  cl_bool retired;
  do {
    retired = formosa_retire_oldest_copy(dd);
  } while (retired);
  retiring = CL_FALSE;
}

static void formosa_submit_memory_copy_command(pocl_formosa_data_t *dd,
                                               _cl_command_node *node) {
  cl_event event = node->sync.event.event;
  cl_device_id dev = node->device;
  _cl_command_t *cmd = &node->command;
  size_t size = 0;
  cl_bool no_op = CL_FALSE;

  switch (node->type) {
    case CL_COMMAND_READ_BUFFER:
      size = cmd->read.size;
      break;
    case CL_COMMAND_WRITE_BUFFER:
      size = cmd->write.size;
      break;
    case CL_COMMAND_COPY_BUFFER:
      size = cmd->copy.size;
      break;
    case CL_COMMAND_FILL_BUFFER:
      size = cmd->memfill.size;
      break;
    case CL_COMMAND_MAP_BUFFER:
      size = cmd->map.mapping->size;
      no_op =
          (cmd->map.mapping->map_flags & CL_MAP_WRITE_INVALIDATE_REGION) != 0;
      break;
    case CL_COMMAND_UNMAP_MEM_OBJECT:
      size = cmd->unmap.mapping->size;
      no_op = (cmd->unmap.mapping->map_flags &
               (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) == 0;
      break;
    default:
      assert(0 && "not a Formosa memory-copy command");
      return;
  }

  pocl_update_event_running(event);
  if (no_op || size == 0) {
    formosa_finish_command(event, CL_SUCCESS, "Event Memory Copy            ",
                           "Formosa Memory Copy");
    return;
  }

  formosa_pending_copy_t *pending =
      (formosa_pending_copy_t *)calloc(1, sizeof(*pending));
  if (pending == NULL) {
    formosa_finish_command(event, CL_OUT_OF_HOST_MEMORY, NULL,
                           "Formosa Memory Copy");
    return;
  }

  FsaCompletionToken token = 0;
  cl_int err = CL_SUCCESS;
  switch (node->type) {
    case CL_COMMAND_READ_BUFFER:
      err = formosa_submit_read_buf(
          dd, cmd->read.dst_host_ptr,
          &POCL_MEM_BS(cmd->read.src)->device_ptrs[dev->global_mem_id],
          cmd->read.src, cmd->read.offset, size, &token);
      break;
    case CL_COMMAND_WRITE_BUFFER:
      err = formosa_submit_write_buf(
          dd, cmd->write.src_host_ptr,
          &POCL_MEM_BS(cmd->write.dst)->device_ptrs[dev->global_mem_id],
          cmd->write.dst, cmd->write.offset, size, &token);
      break;
    case CL_COMMAND_COPY_BUFFER:
      err = formosa_submit_copy_buf(
          dd, &POCL_MEM_BS(cmd->copy.dst)->device_ptrs[dev->global_mem_id],
          cmd->copy.dst,
          &POCL_MEM_BS(cmd->copy.src)->device_ptrs[dev->global_mem_id],
          cmd->copy.src, cmd->copy.dst_offset, cmd->copy.src_offset, size,
          &token);
      break;
    case CL_COMMAND_FILL_BUFFER:
      pending->owned_staging =
          pocl_aligned_malloc(MAX_EXTENDED_ALIGNMENT, size);
      if (pending->owned_staging == NULL) {
        err = CL_OUT_OF_HOST_MEMORY;
        break;
      }
      pocl_fill_aligned_buf_with_pattern(pending->owned_staging, 0, size,
                                         cmd->memfill.pattern,
                                         cmd->memfill.pattern_size);
      err = formosa_submit_write_buf(
          dd, pending->owned_staging,
          &POCL_MEM_BS(cmd->memfill.dst)->device_ptrs[dev->global_mem_id],
          cmd->memfill.dst, cmd->memfill.offset, size, &token);
      break;
    case CL_COMMAND_MAP_BUFFER:
      err = formosa_submit_read_buf(
          dd, cmd->map.mapping->host_ptr,
          &POCL_MEM_BS(cmd->map.buffer)->device_ptrs[dev->global_mem_id],
          cmd->map.buffer, cmd->map.mapping->offset, size, &token);
      break;
    case CL_COMMAND_UNMAP_MEM_OBJECT:
      err = formosa_submit_write_buf(
          dd, cmd->unmap.mapping->host_ptr,
          &POCL_MEM_BS(cmd->unmap.buffer)->device_ptrs[dev->global_mem_id],
          cmd->unmap.buffer, cmd->unmap.mapping->offset, size, &token);
      break;
  }

  if (err == CL_SUCCESS) {
    pending->node = node;
    pending->token = token;
    formosa_enqueue_pending_copy(dd, pending);
    return;
  }

  formosa_release_pending_staging(pending);
  POCL_MEM_FREE(pending);
  formosa_finish_command(event, err, "Event Memory Copy            ",
                         "Formosa Memory Copy");
}

static void formosa_submit_image_command(_cl_command_node *node) {
  cl_event event = node->sync.event.event;
  pocl_update_event_running(event);
  cl_int err = pocl_formosa_exec_image_command(node);
  formosa_finish_command(event, err, "Event Image                  ",
                         "Formosa image operation");
}

static void formosa_submit_rect_command(_cl_command_node *node) {
  cl_event event = node->sync.event.event;
  pocl_update_event_running(event);
  cl_int err = formosa_memory_exec_rect_command(node);
  formosa_finish_command(event, err, "Event Buffer Rect            ",
                         "Formosa buffer rectangle");
}

static void formosa_command_scheduler(pocl_formosa_data_t *dd) {
  _cl_command_node *node;

  /* execute commands from ready list */
  while ((node = dd->ready_list)) {
    assert(pocl_command_is_ready(node->sync.event.event));
    assert(node->sync.event.event->status == CL_SUBMITTED);
    CDL_DELETE(dd->ready_list, node);
    POCL_UNLOCK(dd->cq_lock);

    cl_event event = node->sync.event.event;
    cl_int err = CL_SUCCESS;

    switch (node->type) {
      case CL_COMMAND_NDRANGE_KERNEL:
        pocl_update_event_running(event);
        err = formosa_run_kernel(dd, node);
        formosa_finish_command(event, err, "Event Enqueue NDRange       ",
                               "Formosa NDRange Kernel");
        break;

      case CL_COMMAND_READ_BUFFER:
      case CL_COMMAND_WRITE_BUFFER:
      case CL_COMMAND_COPY_BUFFER:
      case CL_COMMAND_FILL_BUFFER:
      case CL_COMMAND_MAP_BUFFER:
        formosa_submit_memory_copy_command(dd, node);
        break;

      case CL_COMMAND_UNMAP_MEM_OBJECT:
        if (node->command.unmap.buffer->is_image &&
            !IS_IMAGE1D_BUFFER(node->command.unmap.buffer))
          formosa_submit_image_command(node);
        else
          formosa_submit_memory_copy_command(dd, node);
        break;

      case CL_COMMAND_READ_IMAGE:
      case CL_COMMAND_WRITE_IMAGE:
      case CL_COMMAND_COPY_IMAGE:
      case CL_COMMAND_FILL_IMAGE:
      case CL_COMMAND_MAP_IMAGE:
      case CL_COMMAND_COPY_IMAGE_TO_BUFFER:
      case CL_COMMAND_COPY_BUFFER_TO_IMAGE:
        formosa_submit_image_command(node);
        break;

      case CL_COMMAND_READ_BUFFER_RECT:
      case CL_COMMAND_WRITE_BUFFER_RECT:
      case CL_COMMAND_COPY_BUFFER_RECT:
        formosa_submit_rect_command(node);
        break;

      case CL_COMMAND_MIGRATE_MEM_OBJECTS:
        if ((node->command.migrate.type == ENQUEUE_MIGRATE_TYPE_H2D ||
             node->command.migrate.type == ENQUEUE_MIGRATE_TYPE_D2H) &&
            node->migr_infos->buffer->is_image)
          formosa_submit_image_command(node);
        else
          pocl_exec_command(node);
        break;

      default:
        pocl_exec_command(node);
        break;
    }

    POCL_LOCK(dd->cq_lock);
  }
}

void pocl_formosa_submit(_cl_command_node *node, cl_command_queue cq) {
  pocl_formosa_data_t *dd = node->device->data;

  cl_event event = node->sync.event.event;
  if (event->failed_dependency) {
    node->state = POCL_COMMAND_FAILED;
    POCL_UNLOCK_OBJ(event);
    pocl_update_event_failed(CL_FAILED, NULL, 0, event, NULL);
    return;
  }

  node->state = POCL_COMMAND_READY;
  POCL_LOCK(dd->cq_lock);
  pocl_command_push(node, &dd->ready_list, &dd->command_list);

  POCL_UNLOCK_OBJ(node->sync.event.event);
  formosa_command_scheduler(dd);
  POCL_UNLOCK(dd->cq_lock);
}

void pocl_formosa_join(cl_device_id device, cl_command_queue cq) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return;

  while (CL_TRUE) {
    POCL_LOCK(dd->cq_lock);
    formosa_command_scheduler(dd);
    POCL_UNLOCK(dd->cq_lock);

    POCL_LOCK_OBJ(cq);
    const cl_bool done = cq->command_count == 0;
    POCL_UNLOCK_OBJ(cq);
    if (done) return;
    /* Without a pending copy, the queue waits on other host events, so there
     * is no device work to poll. */
    const cl_bool retired = formosa_retire_oldest_copy(dd);
    if (!retired) usleep(1000);
  }
}

void pocl_formosa_flush(cl_device_id device, cl_command_queue cq) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return;

  POCL_LOCK(dd->cq_lock);
  formosa_command_scheduler(dd);
  POCL_UNLOCK(dd->cq_lock);

  formosa_retire_pending_copies(dd);
}

void pocl_formosa_notify(cl_device_id device, cl_event event,
                         cl_event finished) {
  pocl_formosa_data_t *dd = (pocl_formosa_data_t *)device->data;
  if (dd == NULL) return;

  _cl_command_node *volatile node = event->command;

  if (node->state != POCL_COMMAND_READY) {
    POCL_MSG_PRINT_EVENTS(
        "formosa: command related to the notified event %lu not ready\n",
        event->id);
    return;
  }

  if (finished->status < CL_COMPLETE || event->failed_dependency) {
    POCL_LOCK(dd->cq_lock);
    CDL_DELETE(dd->command_list, node);
    node->state = POCL_COMMAND_FAILED;
    POCL_UNLOCK(dd->cq_lock);
    /* Unlock the finished event in order to prevent a lock order violation
     * with the command queue that will be locked during
     * pocl_update_event_failed.
     */
    pocl_unlock_events_inorder(event, finished);
    pocl_update_event_failed(CL_FAILED, NULL, 0, event, NULL);
    /* Lock events in this order to avoid a lock order violation between
     * the finished/notifier and event/wait events.
     */
    pocl_lock_events_inorder(finished, event);
    return;
  }

  if (pocl_command_is_ready(event)) {
    if (event->status == CL_QUEUED) {
      pocl_update_event_submitted(event);
      POCL_LOCK(dd->cq_lock);
      CDL_DELETE(dd->command_list, node);
      CDL_PREPEND(dd->ready_list, node);
      POCL_UNLOCK_OBJ(event);
      formosa_command_scheduler(dd);
      POCL_UNLOCK(dd->cq_lock);
      formosa_retire_pending_copies(dd);
      POCL_LOCK_OBJ(event);
    }
  }
}

/************************
 * Command Execution    *
 * **********************/

void pocl_formosa_read(void *data, void *__restrict__ host_ptr,
                       pocl_mem_identifier *src_mem_id, cl_mem src_buf,
                       size_t offset, size_t size) {
  cl_int err =
      formosa_read_buf(data, host_ptr, src_mem_id, src_buf, offset, size);
  if (err != CL_SUCCESS) POCL_MSG_ERR("pocl_formosa_read: failed (%d)\n", err);
}

void pocl_formosa_write(void *data, const void *__restrict__ host_ptr,
                        pocl_mem_identifier *dst_mem_id, cl_mem dst_buf,
                        size_t offset, size_t size) {
  cl_int err =
      formosa_write_buf(data, host_ptr, dst_mem_id, dst_buf, offset, size);
  if (err != CL_SUCCESS) POCL_MSG_ERR("pocl_formosa_write: failed (%d)\n", err);
}
