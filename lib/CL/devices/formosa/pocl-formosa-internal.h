#ifndef POCL_FORMOSA_INTERNAL_H
#define POCL_FORMOSA_INTERNAL_H

#include "formosa-memory.h"
#include "pocl-formosa.h"
#include "pocl_threads.h"

#ifdef __cplusplus
extern "C" {
#endif
void formosa_mark_unavailable(void);
/* Wait for the oldest pending copy and complete its event; returns whether
 * one was pending.  Only a host thread inside an OpenCL call calls this. */
cl_bool formosa_retire_pending_copy(void);
#ifdef __cplusplus
}
#endif

typedef struct {
  /* Offset from the trampoline argument, including its local-size prefix. */
  size_t offset;
  size_t size;
} formosa_kernel_arg_layout_t;

typedef struct {
  size_t num_args;
  size_t size;
  size_t alignment;
  cl_bool uses_subgroup_scratch;
  formosa_kernel_arg_layout_t *args;
} formosa_kernel_layout_t;

typedef struct formosa_program_data {
  int num_kernels;
  char *kernel_names;
  formosa_kernel_layout_t *kernel_layouts;
  /* The ELF post-build produced. Launches upload it and resolve entry PCs
   * from these bytes, because another build can rewrite the cached file. */
  char *elf;
  uint64_t elf_size;
  /* Device address of the program image, uploaded on first launch. */
  uint64_t image_addr;
  /* Bytes consumed by firmware before entering the trampoline. */
  size_t arg_buffer_offset;
  /* Next entry in the device's list of program data it allocated. */
  struct formosa_program_data *next;
} formosa_program_data_t;

typedef struct {
  size_t ref_count;
  int kernel_id;
} formosa_kernel_data_t;

typedef struct {
  cl_bool stack_remap;
} formosa_kernel_instance_data_t;

typedef struct formosa_pending_copy {
  _cl_command_node *node;
  FsaCompletionToken token;
  /* Staging buffer owned by this pending copy, or NULL if none. */
  void *owned_staging;
  struct formosa_pending_copy *next;
} formosa_pending_copy_t;

/* PoCL device-specific state.  This is private to the Formosa backend and is
 * intentionally not part of the generic Formosa utility interface. */
typedef struct {
  /* List of commands ready to be executed */
  _cl_command_node *ready_list;

  /* List of commands not yet ready to be executed */
  _cl_command_node *command_list;

  /* Lock for command list related operations */
  pocl_lock_t cq_lock;

  /* Lock for compile operations */
  pocl_lock_t compile_lock;

  /* Program data this device allocated and has not freed, guarded by
   * compile_lock. A rebuild can renumber the devices, so an old
   * program->data slot is freed only if it is listed here. */
  formosa_program_data_t *programs;

  /* Asynchronous H2D/D2H/D2D commands awaiting completion, oldest first.
   * Only a host thread that waits on the device polls them. */
  pocl_lock_t copy_lock;
  formosa_pending_copy_t *copy_pending;
  formosa_pending_copy_t *copy_pending_tail;

  /* The number of contexts that are currently using this device */
  size_t context_ref_count;

  size_t subgroup_size;

  /* Message ID */
  uint64_t msg_id;
} pocl_formosa_data_t;

#endif  // POCL_FORMOSA_INTERNAL_H
