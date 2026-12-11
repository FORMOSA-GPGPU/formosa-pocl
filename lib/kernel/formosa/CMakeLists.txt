#=============================================================================
#   CMake build system files
#
#   Copyright (c) 2024 pocl developers
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#   THE SOFTWARE.
#
#=============================================================================

include("bitcode_rules")

set(KERNEL_SOURCES ${SOURCES_GENERIC} ${FORMOSA_MATH_SOURCES})

foreach(FILE printf.c printf_base.c get_local_id.c get_local_size.c get_group_id.c
    get_global_size.c get_num_groups.c get_work_dim.c get_global_id.c
    get_global_offset.c get_linear_id.cl barrier.ll erf.cl erfc.cl fdim.cl
    nextafter.cl normalize.cl kernel_clock.cl lgamma.cl acosh.cl asinh.cl atanh.cl cbrt.cl
    log1p.cl sinpi.cl cospi.cl tanpi.cl expm1.cl hypot.cl ilogb.cl logb.cl modf.cl
    remainder.cl remquo.cl rootn.cl tgamma.cl)
  list(REMOVE_ITEM KERNEL_SOURCES "${FILE}")
endforeach()

foreach(FILE get_local_id.cl get_local_size.cl get_group_id.cl get_global_size.cl
  barrier.cl get_num_groups.cl get_work_dim.cl get_global_id.cl get_global_offset.cl
  get_linear_id.cl erfF.cl erfD.cl erfcF.cl erfcD.cl subgroup_function.cl kernel_clock.cl lgamma.cl
  cbrt.cl libclc.cl tgamma.cl)
  list(APPEND KERNEL_SOURCES "formosa/${FILE}")
endforeach()

list(APPEND KERNEL_SOURCES
  "libclc/normalize.cl"
  "libclc/vtables_fp32.cl"
  "libclc/vtables_fp64.cl"
  "libclc-pocl/fdim.cl"
  "libclc-pocl/nextafter.cl"
  "libclc-pocl/sincos_helpers.cl"
  "libclc-pocl/sinpi.cl"
  "libclc-pocl/cospi.cl"
  "libclc-pocl/tanpi.cl")

list(APPEND KERNEL_SOURCES
  get_image_array_size.cl get_image_channel_data_type.cl
  get_image_channel_order.cl get_image_depth.cl get_image_dim.cl
  get_image_height.cl get_image_width.cl read_image.cl write_image.cl)

list(APPEND KERNEL_SOURCES "formosa/printf_alloc.c")
# Reuse PoCL's old-style and C11 atomics, including generic-AS overloads.
# Zacas provides compare-exchange without per-lane LR/SC reservations.
list(APPEND KERNEL_SOURCES svm_atomics.cl formosa/svm_atomics_impl.cl)

if(ENABLE_SPIRV)
  generate_cpu_spir_wrapper(cpu_riscv formosa 128 SPIR_WRAPPER_FILE)
  list(APPEND KERNEL_SOURCES "${SPIR_WRAPPER_FILE}")
endif()

if(NOT DEFINED FORMOSA_DEVICE_EXTENSIONS)
  set(FORMOSA_DEVICE_EXTENSIONS "")
endif()

if(NOT DEFINED FORMOSA_DEVICE_FEATURES_30)
  set(FORMOSA_DEVICE_FEATURES_30 "")
endif()

set(FORMOSA_DEVICE_EXTENSIONS_LIST "${FORMOSA_DEVICE_EXTENSIONS}")
set(FORMOSA_DEVICE_FEATURES_LIST "${FORMOSA_DEVICE_FEATURES_30}")

separate_arguments(FORMOSA_DEVICE_EXTENSIONS_LIST)
separate_arguments(FORMOSA_DEVICE_FEATURES_LIST)

# -----------------------------------------------------------------------------
# Build -cl-ext flag
# -----------------------------------------------------------------------------

set(FORMOSA_CL_EXT_FLAGS "-all")

foreach(EXT IN LISTS FORMOSA_DEVICE_EXTENSIONS_LIST)
  if(NOT EXT STREQUAL "")
    string(APPEND FORMOSA_CL_EXT_FLAGS ",+${EXT}")
  endif()
endforeach()

foreach(FEATURE IN LISTS FORMOSA_DEVICE_FEATURES_LIST)
  if(NOT FEATURE STREQUAL "")
    string(APPEND FORMOSA_CL_EXT_FLAGS ",+${FEATURE}")
  endif()
endforeach()

# SPIR wrappers are generated with generic AS; CTS SPIR-V calls those
# _cl_* symbols. Do not advertise the feature on the device API.
string(APPEND FORMOSA_CL_EXT_FLAGS ",+__opencl_c_generic_address_space")
# The shared atomic library also emits the optional default-order/scope ABI.
# These library compilation flags do not expand the device's advertised caps.
string(APPEND FORMOSA_CL_EXT_FLAGS ",+__opencl_c_atomic_order_seq_cst")

# -----------------------------------------------------------------------------
# Build -D flags
# -----------------------------------------------------------------------------

set(FORMOSA_DEVICE_EXTENSION_DEFINES "")
set(FORMOSA_DEVICE_FEATURE_DEFINES "")

list(APPEND FORMOSA_DEVICE_EXTENSION_DEFINES "-Dcl_khr_int64=1")

foreach(EXT IN LISTS FORMOSA_DEVICE_EXTENSIONS_LIST)
  if(NOT EXT STREQUAL "")
    list(APPEND FORMOSA_DEVICE_EXTENSION_DEFINES "-D${EXT}=1")
  endif()
endforeach()

foreach(FEATURE IN LISTS FORMOSA_DEVICE_FEATURES_LIST)
  if(NOT FEATURE STREQUAL "")
    list(APPEND FORMOSA_DEVICE_FEATURE_DEFINES "-D${FEATURE}=1")
  endif()
endforeach()
list(APPEND FORMOSA_DEVICE_FEATURE_DEFINES "-D__opencl_c_generic_address_space=1")
list(APPEND FORMOSA_DEVICE_FEATURE_DEFINES
  "-D__opencl_c_atomic_order_seq_cst=1"
  "-D__opencl_c_atomic_scope_device=1")

# -----------------------------------------------------------------------------
# Compiler flags
# -----------------------------------------------------------------------------

set(CLANG_FLAGS
    "-emit-llvm"
    "-target" "riscv64-unknown-unknown-elf"
    "-mcpu=formosa-gpgpu")
set(LLC_FLAGS "")

set(KERNEL_CL_FLAGS
    "-Xclang"
    "-cl-std=CL${FORMOSA_DEVICE_CL_STD}"
    "-Xclang"
    "-cl-ext=${FORMOSA_CL_EXT_FLAGS}"
    "-D__OPENCL_C_VERSION__=${FORMOSA_DEVICE_CL_VERSION}"
    "-DPOCL_DEVICE_ADDRESS_BITS=64"
)

list(APPEND KERNEL_CL_FLAGS ${FORMOSA_DEVICE_EXTENSION_DEFINES})
list(APPEND KERNEL_CL_FLAGS ${FORMOSA_DEVICE_FEATURE_DEFINES})

set(DEVICE_CL_FLAGS
    "-D__OPENCL_VERSION__=${FORMOSA_DEVICE_CL_VERSION}"
    "-DPOCL_DEVICE_ADDRESS_BITS=64"
)

list(APPEND DEVICE_CL_FLAGS ${FORMOSA_DEVICE_EXTENSION_DEFINES})
list(APPEND DEVICE_CL_FLAGS ${FORMOSA_DEVICE_FEATURE_DEFINES})


set(LIBCLC_KERNEL_DEPEND_HEADERS "")
foreach(FILE misc.h vtables.h vtables_macros.h ep_log_fp64.cl
    singlevec.h sincos_helpers_fp32.h sincos_helpers_fp64.h ep_log.h
    acosh_fp32.cl acosh_fp64.cl asinh_fp32.cl asinh_fp64.cl
    atanh_fp32.cl atanh_fp64.cl log1p_fp32.cl log1p_fp64.cl
    ocml_helpers.h remainder_base_fp32.cl remainder_base_fp64.cl
    expm1_fp32.cl expm1_fp64.cl hypot_fp32.cl hypot_fp64.cl
    ilogb_fp32.cl ilogb_fp64.cl logb_fp32.cl logb_fp64.cl
    frfrexp_fp32.cl frfrexp_fp64.cl expfrexp_fp32.cl expfrexp_fp64.cl
    ocml_helpers_impl.cl
    pow_helpers_fp32.cl pow_helpers_fp64.cl pow_base_fp32.cl pow_base_fp64.cl
    rootn_fp32.cl rootn_fp64.cl
    remainder_fp32.cl remainder_fp64.cl remquo_fp32.cl remquo_fp64.cl)
  list(APPEND LIBCLC_KERNEL_DEPEND_HEADERS "${CMAKE_SOURCE_DIR}/lib/kernel/libclc/${FILE}")
endforeach()

make_kernel_bc(KERNEL_BC "riscv64-formosa" "formosa" 0 0 0 ${KERNEL_SOURCES})
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/formosa/svm_atomics_impl.cl.bc"
  APPEND DEPENDS
    "${CMAKE_SOURCE_DIR}/lib/kernel/svm_atomics_host.cl"
    "${CMAKE_SOURCE_DIR}/lib/kernel/svm_atomics.h")

# just debug
message(STATUS "FORMOSA Kernel BC: ${KERNEL_BC}")

list(APPEND KERNEL_BC_LIST "${KERNEL_BC}")
set(KERNEL_BC_LIST "${KERNEL_BC_LIST}" PARENT_SCOPE)

# a target is needed...
add_custom_target("kernel_riscv64-formosa" DEPENDS ${KERNEL_BC})

list(APPEND KERNEL_TARGET_LIST "kernel_riscv64-formosa")
set(KERNEL_TARGET_LIST "${KERNEL_TARGET_LIST}" PARENT_SCOPE)

install(FILES "${KERNEL_BC}"
        DESTINATION "${POCL_INSTALL_PRIVATE_DATADIR}" COMPONENT "lib")

install(FILES "kernel_util.cl" "wg_info.h" "start.S" "link.ld"
        DESTINATION "${POCL_INSTALL_PRIVATE_DATADIR}/formosa"
        COMPONENT "lib")
