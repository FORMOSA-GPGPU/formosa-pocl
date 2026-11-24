#include "wg_info.h"

uint _CL_OVERLOADABLE get_sub_group_id() {
    size_t xlanes;
    __asm__ volatile("csrr %0, xlanes" : "=r"(xlanes));
    return __builtin_riscv_fsa_local_linear_id() / xlanes;
}

uint _CL_OVERLOADABLE get_sub_group_local_id() {
    return __builtin_riscv_fsa_lane_id();
}

uint _CL_OVERLOADABLE get_max_sub_group_size() {
    size_t xlanes;
    __asm__ volatile("csrr %0, xlanes" : "=r"(xlanes));
    return xlanes;
}

uint _CL_OVERLOADABLE get_sub_group_size() {
    return __builtin_riscv_fsa_sub_group_size();
}

uint _CL_OVERLOADABLE get_num_sub_groups() {
    size_t local_size = get_local_size(0) * get_local_size(1) * get_local_size(2);
    size_t xlanes;
    __asm__ volatile("csrr %0, xlanes" : "=r"(xlanes));
    return (local_size + xlanes - 1) / xlanes;
}

uint _CL_OVERLOADABLE get_enqueued_num_sub_groups() {
    // Return the same value as get_num_sub_groups() if the kernel is executed
    // with a uniform work-group size.
    // If the kernel is executed with a non-uniform work-group size, return the
    // number of sub-groups in each of the work-groups, that make up the
    // uniform region of the global range.
    return get_num_sub_groups();
}

__local ulong *__pocl_formosa_subgroup_scratch(void) {
    return (__local ulong *)get_wg_info()->local_memory_base;
}

#define SUBGROUP_DATA(TYPE)                                                   \
    volatile __local TYPE *data = (volatile __local TYPE *)(                  \
        __pocl_formosa_subgroup_scratch() +                                  \
        get_sub_group_id() * get_max_sub_group_size());                       \
    uint lane = get_sub_group_local_id();                                     \
    data[lane] = value;                                                       \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE)

#define SUBGROUP_BROADCAST(TYPE)                                              \
    TYPE _CL_OVERLOADABLE _CL_CONVERGENT                                      \
    sub_group_broadcast(TYPE value, uint source) {                            \
        SUBGROUP_DATA(TYPE);                                                 \
        TYPE result = data[source];                                          \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                               \
        return result;                                                       \
    }

// Serial local-memory reductions; use lane-exchange hardware if needed.
#define SUBGROUP_FOLD(TYPE, NAME, COUNT, IDENTITY, EXPR)                       \
    TYPE _CL_OVERLOADABLE _CL_CONVERGENT NAME(TYPE value) {                    \
        SUBGROUP_DATA(TYPE);                                                 \
        TYPE a = IDENTITY;                                                   \
        for (uint i = 0; i < (COUNT); ++i) {                                  \
            TYPE b = data[i];                                                \
            a = (EXPR);                                                      \
        }                                                                   \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                               \
        return a;                                                            \
    }

#define SUBGROUP_OP(TYPE, OP, IDENTITY, EXPR)                                 \
    SUBGROUP_FOLD(TYPE, sub_group_reduce_##OP, get_sub_group_size(),          \
                  IDENTITY, EXPR)                                           \
    SUBGROUP_FOLD(TYPE, sub_group_scan_inclusive_##OP, lane + 1, IDENTITY,     \
                  EXPR)                                                     \
    SUBGROUP_FOLD(TYPE, sub_group_scan_exclusive_##OP, lane, IDENTITY, EXPR)

#define SUBGROUP_TYPE(TYPE, MINIMUM, MAXIMUM, ADD, MIN, MAX)                  \
    SUBGROUP_BROADCAST(TYPE)                                                  \
    SUBGROUP_OP(TYPE, add, (TYPE)0, ADD)                                      \
    SUBGROUP_OP(TYPE, min, MAXIMUM, MIN)                                      \
    SUBGROUP_OP(TYPE, max, MINIMUM, MAX)

SUBGROUP_TYPE(int, INT_MIN, INT_MAX, (int)((uint)a + (uint)b), min(a, b),
              max(a, b))
SUBGROUP_TYPE(uint, 0, UINT_MAX, a + b, min(a, b), max(a, b))
SUBGROUP_TYPE(long, LONG_MIN, LONG_MAX, (long)((ulong)a + (ulong)b), min(a, b),
              max(a, b))
SUBGROUP_TYPE(ulong, 0, ULONG_MAX, a + b, min(a, b), max(a, b))
SUBGROUP_TYPE(float, -INFINITY, INFINITY, a + b, fmin(a, b), fmax(a, b))
#ifdef cl_khr_fp64
SUBGROUP_TYPE(double, -(double)INFINITY, (double)INFINITY, a + b, fmin(a, b),
              fmax(a, b))
#endif
#ifdef cl_khr_fp16
SUBGROUP_TYPE(half, -(half)INFINITY, (half)INFINITY, a + b, fmin(a, b),
              fmax(a, b))
#endif

int _CL_OVERLOADABLE _CL_CONVERGENT sub_group_any(int predicate) {
    return sub_group_reduce_max((uint)(predicate != 0));
}

int _CL_OVERLOADABLE _CL_CONVERGENT sub_group_all(int predicate) {
    return sub_group_reduce_min((uint)(predicate != 0));
}
