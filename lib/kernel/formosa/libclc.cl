/* OpenCL built-in library: libclc math for Formosa

   Copyright (c) 2026 pocl developers
   Copyright (c) 2020 Isuru Fernando

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include "../templates.h"
#include "../libclc/misc.h"
#include "../libclc/vtables.h"

DEFINE_EXPR_V_VI (rootn, rootn (a, (jtype)b))

DEFINE_EXPR_V_VVV (fnma, fma (-a, b, c))

DEFINE_EXPR_V_VPV (modf, ({
  vtype tr = (vtype)trunc(a);
  *b = tr;
  vtype ret = a - tr;
  copysign((isinf(a) ? (vtype)0.0f : ret), a);
}))

/* Keep vector elements sequential to fit the per-thread stack. */
#define VECTOR_OVERLOAD(NAME, TYPE, WIDTH)                                     \
  TYPE##WIDTH _CL_OVERLOADABLE NAME (TYPE##WIDTH x)                              \
  {                                                                          \
    TYPE##WIDTH result;                                                       \
    _Pragma ("clang loop unroll(disable)")                                     \
    for (int i = 0; i < WIDTH; ++i)                                            \
      result[i] = NAME (x[i]);                                                 \
    return result;                                                            \
  }

#define VECTOR_OVERLOADS(NAME, TYPE)                                           \
  VECTOR_OVERLOAD (NAME, TYPE, 2)                                              \
  VECTOR_OVERLOAD (NAME, TYPE, 3)                                              \
  VECTOR_OVERLOAD (NAME, TYPE, 4)                                              \
  VECTOR_OVERLOAD (NAME, TYPE, 8)                                              \
  VECTOR_OVERLOAD (NAME, TYPE, 16)

#define BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, WIDTH)                              \
  TYPE##WIDTH _CL_OVERLOADABLE NAME(TYPE##WIDTH x, YTYPE##WIDTH y)               \
  {                                                                          \
    TYPE##WIDTH result;                                                       \
    _Pragma("clang loop unroll(disable)")                                     \
    for (int i = 0; i < WIDTH; ++i)                                            \
      result[i] = NAME(x[i], y[i]);                                            \
    return result;                                                            \
  }

#define BINARY_VECTOR_OVERLOADS(NAME, TYPE, YTYPE)                                    \
  BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, 2)                                       \
  BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, 3)                                       \
  BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, 4)                                       \
  BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, 8)                                       \
  BINARY_VECTOR_OVERLOAD(NAME, TYPE, YTYPE, 16)

#define REMQUO_VECTOR_OVERLOAD(TYPE, WIDTH)                                   \
  TYPE##WIDTH _CL_OVERLOADABLE remquo(TYPE##WIDTH x, TYPE##WIDTH y,             \
                                      __private int##WIDTH *q)                \
  {                                                                          \
    TYPE##WIDTH result;                                                       \
    int##WIDTH quotient;                                                      \
    _Pragma("clang loop unroll(disable)")                                     \
    for (int i = 0; i < WIDTH; ++i) {                                          \
      int scalar_quotient;                                                    \
      result[i] = remquo(x[i], y[i], &scalar_quotient);                          \
      quotient[i] = scalar_quotient;                                           \
    }                                                                        \
    *q = quotient;                                                             \
    return result;                                                            \
  }                                                                          \
  IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE##WIDTH, int##WIDTH, __local)  \
  IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE##WIDTH, int##WIDTH, __global) \
  IF_GEN_AS(IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE##WIDTH,             \
                                             int##WIDTH, __generic))

#define REMQUO_OVERLOADS(TYPE)                                                \
  IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE, int, __local)                \
  IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE, int, __global)               \
  IF_GEN_AS(IMPLEMENT_BUILTIN_V_VVPJ_ADDRSPACE(remquo, TYPE, int, __generic))   \
  REMQUO_VECTOR_OVERLOAD(TYPE, 2)                                             \
  REMQUO_VECTOR_OVERLOAD(TYPE, 3)                                             \
  REMQUO_VECTOR_OVERLOAD(TYPE, 4)                                             \
  REMQUO_VECTOR_OVERLOAD(TYPE, 8)                                             \
  REMQUO_VECTOR_OVERLOAD(TYPE, 16)

#define SINGLEVEC
#include "../libclc/singlevec.h"
#define vtype float
#define v2type v2float
#define itype int
#define utype uint
#define as_vtype as_float
#define as_itype as_int
#define as_utype as_uint
#define convert_vtype convert_float
#define inttype int
#define uinttype uint
#define convert_itype convert_int
#define convert_utype convert_uint
#define convert_inttype convert_int
#define convert_uinttype convert_uint
#include "../libclc/sincos_helpers_fp32.h"
#include "../libclc/acosh_fp32.cl"
#include "../libclc/asinh_fp32.cl"
#include "../libclc/atanh_fp32.cl"
#include "../libclc/log1p_fp32.cl"
#include "../libclc/expm1_fp32.cl"
#include "../libclc/hypot_fp32.cl"
#include "../libclc/ilogb_fp32.cl"
#include "../libclc/logb_fp32.cl"
#include "../libclc/frfrexp_fp32.cl"
#include "../libclc/expfrexp_fp32.cl"
#include "../libclc/ocml_helpers.h"
#define FLOAT_SPECIALIZATION
#define HAVE_FMA32 1
#include "../libclc/ocml_helpers_impl.cl"
#undef HAVE_FMA32
#undef FLOAT_SPECIALIZATION
#include "../libclc/pow_helpers_fp32.cl"
#include "../libclc/rootn_fp32.cl"
#include "../libclc/remainder_fp32.cl"
#undef X_GT_Y
#undef X_LT_Y
#define ADDRSPACE private
#undef OCML_ATTR
#define OCML_ATTR __attribute__((always_inline, overloadable))
#include "../libclc/remquo_fp32.cl"
#undef OCML_ATTR
#define OCML_ATTR __attribute__((always_inline, const, overloadable))
#undef ADDRSPACE
#undef X_GT_Y
#undef X_LT_Y
#undef X_GT_Y_BITS
#undef BITS
#undef vtype
#undef v2type
#undef itype
#undef utype
#undef as_vtype
#undef as_itype
#undef as_utype
#undef convert_vtype
#undef inttype
#undef uinttype
#undef convert_itype
#undef convert_utype
#undef convert_inttype
#undef convert_uinttype

VECTOR_OVERLOADS (log1p, float)
VECTOR_OVERLOADS (acosh, float)
VECTOR_OVERLOADS (asinh, float)
VECTOR_OVERLOADS (atanh, float)
VECTOR_OVERLOADS (tgamma, float)
VECTOR_OVERLOADS (expm1, float)
VECTOR_OVERLOADS (logb, float)
BINARY_VECTOR_OVERLOADS(hypot, float, float)
BINARY_VECTOR_OVERLOADS(rootn, float, int)
BINARY_VECTOR_OVERLOADS(remainder, float, float)
IMPLEMENT_BUILTIN_K_V(ilogb, int2, float2, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int3, float3, lo, s2)
IMPLEMENT_BUILTIN_K_V(ilogb, int4, float4, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int8, float8, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int16, float16, lo, hi)
REMQUO_OVERLOADS(float)

#ifdef cl_khr_fp64
#define vtype double
#define v2type v2double
#define itype long
#define utype ulong
#define as_vtype as_double
#define as_itype as_long
#define as_utype as_ulong
#define convert_vtype convert_double
#define convert_utype convert_ulong
#define convert_uinttype convert_uint
#define inttype int
#define uinttype uint
#define convert_itype convert_long
#define convert_inttype convert_int
#include "../libclc/sincos_helpers_fp64.h"
#include "../libclc/ep_log.h"
#include "../libclc/ep_log_fp64.cl"
#include "../libclc/log1p_fp64.cl"
#include "../libclc/acosh_fp64.cl"
#include "../libclc/asinh_fp64.cl"
#include "../libclc/atanh_fp64.cl"
#include "../libclc/expm1_fp64.cl"
#include "../libclc/hypot_fp64.cl"
#include "../libclc/ilogb_fp64.cl"
#include "../libclc/logb_fp64.cl"
#include "../libclc/frfrexp_fp64.cl"
#include "../libclc/expfrexp_fp64.cl"
#include "../libclc/ocml_helpers.h"
#define DOUBLE_SPECIALIZATION
#define HAVE_FMA64 1
#include "../libclc/ocml_helpers_impl.cl"
#undef HAVE_FMA64
#undef DOUBLE_SPECIALIZATION
#include "../libclc/pow_helpers_fp64.cl"
#include "../libclc/rootn_fp64.cl"
#include "../libclc/remainder_fp64.cl"
#undef X_GT_Y
#undef X_LT_Y
#define ADDRSPACE private
#undef OCML_ATTR
#define OCML_ATTR __attribute__((always_inline, overloadable))
#include "../libclc/remquo_fp64.cl"
#undef OCML_ATTR
#define OCML_ATTR __attribute__((always_inline, const, overloadable))
#undef ADDRSPACE
#undef X_GT_Y
#undef X_LT_Y
#undef X_GT_Y_BITS
#undef BITS
#undef vtype
#undef v2type
#undef itype
#undef utype
#undef as_vtype
#undef as_itype
#undef as_utype
#undef convert_vtype
#undef convert_utype
#undef convert_uinttype
#undef inttype
#undef uinttype
#undef convert_itype
#undef convert_inttype

VECTOR_OVERLOADS (log1p, double)
VECTOR_OVERLOADS (acosh, double)
VECTOR_OVERLOADS (asinh, double)
VECTOR_OVERLOADS (atanh, double)
VECTOR_OVERLOADS (tgamma, double)
VECTOR_OVERLOADS (expm1, double)
VECTOR_OVERLOADS (logb, double)
BINARY_VECTOR_OVERLOADS(hypot, double, double)
BINARY_VECTOR_OVERLOADS(rootn, double, int)
BINARY_VECTOR_OVERLOADS(remainder, double, double)
IMPLEMENT_BUILTIN_K_V(ilogb, int2, double2, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int3, double3, lo, s2)
IMPLEMENT_BUILTIN_K_V(ilogb, int4, double4, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int8, double8, lo, hi)
IMPLEMENT_BUILTIN_K_V(ilogb, int16, double16, lo, hi)
REMQUO_OVERLOADS(double)
#endif

#undef SINGLEVEC
#undef REMQUO_OVERLOADS
#undef REMQUO_VECTOR_OVERLOAD
#undef BINARY_VECTOR_OVERLOADS
#undef BINARY_VECTOR_OVERLOAD
#undef VECTOR_OVERLOADS
#undef VECTOR_OVERLOAD
