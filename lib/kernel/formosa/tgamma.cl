/*===--------------------------------------------------------------------------
 *                   ROCm Device Libraries
 *
 * This file is distributed under the University of Illinois Open Source
 * License. See ../ocml/LICENSE.TXT for details.
 *===------------------------------------------------------------------------*/

#include "../templates.h"

/* Adapted from ocml/src/tgammaF.cl and tgammaD.cl using OpenCL builtins. */
_CL_OVERLOADABLE _CL_READNONE float
tgamma(float x)
{
    if (x < 0.0f && trunc(x) == x)
        return NAN;
    const float pi = 0x1.921fb6p+1f;
    const float sqrt2pi = 0x1.40d932p+1f;
    const float sqrtpiby2 = 0x1.40d932p+0f;
    float ax = fabs(x);
    float ret;

    if (ax > 0.0125f) {
        float d = 1.0f;
        if (x < 1.0f) {
            d = fma((ax + 3.0f), ax, 2.0f) * ax;
            ax = ax + 3.0f;
        } else if (ax < 2.0f) {
            d = fma(ax, ax, ax);
            ax = ax + 2.0f;
        } else if (ax < 3.0f) {
            d = ax;
            ax = ax + 1.0f;
        }

        float t1 = powr(ax, fma(ax, 0.5f, -0.25f));
        float t2 = exp(-ax);
        float xr = 1.0f / ax;
        float pt = xr*fma(xr, fma(xr, -139.0f/51840.0f, 1.0f/288.0f), 1.0f/12.0f);
        if (x > 0.0f) {
            float p = sqrt2pi*t2*t1*t1 / d;
            ret = fma(p, pt, p);
            ret = x > 0x1.18521ep+5f ? INFINITY : ret;
        } else {
            float n = rint(x);
            float s = sinpi(x - n);
            if ((int)n & 1)
                s = -s;
            float p = s*x*t2*t1;
            ret = (-sqrtpiby2*d / fma(p, pt, p)) / t1;
            ret = x < -42.0f ? 0.0f : ret;
        }
    } else {
        float p = fma(ax,
                      fma(ax,
                          fma(ax, 0.95758557809281868459f, -0.90729132749086121523f),
                          0.98905552641429454945f),
                      -0.57721566471808262829f);
        if (!signbit(x) && !isnan(x))
            ret = 1.0f / ax + p;
        else
            ret = pi / (fma(ax, p, 1.0f) * sinpi(x));
    }
    return ret;
}

#ifdef cl_khr_fp64
_CL_OVERLOADABLE _CL_READNONE double
tgamma(double x)
{
    if (x < 0.0 && trunc(x) == x)
        return NAN;
    const double pi = 3.14159265358979323846;
    double ax = fabs(x);
    double ret;

    if (ax > 0x1.0p-11) {
        double nterm = 1.0;
        double dterm = 1.0;
        double z = ax;
        if (ax < 4.5) {
            if (ax < 1.0) {
                dterm = z;
                z += 1.0;
            } else if (ax < 3.0) {
                ;
            } else if (ax < 4.0) {
                z -= 1.0;
                nterm = z;
            }
        } else if (ax < 5.5) {
            dterm = fma(z,z,z);
            z += 2.0;
        } else if (ax < 6.5) {
            dterm = z;
            z += 1.0;
        }

        double negadj = 1.0;
        if (x < 0.0)
            negadj = -x * sinpi(x);

        double etonegz = exp(-z);

        if (z < 4.5) {
            const double rn0 =     297.312130630940277;
            const double rn1 =   16926.1409177878806;
            const double rn2 =  131675.407800922036;
            const double rn3 =  344586.743316038732;
            const double rn4 =  440619.954224349898;
            const double rn5 =  275507.567385621460;
            const double rn6 =   84657.9644812230335;

            const double rd0 =       1.00000000000000000;
            const double rd1 =     -13.3400904528209096;
            const double rd2 =    3270.94389286527964;
            const double rd3 =   41972.5365974090031;
            const double rd4 =  123293.896672792281;
            const double rd5 =  166739.899991898533;
            const double rd6 =  107097.146935059144;
            const double rd7 =   33773.6414083704053;

            double num = fma(z,
                            fma(z,
                                fma(z,
                                    fma(z,
                                        fma(z,
                                            fma(z, rn6, rn5), rn4),
                                        rn3), rn2), rn1), rn0) * nterm;

            double den = fma(z,
                            fma(z,
                                fma(z,
                                    fma(z,
                                        fma(z,
                                            fma(z,
                                                fma(z, rd7, rd6), rd5),
                                            rd4), rd3), rd2), rd1), rd0) * dterm;

            double zpow = powr(z, z+0.5);
            if (x >= 0.0)
                ret = etonegz * zpow * (num / den);
            else {
                ret = den*pi / (negadj*etonegz*zpow*num);
            }
        } else {
            const double c0  =  2.5066282746310007;
            const double c1  =  0.20888568955258338;
            const double c2  =  0.008703570398024307;
            const double c3  = -0.0067210904740298821;
            const double c4  = -0.00057520123811017124;
            const double c5  =  0.0019652948815832029;
            const double c6  =  0.00017478252120455912;
            const double c7  = -0.0014843411351582762;
            const double c8  = -0.00012963757321125544;
            const double c9  =  0.0021043112297532062;
            const double c10 =  0.00018059994565555043;
            const double c11 = -0.0047987856705463457;
            const double c12 = -0.0004073678593815252;
            const double c13 =  0.01605085033194459500;
            const double c14 =  0.0013539922801590941;
            const double c15 = -0.074015421268427375;
            const double c16 = -0.0062208086788087787;
            const double c17 =  0.45004033385625097;

            double rz = 1.0 / z;
            double poly = fma(rz, fma(rz, fma(rz, fma(rz, fma(rz,
                          fma(rz, fma(rz, fma(rz, fma(rz, fma(rz,
                          fma(rz, fma(rz, fma(rz, fma(rz, fma(rz,
                          fma(rz, fma(rz,
                          c17, c16), c15), c14), c13), c12), c11), c10), c9), c8),
                               c7), c6), c5), c4), c3), c2), c1), c0);

            double zpow = powr(z, fma(0.5, z, -0.25));
            if (x >= 0.0) {
                ret = etonegz*zpow*zpow*poly / dterm;
                ret = x > 0x1.573fae561f647p+7 ? INFINITY : ret;
            } else if (x < 0.0) {
                if (x >= -170.5)
                    ret = pi*dterm / (etonegz*zpow*zpow*poly*negadj);
                else if (x >= -184.0)
                    ret = (pi*dterm / (etonegz*zpow*poly)) / (zpow*negadj);
                else
                    ret = copysign(0.0, negadj);
            } else
                ret = x;
        }
    } else {
        const double c0 = -0x1.2788cfc6fb619p-1;
        const double c1 =  0x1.fa658c23b1578p-1;
        const double c2 = -0x1.d0a118f324b63p-1;
        const double c3 =  0x1.f6a51055096b5p-1;
        ret = fma(x, fma(x, fma(x, c3, c2), c1), c0) + 1.0 / x;
    }
    return ret;
}
#endif
