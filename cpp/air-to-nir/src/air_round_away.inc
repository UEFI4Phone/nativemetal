// SPDX-License-Identifier: BSD-2-Clause-Patent
// MSL round breaks ties away from zero, unlike rint. Adding 0.5 before
// floor also rounds the float immediately below 0.5 up to 1.
nir_def *round_away(nir_def *x) {
    nir_def *magnitude = nir_fabs(&b_, x);
    nir_def *whole = nir_ffloor(&b_, magnitude);
    nir_def *fraction = nir_fsub(&b_, magnitude, whole);
    nir_def *up = nir_fge(&b_, fraction, nir_imm_floatN_t(&b_, 0.5, x->bit_size));
    nir_def *result = nir_bcsel(&b_, up, nir_fadd_imm(&b_, whole, 1.0), whole);
    return nir_ior(&b_, result, nir_iand_imm(&b_, x, UINT64_C(1) << (x->bit_size - 1)));
}
