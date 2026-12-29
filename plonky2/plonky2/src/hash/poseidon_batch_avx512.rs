//! Eight independent, protocol-identical Goldilocks Poseidon permutations.
//!
//! Instead of sparse partial-round matrices with arbitrary field coefficients,
//! use the original small-coefficient MDS in every round. Forward substitution
//! moves the linear coordinates' constants into one scalar per partial round
//! and a final residual vector. This strategy is also described in Plonky3's
//! `poseidon1/src/internal.rs::textbook_partial_permute_state`; the parameters
//! here are exclusively Pearl/Plonky2's, NOT Plonky3's different Poseidon hash.
//!
//! The MDS uses the same 3 x 4 FFT factorization as our scalar implementation,
//! but splits each lane into 32-bit limbs and delays reduction to the output.

use core::arch::x86_64::*;
use core::ops::{Add, Sub};

use plonky2_field::goldilocks_field::GoldilocksField as F;
use plonky2_field::ops::Square;
use plonky2_field::packable::Packable;
#[cfg(test)]
use plonky2_field::packed::PackedField;
use plonky2_field::types::Field;

use crate::hash::poseidon::{
    Poseidon, ALL_ROUND_CONSTANTS, HALF_N_FULL_ROUNDS, N_PARTIAL_ROUNDS, N_ROUNDS, SPONGE_WIDTH,
};

type P = <F as Packable>::Packing;
const MODULUS: u128 = 0xffff_ffff_0000_0001;
const EPSILON: i64 = 0xffff_ffff;

// The integer factorization below is specific to these exact coefficients.
const _: () = {
    let expected_circ = [17, 15, 41, 16, 2, 28, 13, 13, 39, 18, 34, 20];
    let mut i = 0;
    while i < SPONGE_WIDTH {
        assert!(F::MDS_MATRIX_CIRC[i] == expected_circ[i]);
        assert!(F::MDS_MATRIX_DIAG[i] == if i == 0 { 8 } else { 0 });
        i += 1;
    }
};

/// Maintain `original_state = transformed_state + offset` between rounds.
/// Only coordinate zero is nonlinear, so its offset is consumed before x^7;
/// all remaining offsets are carried through the linear MDS to the next round.
const fn partial_constants() -> ([u64; N_PARTIAL_ROUNDS], [u64; SPONGE_WIDTH]) {
    let mut scalar = [0; N_PARTIAL_ROUNDS];
    let mut offset = [0u64; SPONGE_WIDTH];
    let mut round = 0;
    while round < N_PARTIAL_ROUNDS {
        let mut remainder = [0u64; SPONGE_WIDTH];
        let mut i = 0;
        while i < SPONGE_WIDTH {
            let c = ALL_ROUND_CONSTANTS[(round + HALF_N_FULL_ROUNDS) * SPONGE_WIDTH + i];
            let sum = ((offset[i] as u128 + c as u128) % MODULUS) as u64;
            if i == 0 {
                scalar[round] = sum;
            } else {
                remainder[i] = sum;
            }
            i += 1;
        }
        let mut row = 0;
        while row < SPONGE_WIDTH {
            let mut sum = remainder[row] as u128 * F::MDS_MATRIX_DIAG[row] as u128;
            let mut col = 0;
            while col < SPONGE_WIDTH {
                sum +=
                    remainder[(row + col) % SPONGE_WIDTH] as u128 * F::MDS_MATRIX_CIRC[col] as u128;
                col += 1;
            }
            offset[row] = (sum % MODULUS) as u64;
            row += 1;
        }
        round += 1;
    }
    (scalar, offset)
}

const PARTIAL_CONSTANTS: ([u64; N_PARTIAL_ROUNDS], [u64; SPONGE_WIDTH]) = partial_constants();

#[derive(Copy, Clone)]
#[repr(transparent)]
struct Word(__m512i);

impl Add for Word {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: this entire module is compiled only for the native AVX-512 packing.
        Self(unsafe { _mm512_add_epi64(self.0, rhs.0) })
    }
}

impl Sub for Word {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm512_sub_epi64(self.0, rhs.0) })
    }
}

impl Word {
    #[inline(always)]
    fn shl<const N: u32>(self) -> Self {
        Self(unsafe { _mm512_slli_epi64::<N>(self.0) })
    }
}

#[inline(always)]
fn fft4(x: [Word; 4]) -> (Word, (Word, Word), Word) {
    let a = x[0] + x[2];
    let b = x[1] + x[3];
    (a + b, (x[0] - x[2], x[3] - x[1]), a - b)
}

#[inline(always)]
fn ifft4(y: (Word, (Word, Word), Word)) -> [Word; 4] {
    let a = y.0 + y.2;
    let b = y.0 - y.2;
    [a + y.1 .0, b - y.1 .1, a - y.1 .0, b + y.1 .1]
}

#[inline(always)]
fn mds_limb(s: [Word; SPONGE_WIDTH]) -> [Word; SPONGE_WIDTH] {
    let (a0, (b0r, b0i), c0) = fft4([s[0], s[3], s[6], s[9]]);
    let (a1, (b1r, b1i), c1) = fft4([s[1], s[4], s[7], s[10]]);
    let (a2, (b2r, b2i), c2) = fft4([s[2], s[5], s[8], s[11]]);
    let sum = a0 + a1 + a2;
    let a0_out = (sum + a2).shl::<4>();
    let a1_out = (sum + a0).shl::<4>();
    let a2_out = (sum + a1).shl::<4>();

    let b0r_out = b0r.shl::<1>() + b0i + b1r + b1i.shl::<4>() + b2r - b2i.shl::<2>();
    let b0i_out = b0i.shl::<1>() - b0r - b1r.shl::<4>() + b1i + b2r.shl::<2>() + b2i;
    let b1r_out = b1r.shl::<1>() + b1i - b0r.shl::<2>() - b0i + b2r + b2i.shl::<4>();
    let b1i_out = b0r - b0i.shl::<2>() - b1r + b1i.shl::<1>() - b2r.shl::<4>() + b2i;
    let b2r_out = b0r.shl::<4>() - b0i - b1r.shl::<2>() - b1i + b2r.shl::<1>() + b2i;
    let b2i_out = b0r + b0i.shl::<4>() + b1r - b1i.shl::<2>() - b2r + b2i.shl::<1>();

    let zero = Word(unsafe { _mm512_setzero_si512() });
    let c0_out = c2.shl::<3>() - c0 - c1.shl::<1>();
    let c1_out = zero - c0.shl::<3>() - c1 - c2.shl::<1>();
    let c2_out = c0.shl::<1>() - c1.shl::<3>() - c2;

    let [r0, r3, r6, r9] = ifft4((a0_out, (b0r_out, b0i_out), c0_out));
    let [r1, r4, r7, r10] = ifft4((a1_out, (b1r_out, b1i_out), c1_out));
    let [r2, r5, r8, r11] = ifft4((a2_out, (b2r_out, b2i_out), c2_out));
    [
        r0 + s[0].shl::<3>(),
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        r8,
        r9,
        r10,
        r11,
    ]
}

#[inline(always)]
unsafe fn reduce_limbs(low: Word, high: Word) -> __m512i {
    // Both limbs may grow through three linear layers, each with row sum at
    // most 264. Thus each is at most 264^3*(2^32-1) < 2^57. The high word of
    // low + 2^32*high remains below 2^25, so one bounded Goldilocks fold fits.
    let mask = _mm512_set1_epi64(EPSILON);
    let lo = _mm512_add_epi64(low.0, _mm512_slli_epi64::<32>(high.0));
    let carry = _mm512_cmplt_epu64_mask(lo, low.0);
    let hi = _mm512_add_epi64(
        _mm512_srli_epi64::<32>(high.0),
        _mm512_maskz_mov_epi64(carry, _mm512_set1_epi64(1)),
    );
    let correction = _mm512_mul_epu32(hi, mask);
    let sum = _mm512_add_epi64(lo, correction);
    let overflow = _mm512_cmplt_epu64_mask(sum, lo);
    _mm512_mask_add_epi64(sum, overflow, sum, mask)
}

#[inline(always)]
fn mds(state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    // SAFETY: P is the repr(transparent) eight-Goldilocks-lane packing selected
    // by this module's cfg. Every u64 is a valid (possibly noncanonical) field
    // representation. Transmute by value avoids any reference/alignment casts.
    unsafe {
        let raw: [__m512i; SPONGE_WIDTH] = core::mem::transmute(state);
        let mask = _mm512_set1_epi64(EPSILON);
        let low = mds_limb(raw.map(|x| Word(_mm512_and_si512(x, mask))));
        let high = mds_limb(raw.map(|x| Word(_mm512_srli_epi64::<32>(x))));
        let result: [__m512i; SPONGE_WIDTH] =
            core::array::from_fn(|i| reduce_limbs(low[i], high[i]));
        core::mem::transmute(result)
    }
}

#[inline(always)]
fn sbox(x: P) -> P {
    let x2 = x.square();
    let x3 = x2 * x;
    x3 * x2.square()
}

#[cfg(test)]
#[inline]
fn partial_rounds_delayed_three(mut state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    // Only coordinate zero is nonlinear. Carry the other eleven coordinates
    // as unreduced integer limbs through three linear rounds. This preserves
    // the same field values while avoiding eleven reductions per inner round.
    for constants in PARTIAL_CONSTANTS.0.chunks(3) {
        unsafe {
            let raw: [__m512i; SPONGE_WIDTH] = core::mem::transmute(state);
            let mask = _mm512_set1_epi64(EPSILON);
            let mut low = raw.map(|x| Word(_mm512_and_si512(x, mask)));
            let mut high = raw.map(|x| Word(_mm512_srli_epi64::<32>(x)));
            for &constant in constants {
                let coordinate: P = core::mem::transmute(reduce_limbs(low[0], high[0]));
                let nonlinear: __m512i = core::mem::transmute(
                    sbox(coordinate + F::from_canonical_u64(constant)));
                low[0] = Word(_mm512_and_si512(nonlinear, mask));
                high[0] = Word(_mm512_srli_epi64::<32>(nonlinear));
                low = mds_limb(low);
                high = mds_limb(high);
            }
            let result: [__m512i; SPONGE_WIDTH] =
                core::array::from_fn(|i| reduce_limbs(low[i], high[i]));
            state = core::mem::transmute(result);
        }
    }
    for (value, constant) in state.iter_mut().zip(PARTIAL_CONSTANTS.1) {
        *value += F::from_canonical_u64(constant);
    }
    state
}

/// Apply the circulant part of the MDS in the frequency representation used by
/// `mds_limb`. The input and output use the same group-major layout as
/// `frequency_state`: `(a0, a1, a2, b0r, b1r, b2r, b0i, b1i, b2i, c0, c1, c2)`.
#[inline(always)]
fn frequency_mds(z: [Word; SPONGE_WIDTH]) -> [Word; SPONGE_WIDTH] {
    let a0 = z[0];
    let a1 = z[1];
    let a2 = z[2];
    let sum = a0 + a1 + a2;
    let a0_out = (sum + a2).shl::<4>();
    let a1_out = (sum + a0).shl::<4>();
    let a2_out = (sum + a1).shl::<4>();

    let b0r = z[3];
    let b1r = z[4];
    let b2r = z[5];
    let b0i = z[6];
    let b1i = z[7];
    let b2i = z[8];
    let b0r_out = b0r.shl::<1>() + b0i + b1r + b1i.shl::<4>() + b2r - b2i.shl::<2>();
    let b0i_out = b0i.shl::<1>() - b0r - b1r.shl::<4>() + b1i + b2r.shl::<2>() + b2i;
    let b1r_out = b1r.shl::<1>() + b1i - b0r.shl::<2>() - b0i + b2r + b2i.shl::<4>();
    let b1i_out = b0r - b0i.shl::<2>() - b1r + b1i.shl::<1>() - b2r.shl::<4>() + b2i;
    let b2r_out = b0r.shl::<4>() - b0i - b1r.shl::<2>() - b1i + b2r.shl::<1>() + b2i;
    let b2i_out = b0r + b0i.shl::<4>() + b1r - b1i.shl::<2>() - b2r + b2i.shl::<1>();

    let zero = Word(unsafe { _mm512_setzero_si512() });
    let c0 = z[9];
    let c1 = z[10];
    let c2 = z[11];
    let c0_out = c2.shl::<3>() - c0 - c1.shl::<1>();
    let c1_out = zero - c0.shl::<3>() - c1 - c2.shl::<1>();
    let c2_out = c0.shl::<1>() - c1.shl::<3>() - c2;

    [
        a0_out,
        a1_out,
        a2_out,
        b0r_out,
        b1r_out,
        b2r_out,
        b0i_out,
        b1i_out,
        b2i_out,
        c0_out,
        c1_out,
        c2_out,
    ]
}

/// Transform the coordinate-major limb state into the frequency layout used
/// by `frequency_mds`. This is the `T` part of the existing `U * B * T` MDS
/// factorization.
#[inline(always)]
fn frequency_state(s: [Word; SPONGE_WIDTH]) -> [Word; SPONGE_WIDTH] {
    let (a0, (b0r, b0i), c0) = fft4([s[0], s[3], s[6], s[9]]);
    let (a1, (b1r, b1i), c1) = fft4([s[1], s[4], s[7], s[10]]);
    let (a2, (b2r, b2i), c2) = fft4([s[2], s[5], s[8], s[11]]);
    [
        a0, a1, a2, b0r, b1r, b2r, b0i, b1i, b2i, c0, c1, c2,
    ]
}

/// Convert the frequency result `w = B * T(state)` back to coordinate order.
/// The separate `nonlinear` term is the diagonal `8 * e_0 * state[0]` part of
/// the MDS; it is already split into the same low/high limb representation.
#[inline(always)]
fn coordinate_state(w: [Word; SPONGE_WIDTH], nonlinear: Word) -> [Word; SPONGE_WIDTH] {
    let [r0, r3, r6, r9] = ifft4((w[0], (w[3], w[6]), w[9]));
    let [r1, r4, r7, r10] = ifft4((w[1], (w[4], w[7]), w[10]));
    let [r2, r5, r8, r11] = ifft4((w[2], (w[5], w[8]), w[11]));
    [
        r0 + nonlinear,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        r8,
        r9,
        r10,
        r11,
    ]
}

/// Form `T * (U * w + 8 * e_0 * n)` without materializing coordinate order.
/// For the transform pair in this module, `T * U = diag(4, 2, 2, 4)` in each
/// four-element frequency group. Only coordinate zero receives the diagonal
/// MDS term, whose frequency image is `(8*n, 8*n, 0, 8*n)` in group zero.
#[cfg(test)]
#[inline(always)]
fn next_frequency_state_v1(w: [Word; SPONGE_WIDTH], nonlinear: Word) -> [Word; SPONGE_WIDTH] {
    [
        w[0].shl::<2>() + nonlinear,
        w[1].shl::<2>(),
        w[2].shl::<2>(),
        w[3].shl::<1>() + nonlinear,
        w[4].shl::<1>(),
        w[5].shl::<1>(),
        w[6].shl::<1>(),
        w[7].shl::<1>(),
        w[8].shl::<1>(),
        w[9].shl::<2>() + nonlinear,
        w[10].shl::<2>(),
        w[11].shl::<2>(),
    ]
}

/// Form `D * w + (new_n - U(w)[0]) * T(e_0)` for the next partial round.
/// The previous diagonal term cancels algebraically before this transform, so
/// only the raw `U(w)[0]` is needed here.
#[inline(always)]
fn next_frequency_replaced_state(
    w: [Word; SPONGE_WIDTH],
    delta: Word,
) -> [Word; SPONGE_WIDTH] {
    [
        w[0].shl::<2>() + delta,
        w[1].shl::<2>(),
        w[2].shl::<2>(),
        w[3].shl::<1>() + delta,
        w[4].shl::<1>(),
        w[5].shl::<1>(),
        w[6].shl::<1>(),
        w[7].shl::<1>(),
        w[8].shl::<1>(),
        w[9].shl::<2>() + delta,
        w[10].shl::<2>(),
        w[11].shl::<2>(),
    ]
}

/// Run the partial rounds while retaining the frequency representation between
/// consecutive MDS layers in each three-round chunk. Coordinate zero is kept
/// separately so the next S-box input needs no inverse-transform division.
#[cfg(test)]
#[inline]
fn partial_rounds_frequency_v1(mut state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    // Keep the existing three-round chunk bound. A T-frequency component is
    // bounded by 4 times the coordinate bound, and the largest absolute row
    // sum of B is 64, so every B output used here is below
    // 256 * 264^2 * (2^32 - 1) < 2^57. The final coordinate state retains the
    // original 264^3 bound used by `reduce_limbs`; the post-final T state is
    // deliberately not materialized.
    for constants in PARTIAL_CONSTANTS.0.chunks(3) {
        unsafe {
            let raw: [__m512i; SPONGE_WIDTH] = core::mem::transmute(state);
            let mask = _mm512_set1_epi64(EPSILON);
            let low: [Word; SPONGE_WIDTH] =
                raw.map(|x| Word(_mm512_and_si512(x, mask)));
            let high: [Word; SPONGE_WIDTH] =
                raw.map(|x| Word(_mm512_srli_epi64::<32>(x)));
            let mut frequency_low = frequency_state(low);
            let mut frequency_high = frequency_state(high);
            let mut coordinate_low = low[0];
            let mut coordinate_high = high[0];
            let mut last_w_low = frequency_low;
            let mut last_w_high = frequency_high;
            let mut last_nonlinear_low = Word(_mm512_setzero_si512());
            let mut last_nonlinear_high = Word(_mm512_setzero_si512());

            for (round, &constant) in constants.iter().enumerate() {
                let coordinate: P = core::mem::transmute(reduce_limbs(
                    coordinate_low,
                    coordinate_high,
                ));
                let nonlinear: __m512i = core::mem::transmute(
                    sbox(coordinate + F::from_canonical_u64(constant)),
                );
                let nonlinear_low = Word(_mm512_and_si512(nonlinear, mask));
                let nonlinear_high = Word(_mm512_srli_epi64::<32>(nonlinear));

                // Replace coordinate zero in the transformed state. The raw
                // coordinate is intentionally retained here: using its
                // canonical reduction would add a multiple of the modulus to
                // the unreduced limb state and weaken the growth bound.
                frequency_low[0] = frequency_low[0] + nonlinear_low - coordinate_low;
                frequency_low[3] = frequency_low[3] + nonlinear_low - coordinate_low;
                frequency_low[9] = frequency_low[9] + nonlinear_low - coordinate_low;
                frequency_high[0] = frequency_high[0] + nonlinear_high - coordinate_high;
                frequency_high[3] = frequency_high[3] + nonlinear_high - coordinate_high;
                frequency_high[9] = frequency_high[9] + nonlinear_high - coordinate_high;

                let w_low = frequency_mds(frequency_low);
                let w_high = frequency_mds(frequency_high);
                let diagonal_low = nonlinear_low.shl::<3>();
                let diagonal_high = nonlinear_high.shl::<3>();

                // U(w) + 8*n*e_0 gives the next raw coordinate zero. Keep it
                // explicitly so the following round never needs T^{-1}.
                coordinate_low = w_low[0] + w_low[3] + w_low[9] + diagonal_low;
                coordinate_high = w_high[0] + w_high[3] + w_high[9] + diagonal_high;
                if round + 1 < constants.len() {
                    frequency_low = next_frequency_state_v1(w_low, diagonal_low);
                    frequency_high = next_frequency_state_v1(w_high, diagonal_high);
                }
                last_w_low = w_low;
                last_w_high = w_high;
                last_nonlinear_low = diagonal_low;
                last_nonlinear_high = diagonal_high;
            }

            let coordinate_low = coordinate_state(last_w_low, last_nonlinear_low);
            let coordinate_high = coordinate_state(last_w_high, last_nonlinear_high);
            let result: [__m512i; SPONGE_WIDTH] =
                core::array::from_fn(|i| reduce_limbs(coordinate_low[i], coordinate_high[i]));
            state = core::mem::transmute(result);
        }
    }
    for (value, constant) in state.iter_mut().zip(PARTIAL_CONSTANTS.1) {
        *value += F::from_canonical_u64(constant);
    }
    state
}

/// Run the partial rounds while retaining `w = B * T(state-after-S-box)` in
/// each three-round chunk. The first round replaces coordinate zero before
/// the initial T transform; subsequent rounds use the cancellation
/// `D*w + (new_n - U(w)[0]) * T(e_0)` and avoid carrying the prior diagonal
/// term through the frequency state.
#[inline]
fn partial_rounds(mut state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    // The specialized schedule handles full three-round chunks and one tail
    // round. Fail at compile time if the protocol's round count changes.
    const { assert!(N_PARTIAL_ROUNDS % 3 == 1) };
    // The chunk remains three rounds, so the final coordinate limbs retain the
    // 264^3 * (2^32 - 1) < 2^57 bound used by `reduce_limbs`. For the two
    // carried rounds, T contributes at most 4 and B has maximum row sum 64;
    // each B output is therefore below 256 * 264^2 * (2^32 - 1) < 2^57.
    for constants in PARTIAL_CONSTANTS.0.chunks(3) {
        unsafe {
            let raw: [__m512i; SPONGE_WIDTH] = core::mem::transmute(state);
            let mask = _mm512_set1_epi64(EPSILON);
            let mut low: [Word; SPONGE_WIDTH] =
                raw.map(|x| Word(_mm512_and_si512(x, mask)));
            let mut high: [Word; SPONGE_WIDTH] =
                raw.map(|x| Word(_mm512_srli_epi64::<32>(x)));

            // Round 0: the chunk input already has a valid u64 field
            // representation (possibly noncanonical). Replace coordinate zero
            // before T and immediately form w = B*T(state-after-S-box).
            let coordinate = state[0];
            let nonlinear: __m512i = core::mem::transmute(
                sbox(coordinate + F::from_canonical_u64(constants[0])),
            );
            let nonlinear_low = Word(_mm512_and_si512(nonlinear, mask));
            let nonlinear_high = Word(_mm512_srli_epi64::<32>(nonlinear));
            low[0] = nonlinear_low;
            high[0] = nonlinear_high;
            let mut w_low = frequency_mds(frequency_state(low));
            let mut w_high = frequency_mds(frequency_state(high));
            let mut diagonal_low = nonlinear_low.shl::<3>();
            let mut diagonal_high = nonlinear_high.shl::<3>();

            if constants.len() == 3 {
                // Round 1: U(w)[0] is enough to derive both the next S-box
                // input (U(w)[0] + d) and the cancellation delta (n - U(w)[0]).
                let u_low = w_low[0] + w_low[3] + w_low[9];
                let u_high = w_high[0] + w_high[3] + w_high[9];
                let coordinate: P = core::mem::transmute(reduce_limbs(
                    u_low + diagonal_low,
                    u_high + diagonal_high,
                ));
                let nonlinear: __m512i = core::mem::transmute(
                    sbox(coordinate + F::from_canonical_u64(constants[1])),
                );
                let nonlinear_low = Word(_mm512_and_si512(nonlinear, mask));
                let nonlinear_high = Word(_mm512_srli_epi64::<32>(nonlinear));
                let delta_low = nonlinear_low - u_low;
                let delta_high = nonlinear_high - u_high;
                w_low = frequency_mds(next_frequency_replaced_state(w_low, delta_low));
                w_high = frequency_mds(next_frequency_replaced_state(w_high, delta_high));
                diagonal_low = nonlinear_low.shl::<3>();
                diagonal_high = nonlinear_high.shl::<3>();

                // Round 2: the same cancellation is applied once more. The
                // resulting w is materialized only after this final round.
                let u_low = w_low[0] + w_low[3] + w_low[9];
                let u_high = w_high[0] + w_high[3] + w_high[9];
                let coordinate: P = core::mem::transmute(reduce_limbs(
                    u_low + diagonal_low,
                    u_high + diagonal_high,
                ));
                let nonlinear: __m512i = core::mem::transmute(
                    sbox(coordinate + F::from_canonical_u64(constants[2])),
                );
                let nonlinear_low = Word(_mm512_and_si512(nonlinear, mask));
                let nonlinear_high = Word(_mm512_srli_epi64::<32>(nonlinear));
                let delta_low = nonlinear_low - u_low;
                let delta_high = nonlinear_high - u_high;
                w_low = frequency_mds(next_frequency_replaced_state(w_low, delta_low));
                w_high = frequency_mds(next_frequency_replaced_state(w_high, delta_high));
                diagonal_low = nonlinear_low.shl::<3>();
                diagonal_high = nonlinear_high.shl::<3>();
            }

            let coordinate_low = coordinate_state(w_low, diagonal_low);
            let coordinate_high = coordinate_state(w_high, diagonal_high);
            let result: [__m512i; SPONGE_WIDTH] =
                core::array::from_fn(|i| reduce_limbs(coordinate_low[i], coordinate_high[i]));
            state = core::mem::transmute(result);
        }
    }
    for (value, constant) in state.iter_mut().zip(PARTIAL_CONSTANTS.1) {
        *value += F::from_canonical_u64(constant);
    }
    state
}

#[cfg(test)]
#[inline]
fn permute_sequential(mut state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    for round in 0..HALF_N_FULL_ROUNDS {
        for i in 0..SPONGE_WIDTH {
            state[i] = sbox(
                state[i] + F::from_canonical_u64(ALL_ROUND_CONSTANTS[round * SPONGE_WIDTH + i]),
            );
        }
        state = mds(state);
    }
    state = partial_rounds(state);
    for round in HALF_N_FULL_ROUNDS + N_PARTIAL_ROUNDS..N_ROUNDS {
        for i in 0..SPONGE_WIDTH {
            state[i] = sbox(
                state[i] + F::from_canonical_u64(ALL_ROUND_CONSTANTS[round * SPONGE_WIDTH + i]),
            );
        }
        state = mds(state);
    }
    state
}

#[inline(always)]
fn full_sboxes_interleaved<const N: usize>(state: &mut [P; SPONGE_WIDTH], round: usize) {
    for start in (0..SPONGE_WIDTH).step_by(N) {
        let x: [P; N] = core::array::from_fn(|i| {
            state[start + i]
                + F::from_canonical_u64(ALL_ROUND_CONSTANTS[round * SPONGE_WIDTH + start + i])
        });
        let x2 = x.map(|v| v.square());
        let x4 = x2.map(|v| v.square());
        for i in 0..N {
            state[start + i] = (x2[i] * x[i]) * x4[i];
        }
    }
}

#[inline]
fn permute_interleaved<const N: usize>(mut state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    for round in 0..HALF_N_FULL_ROUNDS {
        full_sboxes_interleaved::<N>(&mut state, round);
        state = mds(state);
    }
    state = partial_rounds(state);
    for round in HALF_N_FULL_ROUNDS + N_PARTIAL_ROUNDS..N_ROUNDS {
        full_sboxes_interleaved::<N>(&mut state, round);
        state = mds(state);
    }
    state
}

#[cfg(test)]
#[inline]
fn permute_interleaved_delayed_three<const N: usize>(
    mut state: [P; SPONGE_WIDTH],
) -> [P; SPONGE_WIDTH] {
    for round in 0..HALF_N_FULL_ROUNDS {
        full_sboxes_interleaved::<N>(&mut state, round);
        state = mds(state);
    }
    state = partial_rounds_delayed_three(state);
    for round in HALF_N_FULL_ROUNDS + N_PARTIAL_ROUNDS..N_ROUNDS {
        full_sboxes_interleaved::<N>(&mut state, round);
        state = mds(state);
    }
    state
}

#[inline]
pub(crate) fn permute(state: [P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH] {
    // Interleave independent S-box dependency chains without keeping every
    // intermediate for all twelve coordinates live simultaneously.
    permute_interleaved::<3>(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plonky2_field::types::PrimeField64;

    #[test]
    fn interleaved_sboxes_match_existing_permutation() {
        let mut seed = 0xa409_3822_299f_31d0;
        for case in 0..128 {
            let input = state(&mut seed, case);
            let expected = permute_sequential(input);
            for actual in [
                permute_interleaved::<2>(input),
                permute_interleaved::<3>(input),
                permute_interleaved::<4>(input),
                permute_interleaved::<6>(input),
                permute_interleaved::<12>(input),
            ] {
                assert_eq!(
                    actual.map(|p| p.as_slice().to_vec()),
                    expected.map(|p| p.as_slice().to_vec())
                );
            }
        }
    }

    #[test]
    fn transform_pair_has_expected_frequency_scaling() {
        let mut seed = 0x243f_6a88_85a3_08d3;
        for case in 0..128 {
            let input: [Word; 4] = core::array::from_fn(|_| {
                let mut lanes = [0u64; 8];
                for lane in &mut lanes {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *lane = seed ^ (case as u64);
                }
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let transformed = fft4(input);
            let roundtrip = fft4(ifft4(transformed));
            let expected = (
                transformed.0.shl::<2>(),
                (
                    transformed.1 .0.shl::<1>(),
                    transformed.1 .1.shl::<1>(),
                ),
                transformed.2.shl::<2>(),
            );
            let actual = [
                roundtrip.0,
                roundtrip.1 .0,
                roundtrip.1 .1,
                roundtrip.2,
            ];
            let expected = [expected.0, expected.1 .0, expected.1 .1, expected.2];
            for i in 0..4 {
                let actual: [u64; 8] = unsafe { core::mem::transmute(actual[i]) };
                let expected: [u64; 8] = unsafe { core::mem::transmute(expected[i]) };
                assert_eq!(actual, expected, "case={case},component={i}");
            }
        }
    }

    #[test]
    fn frequency_mds_matches_direct_limb_transform() {
        let mut seed = 0x1319_8a2e_0370_7344;
        let mask = EPSILON as u64;
        for case in 0..512 {
            let input = state(&mut seed, case);
            let low: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() & mask
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let high: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() >> 32
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let low_frequency = frequency_state(low);
            let high_frequency = frequency_state(high);
            let low_w = frequency_mds(low_frequency);
            let high_w = frequency_mds(high_frequency);
            let low_diagonal = low[0].shl::<3>();
            let high_diagonal = high[0].shl::<3>();
            let actual_low = coordinate_state(low_w, low_diagonal);
            let actual_high = coordinate_state(high_w, high_diagonal);
            let expected_low = mds_limb(low);
            let expected_high = mds_limb(high);
            for i in 0..SPONGE_WIDTH {
                let actual_low: [u64; 8] = unsafe { core::mem::transmute(actual_low[i]) };
                let expected_low: [u64; 8] = unsafe { core::mem::transmute(expected_low[i]) };
                let actual_high: [u64; 8] = unsafe { core::mem::transmute(actual_high[i]) };
                let expected_high: [u64; 8] = unsafe { core::mem::transmute(expected_high[i]) };
                assert_eq!(actual_low, expected_low, "case={case},low,i={i}");
                assert_eq!(actual_high, expected_high, "case={case},high,i={i}");
            }

            let next_low = next_frequency_state_v1(low_w, low_diagonal);
            let next_high = next_frequency_state_v1(high_w, high_diagonal);
            let direct_low = frequency_state(expected_low);
            let direct_high = frequency_state(expected_high);
            for i in 0..SPONGE_WIDTH {
                let actual_low: [u64; 8] = unsafe { core::mem::transmute(next_low[i]) };
                let expected_low: [u64; 8] = unsafe { core::mem::transmute(direct_low[i]) };
                let actual_high: [u64; 8] = unsafe { core::mem::transmute(next_high[i]) };
                let expected_high: [u64; 8] = unsafe { core::mem::transmute(direct_high[i]) };
                assert_eq!(actual_low, expected_low, "next case={case},low,i={i}");
                assert_eq!(actual_high, expected_high, "next case={case},high,i={i}");
            }
        }
    }

    #[test]
    fn frequency_replacement_cancels_prior_diagonal() {
        let mut seed = 0x1f83_d9ab_fb41_bd6b;
        let mask = EPSILON as u64;
        for case in 0..256 {
            let input = state(&mut seed, case);
            let low: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() & mask
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let high: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() >> 32
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let low_w = frequency_mds(frequency_state(low));
            let high_w = frequency_mds(frequency_state(high));
            let low_diagonal = low[0].shl::<3>();
            let high_diagonal = high[0].shl::<3>();
            let low_state = coordinate_state(low_w, low_diagonal);
            let high_state = coordinate_state(high_w, high_diagonal);
            let new_low = low[1] + low[7];
            let new_high = high[1] + high[7];
            let actual_low = next_frequency_replaced_state(
                low_w,
                new_low - (low_w[0] + low_w[3] + low_w[9]),
            );
            let actual_high = next_frequency_replaced_state(
                high_w,
                new_high - (high_w[0] + high_w[3] + high_w[9]),
            );
            let mut replaced_low = low_state;
            let mut replaced_high = high_state;
            replaced_low[0] = new_low;
            replaced_high[0] = new_high;
            let expected_low = frequency_state(replaced_low);
            let expected_high = frequency_state(replaced_high);
            for i in 0..SPONGE_WIDTH {
                let actual_low: [u64; 8] = unsafe { core::mem::transmute(actual_low[i]) };
                let expected_low: [u64; 8] = unsafe { core::mem::transmute(expected_low[i]) };
                let actual_high: [u64; 8] = unsafe { core::mem::transmute(actual_high[i]) };
                let expected_high: [u64; 8] = unsafe { core::mem::transmute(expected_high[i]) };
                assert_eq!(actual_low, expected_low, "case={case},low,i={i}");
                assert_eq!(actual_high, expected_high, "case={case},high,i={i}");
            }
        }
    }

    #[test]
    fn persistent_frequency_partial_rounds_match_delayed_three() {
        let mut seed = 0xbb67_ae85_84ca_a73b;
        for case in 0..512 {
            let input = state(&mut seed, case);
            let actual = partial_rounds(input);
            let expected = partial_rounds_delayed_three(input);
            assert_eq!(
                actual.map(|p| p.as_slice().to_vec()),
                expected.map(|p| p.as_slice().to_vec()),
                "case={case}"
            );
        }
    }

    #[test]
    fn persistent_frequency_v1_matches_v2() {
        let mut seed = 0x510e_527f_ade6_82d1;
        for case in 0..512 {
            let input = state(&mut seed, case);
            let v1 = partial_rounds_frequency_v1(input);
            let v2 = partial_rounds(input);
            assert_eq!(
                v1.map(|p| p.as_slice().to_vec()),
                v2.map(|p| p.as_slice().to_vec()),
                "case={case}"
            );
        }
    }

    #[test]
    #[ignore = "manual persistent-frequency partial-round benchmark"]
    fn benchmark_persistent_frequency_partial_rounds() {
        use std::hint::black_box;

        let full_variants: [
            (&str, fn([P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH]);
            2
        ] = [
            ("delayed-three", permute_interleaved_delayed_three::<3>),
            ("persistent-frequency", permute_interleaved::<3>),
        ];
        for repetition in 0..6 {
            let order = if repetition % 2 == 0 { [0, 1] } else { [1, 0] };
            for index in order {
                let (name, kernel) = full_variants[index];
                let mut seed = 0x517c_c1b7_2722_0a95 ^ repetition as u64;
                let mut input = state(&mut seed, 8 + repetition % 5);
                let start = std::time::Instant::now();
                for _ in 0..100000 {
                    input = kernel(black_box(input));
                }
                eprintln!(
                    "{name}: {:?}, checksum {:?}",
                    start.elapsed(),
                    black_box(input[0])
                );
            }

            let partial_variants: [
                (&str, fn([P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH]);
                3
            ] = [
                ("delayed-three-partial", partial_rounds_delayed_three),
                ("persistent-frequency-v1-partial", partial_rounds_frequency_v1),
                ("persistent-frequency-v2-partial", partial_rounds),
            ];
            let partial_order = match repetition % 3 {
                0 => [0, 1, 2],
                1 => [2, 0, 1],
                _ => [1, 2, 0],
            };
            for index in partial_order {
                let (name, kernel) = partial_variants[index];
                let mut seed = 0xa54f_f53a_5f1d_36f1 ^ repetition as u64;
                let mut input = state(&mut seed, 8 + repetition % 5);
                let start = std::time::Instant::now();
                for _ in 0..100000 {
                    input = kernel(black_box(input));
                }
                eprintln!(
                    "{name}: {:?}, checksum {:?}",
                    start.elapsed(),
                    black_box(input[0])
                );
            }
        }
    }

    #[test]
    #[ignore = "manual permutation scheduling benchmark"]
    fn benchmark_permutation_schedules() {
        use std::hint::black_box;
        let variants: [(&str, fn([P; SPONGE_WIDTH]) -> [P; SPONGE_WIDTH]); 7] = [
            ("sequential", permute_sequential),
            ("groups2", permute_interleaved::<2>),
            ("groups3", permute_interleaved::<3>),
            ("groups4", permute_interleaved::<4>),
            ("groups6", permute_interleaved::<6>),
            ("groups12", permute_interleaved::<12>),
            (
                "sparse",
                crate::hash::poseidon_batch::packed_poseidon_permutation::<F, P>,
            ),
        ];
        for _ in 0..3 {
            for (name, kernel) in variants {
                let mut seed = 0x517c_c1b7_2722_0a95;
                let mut input = state(&mut seed, 8);
                let start = std::time::Instant::now();
                for _ in 0..100000 {
                    input = kernel(black_box(input));
                }
                eprintln!(
                    "{name}: {:?}, checksum {:?}",
                    start.elapsed(),
                    black_box(input[0])
                );
            }
        }
    }

    fn state(seed: &mut u64, case: usize) -> [P; SPONGE_WIDTH] {
        let mut result = [P::ZEROS; SPONGE_WIDTH];
        for value in &mut result {
            for lane in value.as_slice_mut() {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *lane = match case {
                    0 => F::ZERO,
                    1 => F::ONE,
                    2 => F::NEG_ONE,
                    3 => F::from_noncanonical_u64(u64::MAX),
                    4 => F::from_noncanonical_u64(MODULUS as u64),
                    _ => F::from_noncanonical_u64(*seed),
                };
            }
        }
        result
    }

    #[test]
    fn delayed_reduction_mds_matches_scalar() {
        let mut seed = 0x3c6e_f372_fe94_f82b;
        for case in 0..512 {
            let input = state(&mut seed, case);
            let actual = mds(input);
            for lane in 0..P::WIDTH {
                let scalar = core::array::from_fn(|i| input[i].as_slice()[lane]);
                let expected = F::mds_layer(&scalar);
                for i in 0..SPONGE_WIDTH {
                    assert_eq!(
                        actual[i].as_slice()[lane],
                        expected[i],
                        "case={case},lane={lane},i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn reduce_limbs_matches_u128_modulo_at_max_growth() {
        let max_limb = 264u128.pow(3) * ((1u128 << 32) - 1);
        assert!(max_limb < (1u128 << 57));
        let max_limb = max_limb as u64;
        let epsilon = EPSILON as u64;
        let cases = [
            (
                [
                    0,
                    1,
                    epsilon,
                    max_limb,
                    max_limb - 1,
                    1u64 << 56,
                    (1u64 << 25) - 1,
                    (1u64 << 32) - 1,
                ],
                [
                    0,
                    epsilon,
                    epsilon,
                    max_limb,
                    max_limb - 1,
                    1u64 << 56,
                    (1u64 << 25) - 1,
                    1u64 << 32,
                ],
            ),
            (
                [
                    epsilon,
                    max_limb,
                    max_limb - 1,
                    1u64 << 32,
                    0,
                    1,
                    1u64 << 56,
                    max_limb,
                ],
                [
                    1u64 << 32,
                    (1u64 << 33) - 1,
                    (1u64 << 56) + epsilon,
                    max_limb,
                    max_limb - 1,
                    (1u64 << 25) - 1,
                    1,
                    0,
                ],
            ),
        ];

        for (case, (low_lanes, high_lanes)) in cases.into_iter().enumerate() {
            let low = Word(unsafe { core::mem::transmute(low_lanes) });
            let high = Word(unsafe { core::mem::transmute(high_lanes) });
            let actual: [u64; 8] = unsafe { core::mem::transmute(reduce_limbs(low, high)) };
            for lane in 0..8 {
                let expected =
                    (low_lanes[lane] as u128 + ((high_lanes[lane] as u128) << 32)) % MODULUS;
                assert_eq!(
                    (actual[lane] as u128) % MODULUS,
                    expected,
                    "case={case},lane={lane}"
                );
            }
        }
    }

    #[test]
    fn three_raw_mds_limb_rounds_match_scalar_mds() {
        let mut seed = 0x6a09_e667_f3bc_c909;
        let mask = EPSILON as u64;
        for case in 0..16 {
            let input = state(&mut seed, case);
            let mut low: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() & mask
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });
            let mut high: [Word; SPONGE_WIDTH] = core::array::from_fn(|i| {
                let lanes: [u64; 8] = core::array::from_fn(|lane| {
                    input[i].as_slice()[lane].to_noncanonical_u64() >> 32
                });
                Word(unsafe { core::mem::transmute(lanes) })
            });

            for _ in 0..3 {
                low = mds_limb(low);
                high = mds_limb(high);
            }
            let reduced: [__m512i; SPONGE_WIDTH] =
                core::array::from_fn(|i| unsafe { reduce_limbs(low[i], high[i]) });
            let actual: [P; SPONGE_WIDTH] = unsafe { core::mem::transmute(reduced) };

            for lane in 0..P::WIDTH {
                let mut expected = core::array::from_fn(|i| input[i].as_slice()[lane]);
                for _ in 0..3 {
                    expected = F::mds_layer(&expected);
                }
                for i in 0..SPONGE_WIDTH {
                    assert_eq!(
                        actual[i].as_slice()[lane],
                        expected[i],
                        "case={case},lane={lane},i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn substituted_partial_rounds_match_naive() {
        let mut seed = 0xbb67_ae85_84ca_a73b;
        for case in 0..256 {
            let input = state(&mut seed, case);
            let actual = partial_rounds(input);
            for lane in 0..P::WIDTH {
                let mut expected = core::array::from_fn(|i| input[i].as_slice()[lane]);
                let mut round = HALF_N_FULL_ROUNDS;
                F::partial_rounds_naive(&mut expected, &mut round);
                for i in 0..SPONGE_WIDTH {
                    assert_eq!(
                        actual[i].as_slice()[lane],
                        expected[i],
                        "case={case},lane={lane},i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn full_permutation_matches_scalar_and_naive() {
        let mut seed = 0xa54f_f53a_5f1d_36f1;
        for case in 0..256 {
            let input = state(&mut seed, case);
            let actual = permute(input);
            for lane in 0..P::WIDTH {
                let scalar = core::array::from_fn(|i| input[i].as_slice()[lane]);
                let expected = F::poseidon(scalar);
                assert_eq!(expected, F::poseidon_naive(scalar));
                for i in 0..SPONGE_WIDTH {
                    assert_eq!(
                        actual[i].as_slice()[lane],
                        expected[i],
                        "case={case},lane={lane},i={i}"
                    );
                }
            }
        }
    }
}
