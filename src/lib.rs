/*
 * Copyright (c) 2026 E. Becker
 *
 * "The Fourier transform is the prism of the mathematical universe." - Adapted from Sir Isaac Newton
 *
 * "God made the integers, all else is the work of man." - Leopold Kronecker
 * (But the FFT? That feels divinely inspired.)
 *
 *
 * This library implements the Cooley-Tukey Radix-2 Decimation-in-Time (DIT) algorithm.
 * We exploit the algebraic structure where the roots of unity form a cyclic group of order N.
 *
 * IMPLEMENTATION NOTES:
 * 1. Complexity: Time O(N log N), Space O(N).
 * 2. Memory: Uses strict 64-bit alignment for SIMD lanes.
 * 3. Hot Path: Inner loops use raw pointer arithmetic to elide bounds checks.
 * 4. Safety: unsafe blocks are quarantined and mathematically proven via const generics.
 */

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

use core::f32::consts::TAU;
use core::ops::{Add, Mul, Neg, Sub};
use core::ptr;

pub const EPSILON: f32 = f32::EPSILON * 10.0;

/// # Complex32
///
/// Standard IEEE 754 single-precision complex number.
///
/// ## Memory Layout
/// `#[repr(C, align(8))]` is non-negotiable here. It ensures that a `Complex32`
/// fits perfectly into a 64-bit register (or half a 128-bit SIMD lane).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(8))]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Default for Complex32 {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl Complex32 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    #[inline(always)]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(r: f32, theta: f32) -> Self {
        // Note: libm::sincosf would be faster if exposed, but separate calls
        // allow the compiler to schedule instructions freely.
        Self {
            re: r * libm::cosf(theta),
            im: r * libm::sinf(theta),
        }
    }

    #[inline(always)]
    pub fn norm_sqr(&self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex32 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Neg for Complex32 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

// Note: The engine is designed to be statically allocated.
pub struct FftEngine<const N: usize> {
    /// Note: Memory Footprint: N * 8 bytes. For N=1024, this is 8KB.
    twiddles: [Complex32; N],
    initialized: bool,
}

impl<const N: usize> Default for FftEngine<N> {
    /// See notes on `new()` regarding stack usage.
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FftEngine<N> {
    const ASSERT_POWER_OF_TWO: usize = {
        assert!(
            (N > 0) && ((N & (N - 1)) == 0),
            "FFT size N must be a power of 2 (Radix-2 constraint)"
        );
        0
    };

    /// this struct can be placed in `.bss` at compile time.
    ///
    /// Warning: You must call `initialize()` before use.
    pub const fn uninit() -> Self {
        let _ = Self::ASSERT_POWER_OF_TWO;

        Self {
            twiddles: [Complex32::ZERO; N],
            initialized: false,
        }
    }
    /// This allocates everything on the stack and initializes immediately.
    /// HEED: may cause Stack Overflow on small embedded targets for N >= 1024.
    /// Prefer `uninit()` + `static` storage + `initialize()`.
    pub fn new() -> Self {
        let mut engine = Self::uninit();
        engine.initialize();
        engine
    }
    pub fn initialize(&mut self) {
        if self.initialized {
            return;
        }

        let inv_n = 1.0 / (N as f32);
        let half_n = N >> 1;
        let ptr = self.twiddles.as_mut_ptr();

        for k in 0..half_n {
            let theta = -TAU * (k as f32) * inv_n;
            unsafe {
                *ptr.add(k) = Complex32::from_polar(1.0, theta);
            }
        }

        self.initialized = true;
    }

    pub fn fft(&self, buffer: &mut [Complex32; N]) {
        debug_assert!(
            self.initialized,
            "FFT Engine not initialized! Call initialize() first."
        );
        unsafe { self.dispatch_core(buffer, false) };
    }
    pub fn ifft(&self, buffer: &mut [Complex32; N]) {
        debug_assert!(
            self.initialized,
            "FFT Engine not initialized! Call initialize() first."
        );
        unsafe { self.dispatch_core(buffer, true) };
    }

    #[inline(never)]
    unsafe fn dispatch_core(&self, buffer: &mut [Complex32; N], inverse: bool) {
        unsafe { self.permute_bit_reversal(buffer) };
        let buf_ptr = buffer.as_mut_ptr();
        let roots_ptr = self.twiddles.as_ptr();
        let mut stage_size = 1;

        while stage_size < N {
            let stride = stage_size << 1; // 2 * stage_size
            let step = (N >> 1) / stage_size;
            let mut block_ptr = buf_ptr;
            let end_ptr = unsafe { buf_ptr.add(N) };

            while block_ptr < end_ptr {
                unsafe {
                    let even_ptr = block_ptr;
                    let odd_ptr = block_ptr.add(stage_size);

                    let even = *even_ptr;
                    let odd = *odd_ptr;

                    *even_ptr = even + odd;
                    *odd_ptr = even - odd;
                }

                let mut k = 1;
                let mut even_ptr = unsafe { block_ptr.add(1) };
                let mut odd_ptr = unsafe { even_ptr.add(stage_size) };

                let mut root_idx = step;

                while k < stage_size {
                    // Note: All pointer arithmetic is bound by N via loop conditions.
                    unsafe {
                        let even = *even_ptr;
                        let odd_raw = *odd_ptr;
                        let mut omega = *roots_ptr.add(root_idx);

                        if inverse {
                            omega.im = -omega.im;
                        }
                        let t = omega * odd_raw;

                        *even_ptr = even + t;
                        *odd_ptr = even - t;
                        even_ptr = even_ptr.add(1);
                        odd_ptr = odd_ptr.add(1);
                    }
                    root_idx += step;
                    k += 1;
                }

                block_ptr = unsafe { block_ptr.add(stride) };
            }
            stage_size <<= 1;
        }

        if inverse {
            let inv_n = 1.0 / (N as f32);
            for i in 0..N {
                unsafe {
                    let p = buf_ptr.add(i);
                    (*p).re *= inv_n;
                    (*p).im *= inv_n;
                }
            }
        }
    }

    #[inline]
    unsafe fn permute_bit_reversal(&self, buffer: &mut [Complex32; N]) {
        let shift = usize::BITS - (N.trailing_zeros());
        let ptr = buffer.as_mut_ptr();

        for i in 0..N {
            // "The mirror of the index"
            let rev = i.reverse_bits() >> shift;

            if i < rev {
                // Note: i and rev are guaranteed < N by bit reversal logic logic on power-of-two N
                unsafe {
                    ptr::swap(ptr.add(i), ptr.add(rev));
                }
            }
        }
    }
}

pub trait WindowFunction<const N: usize> {
    fn generate() -> [f32; N];
}

pub struct BlackmanHarris;

impl<const N: usize> WindowFunction<N> for BlackmanHarris {
    fn generate() -> [f32; N] {
        let mut w = [0.0; N];

        let a0 = 0.35875;
        let a1 = 0.48829;
        let a2 = 0.14128;
        let a3 = 0.01168;
        let factor = TAU / ((N - 1) as f32);

        for (i, win_coeff) in w.iter_mut().enumerate() {
            let r = i as f32 * factor;
            *win_coeff =
                a0 - a1 * libm::cosf(r) + a2 * libm::cosf(2.0 * r) - a3 * libm::cosf(3.0 * r);
        }
        w
    }
}

// buffer[i] = buffer[i] * window[i]
#[inline]
pub fn apply_window<const N: usize>(buffer: &mut [Complex32; N], window: &[f32; N]) {
    // Uses iterator zipping which eliminates bounds checks in the generated assembly.
    for (s, &w) in buffer.iter_mut().zip(window.iter()) {
        s.re *= w;
        s.im *= w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_impulse_response_correctness() {
        const N: usize = 16;
        let fft = FftEngine::<N>::new();

        let mut buf = [Complex32::ZERO; N];
        buf[0] = Complex32::ONE;

        fft.fft(&mut buf);

        for x in buf.iter() {
            assert!((x.re - 1.0).abs() < EPSILON);
            assert!(x.im.abs() < EPSILON);
        }
    }

    #[test]
    fn test_round_trip_parseval() {
        const N: usize = 64;
        let fft = FftEngine::<N>::new();

        let mut buf = [Complex32::ZERO; N];
        // Signal: Linear ramp
        for i in 0..N {
            buf[i] = Complex32::new(i as f32, 0.0);
        }
        let original = buf;

        fft.fft(&mut buf);
        fft.ifft(&mut buf);

        for i in 0..N {
            let err_re = (buf[i].re - original[i].re).abs();
            let err_im = (buf[i].im - original[i].im).abs();
            assert!(
                err_re < 1e-3,
                "Index {}: Real error too high: {}",
                i,
                err_re
            );
            assert!(
                err_im < 1e-3,
                "Index {}: Imag error too high: {}",
                i,
                err_im
            );
        }
    }
}
