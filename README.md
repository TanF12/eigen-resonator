# eigen-resonator

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![no_std](https://img.shields.io/badge/no__std-compatible-success.svg)](https://doc.rust-lang.org/nomicon/other-reprs.html)

> "The Fourier transform is the prism of the mathematical universe."

**eigen-resonator** is a mathematically rigorous, `no_std` compatible implementation of the Radix-2 Discrete Fourier Transform, designed for environments where heap allocation is a crime and stack space is a luxury.

## The Problem
Standard FFT libraries allocate `Vec<T>`. We solve the **Stack Overflow** problem inherent in large array processing by allowing static lazy initialization of Lookup Tables.

## Features

*   **Zero Heap**: Everything is in `.bss` or Stack.
*   **Static Friendly**: Use `FftEngine::uninit()` to place huge lookup tables in static memory, bypassing stack limits.
*   **Math**: Correct implementation of Cooley-Tukey DIT. Stores $N$ twiddles but utilizes logic for $N/2$ (Memory layout optimization pending `generic_const_exprs` stabilization).
*   **SIMD Ready**: `#[repr(C, align(8))]` layout encourages LLVM to autovectorize complex multiplications.

## Correct Usage

For $N > 256$, **DO NOT** use `FftEngine::new()`. It puts too much pressure on the stack frame. Use the static pattern:

```rust
use eigen_resonator::{Complex32, FftEngine};

const N: usize = 2048;

// Allocate in BSS
static mut FFT_ENGINE: FftEngine<N> = FftEngine::uninit();

fn main() {
    // Initialize Tables (only safe in single-threaded boot)
    unsafe { FFT_ENGINE.initialize() };

    let mut buffer = [Complex32::ZERO; N];

    // fill buffer

    // Dispatch
    unsafe { FFT_ENGINE.fft(&mut buffer) };
}
```

## License
MIT. Copyright (c) 2026 E. Becker.