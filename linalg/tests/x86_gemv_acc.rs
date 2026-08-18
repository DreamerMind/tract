//! Accuracy of the AVX2 Q4_0 GEMV against the generic (exact) one.
//!
//! The FMA kernel reassociates the k accumulation and widens the f16 b values a
//! block at a time, so it does not round identically to the generic path. What
//! must hold is that the difference stays at the level of f32 rounding noise
//! rather than a lane or a term going missing.
#![cfg(target_arch = "x86_64")]

use tract_data::internal::tensor1;
use tract_data::internal::*;
use tract_linalg::mmm::{AsInputValue, FusedSpec, MatMatMul};

fn run(mmm: &dyn MatMatMul, packing: usize, w: &Tensor, x: &Tensor, m: usize) -> Vec<f32> {
    let (pa_fmt, pb_fmt) = &mmm.packings()[packing];
    let pa = pa_fmt.prepare_one(w, 1, 0).unwrap();
    let pb = pb_fmt.prepare_one(x, 0, 1).unwrap();
    let mut c = Tensor::zero::<f32>(&[m]).unwrap();
    unsafe {
        mmm.run(
            m,
            1,
            &[
                FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(&*pa),
                    b: AsInputValue::Borrowed(&*pb),
                    packing,
                },
                FusedSpec::Store(mmm.c_view(Some(0), Some(0)).wrap(&c.view_mut())),
            ],
        )
        .unwrap()
    };
    unsafe { c.as_slice_unchecked::<f32>().to_vec() }
}

#[test]
fn accuracy() {
    // fma_mmm_f32_32x1 is declared `where(FMA)`, and its q40f32 packing needs
    // f16c to widen the block scales. Nothing to compare on a CPU without them.
    if !is_x86_feature_detected!("fma") || !is_x86_feature_detected!("f16c") {
        return;
    }
    let fma = tract_linalg::x86_64_fma::mmm::fma_mmm_f32_32x1.mmm();
    let generic = tract_linalg::generic::mmm::generic_f32_4x1.mmm();

    for k in [32usize, 256, 2048, 8192] {
        let m = 256;
        // deterministic pseudo-random, spread over a few orders of magnitude
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 8388608.0 - 1.0
        };
        let w =
            tensor1(&(0..m * k).map(|_| next()).collect::<Vec<f32>>()).into_shape(&[m, k]).unwrap();
        let x = tensor1(&(0..k).map(|_| next()).collect::<Vec<f32>>()).into_shape(&[k, 1]).unwrap();

        let got = run(&*fma, 1, &w, &x, m);
        let want = run(&*generic, 7, &w, &x, m);

        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // Per element, against the element's own magnitude. Normalising by the
        // largest result in the vector instead would let a small output be
        // arbitrarily wrong while the ratio still looked tiny. The floor keeps
        // an output that lands near zero -- a cancellation of large terms --
        // from measuring the cancellation rather than the kernel.
        let floor = scale * f32::EPSILON;
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / b.abs().max(floor))
            .fold(0f32, f32::max);
        println!("k={k:5}  max |err| {max_abs:.3e}  worst element {worst:.3e} of its own value");
        assert!(
            worst < 1e-2,
            "k={k}: element off by {worst:.3e} of its own value (max |err| {max_abs:.3e})"
        );
    }
}
