//! Maximum Subarray (LeetCode 53).
//!
//! The largest sum of a non-empty run of neighbouring values.
//! Every step of the write-up adds one function and one entry in `VARIANTS`.

/// One way of solving the problem.
pub struct Variant {
    pub name: &'static str,
    pub run: fn(&[i32]) -> i64,
    /// The largest input this variant is benchmarked on, for the slow ones.
    pub max_n: usize,
}

/// Tries every start and every end and keeps the best sum.
/// Quadratic, so it is only usable on small inputs, but it is obviously right.
pub fn naive(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut best = i64::MIN;

    for start in 0..input.len() {
        let mut sum = 0i64;

        for &x in &input[start..] {
            sum += x as i64;
            best = best.max(sum);
        }
    }

    best
}

/// One pass that remembers the best sum of a run ending at the current value.
/// At each value the run either continues or starts over here, whichever is bigger.
pub fn kadane(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut best = input[0] as i64;
    let mut ending_here = best;

    for &x in &input[1..] {
        ending_here = (x as i64).max(ending_here + x as i64);
        best = best.max(ending_here);
    }

    best
}

pub const VARIANTS: &[Variant] = &[
    Variant { name: "naive", run: naive, max_n: 1 << 14 },
    Variant { name: "kadane", run: kadane, max_n: usize::MAX },
];

#[cfg(test)]
mod tests {
    use super::*;
    use harness::data::random_i32s;

    #[test]
    fn leetcode_examples() {
        assert_eq!(naive(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), 6);
        assert_eq!(naive(&[1]), 1);
        assert_eq!(naive(&[5, 4, -1, 7, 8]), 23);
    }

    #[test]
    fn variants_agree_on_edge_cases() {
        // All negative inputs are where a solution that allows an empty subarray goes wrong.
        let cases: &[&[i32]] = &[&[-1], &[7], &[-3, -1, -2], &[-5, -5], &[0], &[0, 0, 0], &[i32::MIN, i32::MAX]];

        for case in cases {
            for variant in VARIANTS {
                assert_eq!((variant.run)(case), naive(case), "{} differs on {case:?}", variant.name);
            }
        }
    }

    #[test]
    fn variants_agree_on_random_inputs() {
        // Mostly positive, mixed and all negative values.
        for (lo, hi) in [(-1000, 1000), (-1000, 300), (-1000, -1), (1, 1000)] {
            for seed in 0..30 {
                for len in [1, 2, 3, 7, 8, 9, 63, 64, 65, 1000] {
                    let input = random_i32s(len, seed, lo, hi);

                    for variant in VARIANTS {
                        assert_eq!(
                            (variant.run)(&input),
                            naive(&input),
                            "{} differs on seed {seed}, length {len}, range {lo}..={hi}",
                            variant.name
                        );
                    }
                }
            }
        }
    }
}
