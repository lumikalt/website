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

/// Kadane's algorithm with two accumulators for the best sum, used by alternate values.
/// The running sum is the same, so the answer is the same.
/// The chain of compares and conditional moves that updates the best sum is half as long.
pub fn kadane_two_best(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut ending_here = input[0] as i64;
    let mut best_even = ending_here;
    let mut best_odd = i64::MIN;
    let (pairs, rest) = input[1..].as_chunks::<2>();

    for pair in pairs {
        ending_here = (pair[0] as i64).max(ending_here + pair[0] as i64);
        best_odd = best_odd.max(ending_here);
        ending_here = (pair[1] as i64).max(ending_here + pair[1] as i64);
        best_even = best_even.max(ending_here);
    }

    for &x in rest {
        ending_here = (x as i64).max(ending_here + x as i64);
        best_odd = best_odd.max(ending_here);
    }

    best_even.max(best_odd)
}

/// What is known about a stretch of the input, enough to join it with its neighbours.
#[derive(Clone, Copy)]
struct Summary {
    /// The sum of the whole stretch.
    sum: i64,
    /// The best sum of a run that starts at the beginning of the stretch.
    prefix: i64,
    /// The best sum of a run that ends at the end of the stretch.
    suffix: i64,
    /// The best sum of any run inside the stretch.
    best: i64,
}

impl Summary {
    fn of(x: i32) -> Self {
        let x = x as i64;

        Self { sum: x, prefix: x, suffix: x, best: x }
    }

    /// Takes in the next value, this is the Kadane step.
    #[inline(always)]
    fn push(&mut self, x: i32) {
        let x = x as i64;

        self.sum += x;
        self.prefix = self.prefix.max(self.sum);
        self.suffix = x.max(self.suffix + x);
        self.best = self.best.max(self.suffix);
    }

    /// The summary of this stretch followed by `next`, a run can now cross the join.
    fn then(self, next: Self) -> Self {
        Self {
            sum: self.sum + next.sum,
            prefix: self.prefix.max(self.sum + next.prefix),
            suffix: next.suffix.max(next.sum + self.suffix),
            best: self.best.max(next.best).max(self.suffix + next.prefix),
        }
    }
}

/// Kadane's algorithm on `N` stretches at the same time.
/// Each step of the loop advances every stretch by one value.
/// The steps of one stretch depend on each other but the stretches do not, so the processor can overlap them.
fn chains<const N: usize>(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let len = input.len() / N;

    if len == 0 {
        return kadane(input);
    }

    let mut stretches: [Summary; N] = std::array::from_fn(|c| Summary::of(input[c * len]));

    for i in 1..len {
        for (c, stretch) in stretches.iter_mut().enumerate() {
            stretch.push(input[c * len + i]);
        }
    }

    // The values left over by the division belong to the last stretch.
    for &x in &input[N * len..] {
        stretches[N - 1].push(x);
    }

    stretches.into_iter().reduce(Summary::then).unwrap().best
}

/// The same chains as `chains`, reading the input without bounds checks.
/// The checked version spends about two instructions per value on them.
fn chains_unchecked<const N: usize>(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let len = input.len() / N;

    if len == 0 {
        return kadane(input);
    }

    let base = input.as_ptr();

    // SAFETY.
    // Every index below is smaller than `N * len`, which is at most `input.len()`.
    let read = |index: usize| unsafe { *base.add(index) };

    let mut stretches: [Summary; N] = std::array::from_fn(|c| Summary::of(read(c * len)));

    for i in 1..len {
        for (c, stretch) in stretches.iter_mut().enumerate() {
            stretch.push(read(c * len + i));
        }
    }

    // The values left over by the division belong to the last stretch.
    for &x in &input[N * len..] {
        stretches[N - 1].push(x);
    }

    stretches.into_iter().reduce(Summary::then).unwrap().best
}

pub fn chains2_unchecked(input: &[i32]) -> i64 {
    chains_unchecked::<2>(input)
}

pub fn chains4_unchecked(input: &[i32]) -> i64 {
    chains_unchecked::<4>(input)
}

pub fn chains8_unchecked(input: &[i32]) -> i64 {
    chains_unchecked::<8>(input)
}

pub fn chains16_unchecked(input: &[i32]) -> i64 {
    chains_unchecked::<16>(input)
}

pub fn chains2(input: &[i32]) -> i64 {
    chains::<2>(input)
}

pub fn chains4(input: &[i32]) -> i64 {
    chains::<4>(input)
}

pub fn chains8(input: &[i32]) -> i64 {
    chains::<8>(input)
}

pub fn chains16(input: &[i32]) -> i64 {
    chains::<16>(input)
}

pub const VARIANTS: &[Variant] = &[
    Variant { name: "naive", run: naive, max_n: 1 << 14 },
    Variant { name: "kadane", run: kadane, max_n: usize::MAX },
    Variant { name: "kadane_two_best", run: kadane_two_best, max_n: usize::MAX },
    Variant { name: "chains2", run: chains2, max_n: usize::MAX },
    Variant { name: "chains4", run: chains4, max_n: usize::MAX },
    Variant { name: "chains8", run: chains8, max_n: usize::MAX },
    Variant { name: "chains16", run: chains16, max_n: usize::MAX },
    Variant { name: "chains2_unchecked", run: chains2_unchecked, max_n: usize::MAX },
    Variant { name: "chains4_unchecked", run: chains4_unchecked, max_n: usize::MAX },
    Variant { name: "chains8_unchecked", run: chains8_unchecked, max_n: usize::MAX },
    Variant { name: "chains16_unchecked", run: chains16_unchecked, max_n: usize::MAX },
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
        let cases: &[&[i32]] = &[&[-1], &[7], &[-3, -1, -2], &[-5, -5], &[0], &[i32::MIN, i32::MAX]];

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
