//! Maximum Subarray (LeetCode 53).
//!
//! The largest sum of a non-empty run of neighbouring values.
//! Every step of the write-up adds one function and one entry in `VARIANTS`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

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

/// A run of neighbouring values, `start..end` is its range in the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub sum: i64,
}

/// One way of finding where the best run is, not only how large it is.
/// Several runs can have the best sum, the answer is the one that ends first and of those the one that starts first.
pub struct SpanVariant {
    pub name: &'static str,
    pub run: fn(&[i32]) -> Span,
    pub max_n: usize,
}

/// Tries every end and every start, with prefix sums so a sum costs one subtraction.
pub fn naive_span(input: &[i32]) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut prefix = vec![0i64; input.len() + 1];

    for (i, &x) in input.iter().enumerate() {
        prefix[i + 1] = prefix[i] + x as i64;
    }

    let mut best = Span { start: 0, end: 1, sum: input[0] as i64 };

    for end in 1..=input.len() {
        for start in 0..end {
            let sum = prefix[end] - prefix[start];

            if sum > best.sum {
                best = Span { start, end, sum };
            }
        }
    }

    best
}

/// Kadane's algorithm that also remembers where the current run began.
/// When the best sum is beaten, the start and the end go with it.
pub fn kadane_span(input: &[i32]) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut best = Span { start: 0, end: 1, sum: input[0] as i64 };
    let mut start = 0;
    let mut ending_here = best.sum;

    for (i, &x) in input.iter().enumerate().skip(1) {
        let x = x as i64;

        // The run starts over when what came before is below zero.
        if ending_here < 0 {
            ending_here = x;
            start = i;
        } else {
            ending_here += x;
        }

        if ending_here > best.sum {
            best = Span { start, end: i + 1, sum: ending_here };
        }
    }

    best
}

/// Kadane's algorithm with two accumulators for the best run, used by alternate values.
/// The accumulators are compared at the end, and the one that ends first wins a tie.
pub fn kadane_span_two_best(input: &[i32]) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let first = Span { start: 0, end: 1, sum: input[0] as i64 };
    let mut best_even = first;
    let mut best_odd = Span { start: 0, end: 0, sum: i64::MIN };
    let mut start = 0;
    let mut ending_here = first.sum;
    let (pairs, rest) = input[1..].as_chunks::<2>();

    for (p, pair) in pairs.iter().enumerate() {
        // The index of the first value of the pair.
        let i = 1 + 2 * p;

        if ending_here < 0 {
            ending_here = pair[0] as i64;
            start = i;
        } else {
            ending_here += pair[0] as i64;
        }

        if ending_here > best_odd.sum {
            best_odd = Span { start, end: i + 1, sum: ending_here };
        }

        if ending_here < 0 {
            ending_here = pair[1] as i64;
            start = i + 1;
        } else {
            ending_here += pair[1] as i64;
        }

        if ending_here > best_even.sum {
            best_even = Span { start, end: i + 2, sum: ending_here };
        }
    }

    for (j, &x) in rest.iter().enumerate() {
        let i = 1 + 2 * pairs.len() + j;

        if ending_here < 0 {
            ending_here = x as i64;
            start = i;
        } else {
            ending_here += x as i64;
        }

        if ending_here > best_odd.sum {
            best_odd = Span { start, end: i + 1, sum: ending_here };
        }
    }

    if best_odd.sum > best_even.sum || (best_odd.sum == best_even.sum && best_odd.end < best_even.end) {
        best_odd
    } else {
        best_even
    }
}

/// Finds the best sum with a fast version first, then walks the input again to see where it was.
/// The second pass keeps no best sum at all, it stops at the first value where the run reaches it.
fn locate(input: &[i32], find_sum: fn(&[i32]) -> i64) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let target = find_sum(input);
    let mut start = 0;
    let mut ending_here = input[0] as i64;

    if ending_here == target {
        return Span { start, end: 1, sum: target };
    }

    for (i, &x) in input.iter().enumerate().skip(1) {
        let x = x as i64;

        if ending_here < 0 {
            ending_here = x;
            start = i;
        } else {
            ending_here += x;
        }

        if ending_here == target {
            return Span { start, end: i + 1, sum: target };
        }
    }

    unreachable!("the best sum is the sum of some run");
}

pub fn locate_two_best(input: &[i32]) -> Span {
    locate(input, kadane_two_best)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub fn locate_simd(input: &[i32]) -> Span {
    locate(input, simd_gather)
}

/// Takes in the next value, starting a new run when the one so far is below zero.
/// Written as the compare that `kadane` uses, which the compiler turns into a branch.
/// The restart is marked as rare, so the branch costs nothing while it is guessed right.
/// The version in `kadane_span` is tested as `ending_here < 0` and becomes conditional moves instead.
#[inline(always)]
fn step(ending_here: &mut i64, start: &mut usize, i: usize, x: i32) {
    let x = x as i64;
    let continued = *ending_here + x;

    // The same test as the run being below zero, but written as the compare that kadane uses.
    if x > continued {
        std::hint::cold_path();
        *ending_here = x;
        *start = i;
    } else {
        *ending_here = continued;
    }
}

/// `kadane_span` with the restart marked as rare.
pub fn kadane_span_branch(input: &[i32]) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let mut best = Span { start: 0, end: 1, sum: input[0] as i64 };
    let mut start = 0;
    let mut ending_here = best.sum;

    for (i, &x) in input.iter().enumerate().skip(1) {
        step(&mut ending_here, &mut start, i, x);

        if ending_here > best.sum {
            best = Span { start, end: i + 1, sum: ending_here };
        }
    }

    best
}

/// `kadane_span_two_best` with the restart marked as rare.
pub fn kadane_span_branch_two_best(input: &[i32]) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let first = Span { start: 0, end: 1, sum: input[0] as i64 };
    let mut best_even = first;
    let mut best_odd = Span { start: 0, end: 0, sum: i64::MIN };
    let mut start = 0;
    let mut ending_here = first.sum;
    let (pairs, rest) = input[1..].as_chunks::<2>();

    for (p, pair) in pairs.iter().enumerate() {
        let i = 1 + 2 * p;

        step(&mut ending_here, &mut start, i, pair[0]);

        if ending_here > best_odd.sum {
            best_odd = Span { start, end: i + 1, sum: ending_here };
        }

        step(&mut ending_here, &mut start, i + 1, pair[1]);

        if ending_here > best_even.sum {
            best_even = Span { start, end: i + 2, sum: ending_here };
        }
    }

    for (j, &x) in rest.iter().enumerate() {
        let i = 1 + 2 * pairs.len() + j;

        step(&mut ending_here, &mut start, i, x);

        if ending_here > best_odd.sum {
            best_odd = Span { start, end: i + 1, sum: ending_here };
        }
    }

    if best_odd.sum > best_even.sum || (best_odd.sum == best_even.sum && best_odd.end < best_even.end) {
        best_odd
    } else {
        best_even
    }
}

/// `locate` with the restart marked as rare.
fn locate_branch(input: &[i32], find_sum: fn(&[i32]) -> i64) -> Span {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let target = find_sum(input);
    let mut start = 0;
    let mut ending_here = input[0] as i64;

    if ending_here == target {
        return Span { start, end: 1, sum: target };
    }

    for (i, &x) in input.iter().enumerate().skip(1) {
        step(&mut ending_here, &mut start, i, x);

        if ending_here == target {
            return Span { start, end: i + 1, sum: target };
        }
    }

    unreachable!("the best sum is the sum of some run");
}

pub fn locate_branch_two_best(input: &[i32]) -> Span {
    locate_branch(input, kadane_two_best)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub fn locate_branch_simd(input: &[i32]) -> Span {
    locate_branch(input, simd_gather)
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

/// The values the problem promises, LeetCode limits them to this much.
/// It lets the SIMD variants add up `i32` lanes for a while without overflowing.
pub const MAX_ABS: i32 = 10_000;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::Summary;
    use std::arch::x86_64::*;

    const LANES: usize = 8;

    /// Steps per lane before the sums are widened, `MAX_ABS * STEPS` fits an `i32` with room to spare.
    const STEPS: usize = 4096;

    /// Eight stretches at the same time like `chains::<8>`, but one AVX2 instruction advances all of them.
    /// A block is `LANES` stretches of `STEPS` values, the stretches of a block are neighbours.
    /// Each step gathers one value from each stretch.
    pub fn gather(input: &[i32]) -> i64 {
        summary(input).best
    }

    /// The summary of the whole input, so that results of several stretches can be joined.
    pub fn summary(input: &[i32]) -> Summary {
        assert!(!input.is_empty(), "the subarray has to be non-empty");

        let block = LANES * STEPS;
        let mut total: Option<Summary> = None;
        let mut start = 0;

        while start + block <= input.len() {
            // SAFETY.
            // The block is inside `input` and this module is only built with AVX2.
            let lanes = unsafe { block_gather(&input[start..start + block]) };

            for lane in lanes {
                total = Some(total.map_or(lane, |t| t.then(lane)));
            }

            start += block;
        }

        // What does not fill a block is short, plain Kadane steps are fine for it.
        if start < input.len() {
            let mut rest = Summary::of(input[start]);

            for &x in &input[start + 1..] {
                rest.push(x);
            }

            total = Some(total.map_or(rest, |t| t.then(rest)));
        }

        total.unwrap()
    }

    #[target_feature(enable = "avx2")]
    fn block_gather(block: &[i32]) -> [Summary; LANES] {
        let offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let offsets = _mm256_mullo_epi32(offsets, _mm256_set1_epi32(STEPS as i32));

        // SAFETY.
        // `i * 1 + lane * STEPS` stays below `LANES * STEPS`, the length of `block`.
        let load = |i: usize| unsafe { _mm256_i32gather_epi32::<4>(block.as_ptr().add(i), offsets) };

        let first = load(0);
        let (mut sum, mut prefix, mut suffix, mut best) = (first, first, first, first);

        for i in 1..STEPS {
            let x = load(i);

            sum = _mm256_add_epi32(sum, x);
            prefix = _mm256_max_epi32(prefix, sum);
            suffix = _mm256_max_epi32(x, _mm256_add_epi32(suffix, x));
            best = _mm256_max_epi32(best, suffix);
        }

        let mut out = [Summary::of(0); LANES];
        let (mut s, mut p, mut u, mut b) = ([0i32; LANES], [0i32; LANES], [0i32; LANES], [0i32; LANES]);

        // SAFETY.
        // Each array holds exactly eight `i32`.
        unsafe {
            _mm256_storeu_si256(s.as_mut_ptr().cast(), sum);
            _mm256_storeu_si256(p.as_mut_ptr().cast(), prefix);
            _mm256_storeu_si256(u.as_mut_ptr().cast(), suffix);
            _mm256_storeu_si256(b.as_mut_ptr().cast(), best);
        }

        for lane in 0..LANES {
            out[lane] =
                Summary { sum: s[lane] as i64, prefix: p[lane] as i64, suffix: u[lane] as i64, best: b[lane] as i64 };
        }

        out
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use avx2::gather as simd_gather;

/// Not a solution, the sum of all values, which reads every value once and does nothing else.
/// The benchmark prints it as a reference for what plain reading costs.
/// It is not a hard limit, a variant that reads several streams at once can beat it on big inputs.
pub fn read_sum(input: &[i32]) -> i64 {
    input.iter().map(|&x| x as i64).sum()
}

/// The summary of a stretch with the fastest single-thread code available.
fn fast_summary(input: &[i32]) -> Summary {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        avx2::summary(input)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut summary = Summary::of(input[0]);

        for &x in &input[1..] {
            summary.push(x);
        }

        summary
    }
}

/// The fewest values worth giving to a thread, below this the cost of starting it is larger than the work.
const MIN_PART: usize = 1 << 16;

/// Cuts the input in one equal part per thread and joins the parts at the end.
pub fn threads_equal(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let parts = threads.min(input.len() / MIN_PART).max(1);

    // A single part is not worth a thread.
    if parts == 1 {
        return fast_summary(input).best;
    }

    let len = input.len().div_ceil(parts);

    let summaries: Vec<Summary> = std::thread::scope(|scope| {
        let handles: Vec<_> = input.chunks(len).map(|part| scope.spawn(|| fast_summary(part))).collect();

        handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });

    summaries.into_iter().reduce(Summary::then).unwrap().best
}

/// The size of the pieces threads take from the queue, a multiple of the SIMD block.
const PIECE: usize = 1 << 18;

/// Cuts the input in many small pieces and lets every thread take the next one when it is free.
/// A thread on a slow core simply takes fewer pieces, so nobody waits for it at the end.
pub fn threads_queue(input: &[i32]) -> i64 {
    assert!(!input.is_empty(), "the subarray has to be non-empty");

    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let pieces: Vec<&[i32]> = input.chunks(PIECE).collect();

    if threads == 1 || pieces.len() < 2 {
        return fast_summary(input).best;
    }

    let next = AtomicUsize::new(0);
    let done: Vec<OnceLock<Summary>> = pieces.iter().map(|_| OnceLock::new()).collect();

    std::thread::scope(|scope| {
        for _ in 0..threads.min(pieces.len()) {
            scope.spawn(|| {
                loop {
                    let piece = next.fetch_add(1, Ordering::Relaxed);

                    if piece >= pieces.len() {
                        break;
                    }

                    // Every piece is taken once, so this never fails.
                    done[piece].set(fast_summary(pieces[piece])).ok();
                }
            });
        }
    });

    done.into_iter().map(|piece| piece.into_inner().unwrap()).reduce(Summary::then).unwrap().best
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
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    Variant { name: "simd_gather", run: simd_gather, max_n: usize::MAX },
    Variant { name: "threads_equal", run: threads_equal, max_n: usize::MAX },
    Variant { name: "threads_queue", run: threads_queue, max_n: usize::MAX },
];

pub const SPAN_VARIANTS: &[SpanVariant] = &[
    SpanVariant { name: "naive_span", run: naive_span, max_n: 1 << 14 },
    SpanVariant { name: "kadane_span", run: kadane_span, max_n: usize::MAX },
    SpanVariant { name: "kadane_span_two_best", run: kadane_span_two_best, max_n: usize::MAX },
    SpanVariant { name: "locate_two_best", run: locate_two_best, max_n: usize::MAX },
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    SpanVariant { name: "locate_simd", run: locate_simd, max_n: usize::MAX },
    SpanVariant { name: "kadane_span_branch", run: kadane_span_branch, max_n: usize::MAX },
    SpanVariant { name: "kadane_span_branch_two_best", run: kadane_span_branch_two_best, max_n: usize::MAX },
    SpanVariant { name: "locate_branch_two_best", run: locate_branch_two_best, max_n: usize::MAX },
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    SpanVariant { name: "locate_branch_simd", run: locate_branch_simd, max_n: usize::MAX },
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
        let cases: &[&[i32]] = &[
            &[-1],
            &[7],
            &[-3, -1, -2],
            &[-5, -5],
            &[0],
            &[0, 0, 0],
            &[-MAX_ABS, MAX_ABS],
            &[MAX_ABS; 5],
            &[-MAX_ABS; 5],
        ];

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

    #[test]
    fn variants_agree_with_kadane_on_large_inputs() {
        // Around the block size of the SIMD variants, where their loops change shape.
        let block = 8 * 4096;

        for len in [block - 1, block, block + 1, 2 * block, 3 * block + 17, 100_003, 600_007, 1_000_003] {
            for (seed, (lo, hi)) in
                [(-1000, 1000), (-1000, -1), (-10_000, 10_000), (-300, 1000)].into_iter().enumerate()
            {
                let input = random_i32s(len, seed as u64, lo, hi);

                for variant in VARIANTS {
                    if variant.max_n < len {
                        continue;
                    }

                    assert_eq!(
                        (variant.run)(&input),
                        kadane(&input),
                        "{} differs on length {len}, range {lo}..={hi}",
                        variant.name
                    );
                }
            }
        }
    }

    #[test]
    fn spans_are_the_first_best_run() {
        assert_eq!(naive_span(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), Span { start: 3, end: 7, sum: 6 });
        // Ends first, then starts first, so the zero at the front belongs to the run.
        assert_eq!(naive_span(&[0, 3, -3, 3]), Span { start: 0, end: 2, sum: 3 });
        assert_eq!(naive_span(&[-5, -2, -2]), Span { start: 1, end: 2, sum: -2 });
    }

    #[test]
    fn span_variants_agree() {
        let cases: &[&[i32]] = &[&[-1], &[7], &[0], &[0, 0, 0], &[-3, -1, -2], &[0, 3, -3, 3], &[3, -3, 3, -3, 3]];

        for case in cases {
            for variant in SPAN_VARIANTS {
                assert_eq!((variant.run)(case), naive_span(case), "{} differs on {case:?}", variant.name);
            }
        }

        // Narrow ranges make many runs tie for the best sum.
        for (lo, hi) in [(-1000, 1000), (-1000, -1), (1, 1000), (-3, 3), (-1, 1)] {
            for seed in 0..30 {
                for len in [1, 2, 3, 7, 8, 9, 63, 64, 65, 1000] {
                    let input = random_i32s(len, seed, lo, hi);

                    for variant in SPAN_VARIANTS {
                        assert_eq!(
                            (variant.run)(&input),
                            naive_span(&input),
                            "{} differs on seed {seed}, length {len}, range {lo}..={hi}",
                            variant.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn span_variants_agree_on_large_inputs() {
        for len in [32_768, 32_769, 100_003, 1_000_003] {
            for (seed, (lo, hi)) in [(-1000, 1000), (-1000, -1), (-3, 3)].into_iter().enumerate() {
                let input = random_i32s(len, seed as u64, lo, hi);
                let expected = kadane_span(&input);

                assert_eq!(expected.sum, kadane(&input));

                for variant in SPAN_VARIANTS {
                    if variant.max_n < len {
                        continue;
                    }

                    assert_eq!((variant.run)(&input), expected, "{} differs on length {len}", variant.name);
                }
            }
        }
    }
}
