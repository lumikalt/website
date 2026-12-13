---
title: maximum subarray
description: Optimizing leetcode 53.
date: 2026-11-22
project: max-subarray
---

This is the first post of a series about systematically improving algorithm performance.
Each takes a small problem, writes the naïve solution, then improves it in steps while running benchmarks.
As per the scientific method, while some steps will work, some won't, but both represent an important journey.

## The Problem

[Leetcode 53](https://leetcode.com/problems/maximum-subarray/) asks for the largest sum of a non-empty run of neighbouring values in an integer array.
For `[-2, 1, -3, 4, -1, 2, 1, -5, 4]` the answer is `6`, from the subset `[4, -1, 2, 1]`.

Note that, on leetcode, inputs have, at most, $10^5$ values, each between $-10^4$ and $10^4$.
This is way too small for benchmarking and attempting to optimize it, so we'll scale this up to $2^{26}$ values, i.e., 256 MiB.
Since the naïve solution is the obvious one, it also serves as the oracle for algorithm correctness.

## How to Read This

The bar at the bottom marks a tagged commit of the code.
Each step shows the code that changed and the numbers it produced.
There's also a file explorer with the whole project as it was at that commit.

## The Machine

Every CPU workload ran on a laptop with an i7-1255U.
This CPU has 2 fast cores with 2 harts each and 8 slower efficiency cores.
It supports AVX2 but does not have AVX-512.
The code is built for `x86-64-v3`, which is AVX2, BMI2 and FMA, with rust 1.100.

Single-thread numbers are pinned to one fast core and are medians from criterion, with an interval around each median of about 2 percent or less.
The cycle and instruction counts come from `perf stat` on the same core.
The unit is GiB/s of input read, bigger is better, and the values can be compared with memory speed.

The kernel raises and lowers the clock frequency according to the workload by default, which can make some benchmarks useless.
Thus, for the final runs, the fast cores were held at their top clock of 4.7 GHz.

GPU workloads ran on a rented RTX 4090 VM.

::stage{id=00-naive}

## Try Everything!

The naïve solution tries every start and every end, keeping the best sum.

```rust file=problems/max-subarray/src/naive.rs lines=3-20

```

Since it's obviously correct, it'll serve as the reference to check against.

This solution is quadratic.
For 1024 values, it takes 0.23 ms.
For 16384 values, it takes 58 ms, which is 16$\times$ more values and 256$\times$ more time.
Extrapolating, a million values would take about four minutes, so it's only worth it to benchmark up to 2^14 values.

::stage{id=01-kadane}

## Hi, Kadane

Kadane's algorithm keeps the best sum of a run that ends at the current value.
At each value, the run either continues or starts over there, whichever is larger.
Thus, the best answer seen so far is the answer.

```rust file=problems/max-subarray/src/kadane.rs lines=3-17

```

Now, 16384 values take about 7.4 µs instead of 58 ms, which is nearly 8000 times faster.
Plus, it's linear!
The speed hardly changes between 64 KiB and 256 MiB of input, from 8.2 down to 7.0 GiB/s, around 0.5 ns per value.

At this point, one could expect branching to be a bottleneck here, since a `max` can be a branch that the processor mispredicts.
The compiler used both forms.
In the loop that runs in the benchmark, it is unrolled eight times, so a value costs 7.5 instructions with the loop overhead.
Meanwhile, the running sum is a branch and the best sum so far is a conditional move.

```asm
; next value
movsxd rsi, dword ptr [rcx]
; run so far + value
add    r8, rsi
cmp    rsi, r8
; if the value is larger, start a new run
jg     start_over
mov    rsi, r8
; best so far
cmp    rax, rsi
cmovle rax, rsi
```

Due to branch prediction, when the predictor guesses the conditional for a jump correctly right, it costs nothing.
However, due to modern architectures being so superscalar and Out of Order, a bad prediction has a gigantic cost.

On the benchmark data, with random values between -1000 and 1000, the running sum soon wanders far above zero such that starting over almost never happens, so the guess is right every time.
On data that mostly drifts down, however, like with values between -3000 and 1000, the same loop needs 9.4 cycles per value instead of 2.0,and about one value in three causes a mispredicted branch.

Thus, beware that every number in this post is for the friendly data. A grain of salt is always necessary.

Then, the other half of the loop is the best sum.
Every value is compared to it and then a conditional move writes it, always with the same register, so each value has to wait for the one before it.

::stage{id=02-chains}

## Removing Inter-Dependencies

A long chain of dependent steps can be broken up by cutting the input into stretches and running one chain per stretch.
Since the processor can overlap independent chains, more chains should mean more performance.

First, one must check whether the plain loop is actually waiting for a chain at all.
`perf stat` counts what the fast core does, so let's run the loop with it on 1M values.

|        | cycle/val | inst/val | inst/cycle |
| ------ | --------- | -------- | ---------- |
| kadane | 2.02      | 7.5      | 3.7        |

This core can run about 6 instructions per cycle (a max around 6.2), so at 3.7 it has room to spare.
This means that it is waiting for something… let's consider the best sum as the candidate.

A loop of nothing but a comparison plus a conditional move on one register, written in assembly, takes 2.005 cycles per iteration, on this core.
Since Kadane takes 2.02 per value, that chain accounts for all of it.

The running sum would be a chain too, if it were a conditional move.
The add, compare and conditional move in a row measure exactly 3.00 cycles.
However, since the compiled loop uses a branch for it and the branch is predicted correctly, it is not on the path.

There is a catch in cutting the input, as the answer for a stretch is not enough to join two stretches, since the best run can cross the join.
Four numbers are enough to join them: the sum of the stretch, the best run that starts at its beginning, the best run that ends at its end and the best run inside it.

```rust file=problems/max-subarray/src/summary.rs lines=3-43

```

This is a monoid!

Joining summaries in order gives the summary of the whole.
The loop below advances `N` stretches by one value per step.

```rust file=problems/max-subarray/src/chains.rs lines=6-32

```

And this was slower.
Not only that, adding more chains made it even worse.

| chains              | 1 (kadane) | 2   | 4   | 8   | 16  |
| ------------------- | ---------- | --- | --- | --- | --- |
| GiB/s on 64M values | 7.0        | 7.5 | 6.2 | 4.5 | 3.4 |

The counters can explain it.

| chains | cycle/val | inst/val | inst/cycle |
| ------ | --------- | -------- | ---------- |
| 1      | 2.02      | 7.5      | 3.7        |
| 2      | 2.03      | 12.0     | 5.9        |
| 4      | 2.41      | 15.0     | 6.2        |
| 8      | 3.09      | 19.0     | 6.1        |
| 16     | 4.25      | 21.9     | 5.1        |

Kadane is equivalent to the 1-chain.

The chain was the limit.
While, with two chains, the limit is gone, the work grew too much as a consequence.

Because every stretch now tracks four numbers instead of two, each value costs 12 instructions instead of 7.5.
At 5.9 instructions per cycle, that means 2.03 cycles per value, which is what the plain loop needed, so the two limits happen to give the same time.

The more chains added, the more the instruction count keeps growing, at 15, then 19, then 22 per value, when the work per value should not change.
Naturally, the assembly of the four-chain version explains it.

The loop body is 60 instructions per step, 15 per value as the counter says, with 14 that touch the stack.
Four chains have 16 running values.
Since the processor has fewer registers than that, some of them must live in memory.
Every read of the input also requires a bounds check since the compiler cannot prove that `c * len + i` stays bounded.
Thus, counting stack accesses in the compiled code, the two-chain version has none, four-chain has 39 and eight-chain has 173.

A fun side-note is that the 16 chain version has 103 and the compiler also vectorized parts of it.

Thus, the guess was half right.
While the plain loop did wait for a chain, every stretch needs four numbers where the chain only needs one.

::stage{id=03-chains-unchecked}

## Removing Bounds Checks

If we assume perfect inputs, let's remove bounds checks, as otherwise they cost instructions.
Obviously, the reads are now unsafe.
Every index is below `N * len`, which is at most the length of the input.

```rust file=problems/max-subarray/src/chains.rs lines=34-65

```

| chains | cycle/val | inst/val | inst/cycle |
| ------ | --------- | -------- | ---------- |
| 2      | 1.70      | 10.0     | 5.9        |
| 4      | 2.46      | 14.5     | 5.9        |
| 8      | 2.27      | 12.6     | 5.6        |
| 16     | 2.74      | 5.3      | 1.9        |

| chains            | 2   | 4   | 8   | 16  |
| ----------------- | --- | --- | --- | --- |
| GiB/s, 1M values  | 9.2 | 6.5 | 6.6 | 5.6 |
| GiB/s, 64M values | 8.7 | 6.3 | 6.3 | 5.4 |

Now, the two-chain version without checks beats kadane, at 1.70 cycles per value against 2.02, which is 1.2 times faster in the cache and 1.24 times faster on 64M values.
As 10 instructions per value at 6 per cycle is about 1.7 cycles, this is close to the most this approach can give.
Cutting the whole loop in stretches can win about 20 percent here and no more, because the work per value cannot go below about 10 instructions.

The four-chain version still spills, with 41 accesses to the stack, as shown by its 14.5 instructions per value.
At eight chains, the compiler vectorizes four of them with 64-bit vector compares and blends while keeping the other four as scalars with stream pointers on the stack.
Thus, it uses 12.6 instructions per value and not 14.5.
Then, at 16, most of the loop is vectorized, with 177 vector instructions in the function, resulting in 5.3 instructions per value at an IPC of 1.9 and 2.74 cycles per value, sadly still slower than two-chain.

::stage{id=04-two-accumulators}

## Two Accumulators

The chain that limits kadane is the best sum.
As such, the fix is to cut that chain without changing anything else.

Thus, the running sum stays one number and the best sum gets two accumulators that take turns, one for every other value.
At the end, the two are compared.
With that, nothing needs to be joined since the input is not cut into stretches.

```rust file=problems/max-subarray/src/kadane.rs lines=19-43

```

Each accumulator gets a new value every second step, so its compare and conditional move have twice as long to finish.

| values | kadane    | kadane_two_best |
| ------ | --------- | --------------- |
| 16K    | 8.0 GiB/s | 12.8 GiB/s      |
| 1M     | 8.2 GiB/s | 12.7 GiB/s      |
| 64M    | 7.0 GiB/s | 9.1 GiB/s       |

That is 1.6 times faster in the cache and 1.3 times on 64M values, where the problem starts becoming memory-bound.

Now, we get 1.30 cycles per value instead of 2.05 and 8.1 instructions instead of 7.6 at an instructions per cycle of 6.2, so the core is close to the most it can do.
This is the same idea as the chains of breaking a dependency, but with a fraction of the extra work.
The chains cut the whole loop in pieces while and only one of its chains was the problem.

The branch in the running sum is still there.
With the data that drifts down, `RANGE="-3000 1000" perf.sh 1048576 100 kadane kadane_two_best`, both versions need about 9.6 and 9.9 cycles per value since the mispredicted branches dominate.
A shorter chain does not help there.

::stage{id=05-simd-gather}

## SIMD

An AVX2 register holds eight 32-bit integers, so the summaries of eight stretches can live in one vector each.
one instruction then advances all eight stretches.

Do note a catch with these numbers.
The SIMD lanes are 32 bits wide, so a sum over 2^26 values might not fit.
Leetcode does limit the values to 10^4, so a stretch of 4096 values sums to at most 4·10^7, which does fit with room to spare.
the input is cut into blocks of eight stretches of 4096 values, the lanes are widened to 64 bits at the end of each block and the summaries are joined as before.
this version relies on the values staying within ±10^4, and the earlier ones work for any `i32`.

```rust file=problems/max-subarray/src/avx2.rs lines=48-67

```

each step has to load one value from each of the eight stretches, which are far apart, so it uses a gather.
the four vector operations after it replace the work of eight scalar chains.

| values        | kadane    | simd_gather |
| ------------- | --------- | ----------- |
| 1M (4 MiB)    | 8.1 GiB/s | 22.9 GiB/s  |
| 64M (256 MiB) | 7.0 GiB/s | 17.9 GiB/s  |

that is 2.8 times and 2.6 times faster than kadane, and 1.8 times and 2.0 times faster than the two accumulator version.
the counters at 1M values agree, 0.64 cycles and 1.11 instructions per value against 2.02 cycles and 7.5 instructions for kadane.

there is a flaw.
a block is 32768 values and anything shorter goes through the scalar tail.
at 1024 and 16384 values this version runs at about 5 GiB/s, which is slower than kadane.
that is the same scalar summary loop as in the chains step.

::stage{id=06-read-reference}

## how fast can reading be

a good way to know how much is left is to measure doing nothing useful, only reading every value once.

```rust file=problems/max-subarray/src/read.rs lines=3-8

```

this is not a solution, so it is not in the list of variants and only the benchmark uses it.

| values | read_sum   | simd_gather |
| ------ | ---------- | ----------- |
| 16K    | 59.0 GiB/s | 5.2 GiB/s   |
| 1M     | 36.1 GiB/s | 22.9 GiB/s  |
| 64M    | 16.6 GiB/s | 17.9 GiB/s  |

on 64M values the solution reads about as fast as the plain loop, so one core is at the speed that memory gives it and nothing much is left to gain there.
it is even slightly ahead, so the plain read is not a hard limit.
my guess is that eight streams keep the memory system busier than one, but i have not checked that with counters.

on 1M values, which fit in the caches, the plain read is 1.6 times faster, so there is room.
the gather is the expensive part, and loading eight values per stretch and transposing them in registers should get closer.
that is not in this post.

::stage{id=07-threads}

## threads

the laptop has 12 threads, so the input can be cut in 12 equal parts that run in parallel.
each part runs the simd version and the summaries are joined at the end.

```rust file=problems/max-subarray/src/threads.rs lines=24-48

```

a part smaller than 65536 values is not worth a thread, and one part runs on the calling thread.

the threads are not pinned here, and the fast cores were held at their top clock.
on 64M values one thread takes 14.0 ms and the equal split over all 12 threads takes 19.5 ms, so it is slower.
on 1M values it takes 0.5 ms against 0.16 ms, probably because starting twelve threads costs more than the work.

my guess for the 64M result is the efficiency cores.
with equal parts the slowest part decides when the run is over, and a part that lands on an efficiency core takes longer.
restricting the threads to the fast cores tests that.
with `taskset -c 0,2`, one thread for each of the two fast cores, it takes 11.8 ms against 13.1 ms for one thread, which is 1.1 times faster.
all four fast hardware threads take 11.4 ms.

::stage{id=08-work-queue}

## a work queue

it is the same problem as cutting a mandelbrot image into equal parts, where some parts take much longer than others.
the fix is to cut the work into many small pieces and let every thread take the next one when it is free.
a thread on a slow core takes fewer pieces and nobody waits for it at the end.

```rust file=problems/max-subarray/src/threads.rs lines=52-88

```

on all 12 threads the queue takes 16.4 ms against 19.5 ms for the equal split, because the slow cores take fewer pieces.
that is still slower than one thread.
on the fast cores it makes no difference, because the cores are alike and equal parts are already balanced.

| 64M values                  | simd_gather | threads_equal | threads_queue |
| --------------------------- | ----------- | ------------- | ------------- |
| all 12 threads              | 14.0 ms     | 19.5 ms       | 16.4 ms       |
| the 2 fast cores            | 13.1 ms     | 11.8 ms       | 11.5 ms       |
| the 4 fast hardware threads | 14.0 ms     | 11.4 ms       | 11.7 ms       |

simd_gather is one thread in every row, and it runs on the same cores as the rest of its row.
at 11.5 ms the two fast cores read 256 MiB at about 21 GiB/s, which is the most this laptop gave.

::stage{id=09-gpu-cuda}

## the gpu in cuda

the same summary can be joined on a gpu, and the join is the only part that needs care.

the machine for this step and the next is a rented RTX 4090 in a container, with cuda 13.4 and driver 620.70.06.
it is a 48 GB variant of the card and not the usual 24 GB one, and under load it drew about 338 W against a limit of 450 W, so a stock card would probably be faster.
the clocks could not be locked and the profiler was not allowed to read the hardware counters, so this post has timings and no profiler output.
a memory copy repeated ten times varied by less than half a percent, so the timings themselves are steady.

a block takes a tile of 4096 values, and each thread of the block summarizes 16 of them, loaded as four 128-bit vectors.
then the 256 summaries of the threads have to be joined in order.
the join is not commutative, so a reduction that adds partial results in any order would be wrong.
a warp can do it with shuffles if lane i always joins with lane i plus an offset that starts at 1 and doubles, because every join is then between two neighbouring stretches.

```cpp file=problems/max-subarray/cuda/max_subarray.cu lines=82-87

```

the kernel below uses it twice, first inside each warp and then over the warps of the block.

```cpp file=problems/max-subarray/cuda/max_subarray.cu lines=89-140

```

every block writes one summary, and a second kernel with one block joins them in order.
the sums are 64 bit, so this version works for any `int` input, and it is checked against kadane on the cpu for 420 combinations of sizes and value ranges, with values near the limits of an `int` among them.

the kernels are timed with cuda events, with the input already on the gpu and the second kernel included.
each number is a median of 50 timings, from two separate runs.
the plain read adds up all the values, and the copy is a device to device copy that counts the bytes in both directions.

| values         | max_subarray     | plain read | copy             |
| -------------- | ---------------- | ---------- | ---------------- |
| 2^26 (256 MiB) | 777 to 785 GiB/s | 900 GiB/s  | 858 to 863 GiB/s |
| 2^28 (1 GiB)   | 793 GiB/s        | 911 GiB/s  | 865 GiB/s        |

at 1 GiB the kernels reach 87 percent of the plain read, so memory is the limit again, and this time it is a much faster memory.
on 256 MiB that is 44 times the single thread simd version and 36 times the two fast cores of the laptop.

the smaller sizes are left out of the table.
at 4 MiB and 64 MiB the data fits in the cache of the card, so the speeds go above what the memory can do, and the timings of such short kernels vary by tens of percent.

::stage{id=10-gpu-cutile}

## cutile in rust

cuTile is nvidia's tile programming model.
a kernel works on whole tiles and the compiler decides how threads and memory are used.
its rust version, cutile-rs, is described by nvidia as experimental, and this is version 0.5.0.

the kernel language reduces and scans over single numbers, and not over structs, so the four number summary cannot be a custom reduction.
the summary of a tile can be made from prefix sums instead.
with P the running sum of the tile and E the running sum before each value, which is P minus the value

- the sum of the tile is the last P
- the best run that starts at its beginning is the largest P
- the best run that ends at its end is the sum minus the smallest E
- the best run inside it is the largest of P minus the smallest E so far, which is a scan with min

a block walks over its tiles and joins them into one summary with the same formulas as the cpu versions.
the summaries of the blocks are joined on the host.

```rust file=problems/max-subarray/cutile/src/main.rs lines=26-84

```

two things did not work the way the documentation suggested.
converting a tile from `i32` to `i64` with `convert_tile` stops with "not yet implemented" when the kernel is compiled, and `exti` does the same job.
and the input has to be a multiple of the tile size times the number of blocks, because a tile partly outside the input would feed padding into the sums.
it is checked against kadane on the cpu like the cuda version, on three value ranges, one of them all negative.

the time is wall-clock around the launch and not cuda events, so it includes the launch itself.
at 1 GiB that is a few percent of the kernel, and at the smaller sizes it is more.

| values         | cutile    | cuda             |
| -------------- | --------- | ---------------- |
| 2^26 (256 MiB) | 368 GiB/s | 777 to 785 GiB/s |
| 2^28 (1 GiB)   | 380 GiB/s | 793 GiB/s        |

it is about half of the cuda version.
the tile size and the number of blocks matter, and these are the numbers at 1 GiB.

| tile        | 1024 blocks | 4096 blocks | 16384 blocks |
| ----------- | ----------- | ----------- | ------------ |
| 256 values  | 238 GiB/s   | 245 GiB/s   | 248 GiB/s    |
| 512 values  | 283 GiB/s   | 283 GiB/s   | 275 GiB/s    |
| 1024 values | 380 GiB/s   | 394 GiB/s   | 397 GiB/s    |
| 2048 values | 220 GiB/s   | 219 GiB/s   | 220 GiB/s    |
| 4096 values | 204 GiB/s   | 209 GiB/s   | 211 GiB/s    |

i do not know why it is slower.
the cuda version was written by hand, with every summary in registers and the joins done with shuffles, and here the compiler makes those choices.
tiles of 2048 values and more are much slower, which looks like a limit on what the compiler can keep on the chip, but that is a guess.
without access to the counters i could not see where the time goes.

::stage{id=11-span}

## a tangent, where the run is

the problem asks for the sum, but when the answer is used for something it is usually the run itself that is wanted, where it starts and where it ends.
that is a small change to the answer and it turned out to change the speed more than anything in the first steps.

several runs can have the best sum, so the answer needs a rule.
here it is the run that ends first and, of those, the one that starts first.
the reference for this is the quadratic version again, and the tests use values between -3 and 3 so that ties are common.

```rust file=problems/max-subarray/src/lib.rs lines=33-39

```

kadane's algorithm only has to remember one more thing, where the run it is on began.
when the run so far is below zero the next value starts a new one, and when the best sum is beaten the start and the end are stored with it.

```rust file=problems/max-subarray/src/kadane.rs lines=47-71

```

the other way is to leave the fast version as it is.
find the sum with `kadane_two_best` or `simd_gather`, then walk the input once more and stop at the first value where the run reaches that sum.
that second pass keeps no best sum, only the start, and it stops early.

```rust file=problems/max-subarray/src/locate.rs lines=8-37

```

these are cycles per value on the same core and the same data as the earlier steps.
the clock was a little lower, 4.3 to 4.6 GHz, for the runs of this tangent, and cycles do not depend on it.

| values | kadane | kadane_two_best | kadane_span | kadane_span_two_best | locate_two_best | locate_simd |
| ------ | ------ | --------------- | ----------- | -------------------- | --------------- | ----------- |
| 16K    | 2.00   | 1.23            | 4.05        | 3.38                 | 1.90            | 3.92        |
| 1M     | 2.01   | 1.23            | 4.08        | 3.37                 | 5.47            | 4.89        |
| 64M    | 2.33   | 1.73            | 4.06        | 3.41                 | 6.00            | 5.05        |

`kadane_span` takes twice as long as `kadane` for one extra variable, 4.1 cycles and 14 instructions per value against 2.0 and 7.5.
two accumulators help less than before, 3.4 cycles.

the locating versions depend on where the answer is, because the second pass stops there.
on this data the best run ends at 16 percent of the input at 16K values, and at 99 percent at 1M and 98 percent at 64M, so only the first size gets the early exit.
when the answer is late it is two full passes, and that is worse than one slow one.
at 16K `locate_simd` is the small input flaw of the vector version again.

::stage{id=12-span-branch}

## the restart as a branch

the instructions of `kadane_span` show why it is slow.
in `kadane` the restart was a branch that the processor guesses right nearly every time, so the running sum cost one add.
here the compiler turned the restart into conditional moves.

```asm
test   rcx, rcx            ; the run so far
cmovle rcx, r14            ; not above zero, so it becomes zero (r14 holds zero)
cmovs  r8, rbx             ; below zero, so the start becomes this index
add    rcx, r15            ; plus the value
```

the next value has to wait for the test, the move and the add, and that is the chain.
it is the same dependency problem as before with a different variable.

the compiler turns a conditional into a branch when it looks like the better choice, and it did so for kadane's `max`.
writing the restart with the same compare as kadane gets the branch back, and the code also marks it as rare.
i changed both at once and did not test whether the mark matters.

```rust file=problems/max-subarray/src/kadane.rs lines=136-153

```

the loop is now the compare for the restart and the compare for the best run, and both are branches that are almost never taken.

```asm
movsxd r14, dword ptr [rsi + 4*rbx]   ; the next value
add    rcx, r14                       ; the run so far plus the value
cmp    rcx, r14
jl     start_over                     ; the value alone is larger
cmp    rcx, rax                       ; the best sum so far
jle    next                           ; not beaten
```

| values | kadane_span | kadane_span_branch | kadane_span_branch_two_best | locate_branch_two_best | locate_branch_simd |
| ------ | ----------- | ------------------ | --------------------------- | ---------------------- | ------------------ |
| 16K    | 4.05        | 2.15               | 2.30                        | 1.47                   | 3.55               |
| 1M     | 4.08        | 2.27               | 2.26                        | 2.73                   | 2.47               |
| 64M    | 4.06        | 2.26               | 2.48                        | 3.69                   | 2.74               |

that is 1.8 times faster, and about as fast as `kadane`, which takes 2.0 to 2.4 cycles.
the start and the end cost 5.5 more instructions per value, 13.0 against 7.5, and the core runs them in the time it was already spending.
a second accumulator no longer helps, 2.26 against 2.27 at 1M, because the best sum is no longer what the loop waits for.
i did not look further into what limits it now.

the locating versions are at best a little behind the one pass, 2.5 to 2.7 cycles against 2.3 at 1M, and they only win when the best run ends early.

there is a catch, and it is the one from the first step.
on the data that drifts down, values between -3000 and 1000 at 1M values, the branches are no longer guessed right.

| 1M values, -3000 to 1000 | cycles per value |
| ------------------------ | ---------------- |
| kadane                   | 9.5              |
| kadane_span              | 4.1              |
| kadane_span_branch       | 12.9             |

the conditional moves of the slow version do not depend on the data, so on this data it is three times faster than the branch version and more than twice as fast as kadane.
on the friendly data it is the worst, and the compiler's choice for it was not wrong, only a bet on different data.
which of the two to use depends on what the real inputs look like.

::stage{id=13-uiua}

## the last one, in uiua

[uiua](https://www.uiua.org) is an array language where a program is a line of glyphs, and a loop is rarely written out.
`gpuiua` is a compiler i have been writing that takes a uiua function and turns it into GPU compute shaders, with the sizes of the input baked in.
it is not published, so the code in this step expects a checkout of it next to the other projects.

the problem fits an array language.
a run is the difference of two running sums, so the best run that ends at a value is its running sum minus the smallest running sum before it.
that is the same formula the cuTile version used inside a tile, and here it is the whole program.

```text file=problems/max-subarray/uiua/max_subarray.ua lines=1-5

```

read from the right, `⊂0\+` is the running sums with a zero in front, so a run can start at the first value.
`⊃(↘¯1\↧|↘1)` makes two arrays from them, the running smallest without the last one and the sums without the first one.
`-` subtracts one from the other, and `/↥` takes the largest.
two scans, a subtraction and a reduction, and no loop to write.
`gpuiua` knows how to run scans and reductions in parallel, so none of this is written for the GPU.

the running sums of this input stay below 2^24, so the default `f32` shaders hold them exactly.
the runner checks every answer against kadane, which would catch it if they did not.
`f64` also works on the 4090, and it is the only safe choice for inputs of long runs of negative values, whose sums leave that range.

these ran on a rented RTX 4090.
the first three columns are gpuiua and the last is the uiua interpreter on the instance's processor, on the same input.
the kernel time is the mean of ten runs with the data already on the card, and with copies it includes the copy to the card and the answer back.
the times are worked out from the throughput the runner printed, which is in brackets.

| values        | gpuiua kernel, f32       | gpuiua with copies, f32          | gpuiua kernel, f64 | uiua interpreter   |
| ------------- | ------------------------ | -------------------------------- | ------------------ | ------------------ |
| 2^20 (4 MiB)  | 0.16 ms (24 to 25 GiB/s) | 1.4 to 1.6 ms (2.4 to 2.9 GiB/s) | 0.14 ms (27 GiB/s) | 12 ms (0.3 GiB/s)  |
| 2^22 (16 MiB) | 0.28 ms (55 GiB/s)       | 4.1 ms (3.8 GiB/s)               | 0.34 ms (46 GiB/s) | 58 ms (0.3 GiB/s)  |
| 2^24 (64 MiB) | 1.2 ms (52 to 53 GiB/s)  | 35 to 39 ms (1.6 to 1.8 GiB/s)   | not run            | 313 ms (0.2 GiB/s) |

the f64 column stops at 2^23 where it takes 0.8 ms and gives 39 GiB/s.
at 2^24 the kernel is about 260 times faster than the interpreter, and with the copies it is about 8 times faster.
the sizes stop at 2^24 because the shaders use wgpu's default limit of 128 MiB for one buffer, and the running sums need one more value than the input.
2^26 did not run, so these are smaller sizes than the cuda numbers above and not strictly comparable.

at 64 MiB it is about 15 times slower than the cuda version, which reached 777 to 793 GiB/s, and 7 times slower than the first cuTile version.
it is 2.7 times the vector version on the laptop, 52 against 19.5 GiB/s, but only while the data is already on the card.
with the copies it is far slower than the laptop, so for a single answer it would not pay.

the profiler of `gpuiua` shows where the time goes at 2^24.
there are 8 shader stages and they add up to 1.13 ms, which is the 52 GiB/s.
each of the two scans has a stage over the whole array that takes 0.32 and 0.36 ms, and the three stages that reduce blocks take 0.12 to 0.18 ms.
the scans write their results to memory and the next stage reads them back, where the cuda version keeps everything in registers and reads the input once.
i did not try to fuse them.

the shaders are kept in the project too, the `shaders` directory in the file explorer below, one file per stage, as `gpuiua` wrote them for 2^24 values.
this is the second stage, the scan of the whole array.

```wgsl file=problems/max-subarray/uiua/shaders/stage_2.wgsl lines=31-100

```

a workgroup of 64 threads takes a block of 16384 values and walks through it in tiles of 2048.
it loads a tile into workgroup memory, each thread sums its own run of 32 values, the 64 run totals are scanned together, and each thread adds the total before its run.
the sum carried from the previous blocks comes from the stage before, which scanned the 1024 block totals.
that is the standard shape of a parallel scan, and nobody had to write it for this problem.

## what this shows

- the biggest win was the first one, from quadratic to linear, and it was about 8000 times.
- the next was cutting the right chain, two accumulators for the best sum, which is 1.6 times in the cache for a few lines, and it came after a step that was a failure.
- then the vector version, 2.6 to 2.8 times faster than kadane.
- on large inputs the memory system is the limit, one core gets most of it and two fast cores get about 10 to 20 percent more.
- the gpu is 36 to 44 times faster than the laptop on the same input, and reaches 87 percent of what a plain read of its memory gives.
- in uiua the whole solution is one line of two scans and a reduction, and it runs on the GPU without any GPU code, 15 times slower than the hand written cuda, and 2.7 times the laptop vector version while the data is already on the card.
- the first version in cuTile has a shorter kernel and is half as fast as the one in cuda, and the tile size alone moves it by a factor of two.
- threads on a chip with fast and slow cores need care, using every thread was slower than one, and leaving the slow cores out helped.
- asking for where the best run is, not only its sum, doubled the time at first because the compiler chose conditional moves, and a branch fixed it on friendly data, and on data that drifts down it is three times slower than those conditional moves.
- the measurements needed as much work as the code, the laptop changed its own clock in the middle of runs and the speed of kadane depends on the data.

## what i would do next

- try more than two accumulators, and a version of the running sum without the branch.
- write the version that transposes in registers instead of gathering.
- fix the small input case, which is slower than kadane.
- make the second pass that finds the run faster, it is a scalar loop and it costs more than the vector pass before it.
- find out whether the mark that the restart is rare matters, or only the way the compare is written.
- find out where the cuTile version loses its time, which needs a machine where the profiler can read the counters.
- let `gpuiua` use larger buffers, so the uiua version can run at 2^26 and above, and fuse its scans so it reads the input once.
- try the cuda version on a stock 24 GB card, and with the clocks locked if the machine allows it.
