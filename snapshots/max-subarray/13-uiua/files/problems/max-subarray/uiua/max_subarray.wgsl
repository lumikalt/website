// The shaders gpuiua makes from max_subarray.ua for 2^24 values in F32, one per stage.
// cargo run --release -- --wgsl 24

// stage 0
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> scratch: array<T, 64>;

// The operand is 1 x 16777216 x 1, row-major. Workgroup `w` handles slice
// `part` of the rows for one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = wid.x + wid.y * 65535u;
    let j = w / 1024u;
    let part = w % 1024u;
    let jb = j / 1u;
    let jr = j % 1u;
    var acc: T = 0.0;
    // `j` is the same for the whole workgroup, so the barriers below stay uniform.
    if (j < 1u) {
        for (var k = part * 16384u + lid.x; k < min(part * 16384u + 16384u, 16777216u); k += 64u) {
            let idx = (jb * 16777216u + k) * 1u + jr;
    let v1: T = in0[idx];
            acc = (acc + v1);
        }
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = (scratch[lid.x] + scratch[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u && j < 1u) {
        out0[(jb * 1024u + part) * 1u + jr] = scratch[0];
    }
}


// stage 1
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> tile: array<T, 2048>;
var<workgroup> sums: array<T, 64>;
const PER: u32 = 32u;

// The operand is 1 x 1024 x 1, row-major. Workgroup `w` scans block
// `part` (1024 rows) of one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let w = wid.x + wid.y * 65535u;
    let j = w / 1u;
    let part = w % 1u;
    let jb = j / 1u;
    let jr = j % 1u;
    // `j` is uniform across the workgroup; out-of-range ones just get empty blocks.
    let first = select(1024u, min(part * 1024u, 1024u), j < 1u);
    let count = min(first + 1024u, 1024u) - first;
    var carry: T = 0.0;
    for (var base = 0u; base < count; base += 2048u) {
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            var x: T = 0.0;
            if (base + at < count) {
                let idx = (jb * 1024u + first + base + at) * 1u + jr;
                x = in0[idx];
            }
            tile[at] = x;
        }
        workgroupBarrier();
        // Each thread scans its own run of the tile.
        var run: T = 0.0;
        for (var i = 0u; i < PER; i++) {
            run = (run + tile[t * PER + i]);
            tile[t * PER + i] = run;
        }
        sums[t] = run;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off << 1u) {
            var v = sums[t];
            if (t >= off) {
                v = (sums[t - off] + v);
            }
            workgroupBarrier();
            sums[t] = v;
            workgroupBarrier();
        }
        var before: T = carry;
        if (t > 0u) {
            before = (carry + sums[t - 1u]);
        }
        for (var i = 0u; i < PER; i++) {
            tile[t * PER + i] = (before + tile[t * PER + i]);
        }
        let total = (carry + sums[63u]);
        workgroupBarrier();
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            if (base + at < count) {
                let idx = (jb * 1024u + first + base + at) * 1u + jr;
                out0[idx] = tile[at];
            }
        }
        carry = total;
        workgroupBarrier();
    }
}


// stage 2
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read> in1: array<T>;
@group(0) @binding(2) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> tile: array<T, 2048>;
var<workgroup> sums: array<T, 64>;
const PER: u32 = 32u;

// The operand is 1 x 16777216 x 1, row-major. Workgroup `w` scans block
// `part` (16384 rows) of one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let w = wid.x + wid.y * 65535u;
    let j = w / 1024u;
    let part = w % 1024u;
    let jb = j / 1u;
    let jr = j % 1u;
    // `j` is uniform across the workgroup; out-of-range ones just get empty blocks.
    let first = select(16777216u, min(part * 16384u, 16777216u), j < 1u);
    let count = min(first + 16384u, 16777216u) - first;
    var carry: T = 0.0;
    if (part > 0u && j < 1u) {
        carry = (in1[(jb * 1024u + part - 1u) * 1u + jr] + carry);
    }
    for (var base = 0u; base < count; base += 2048u) {
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            var x: T = 0.0;
            if (base + at < count) {
                let idx = (jb * 16777216u + first + base + at) * 1u + jr;
    let v1: T = in0[idx];
                x = v1;
            }
            tile[at] = x;
        }
        workgroupBarrier();
        // Each thread scans its own run of the tile.
        var run: T = 0.0;
        for (var i = 0u; i < PER; i++) {
            run = (run + tile[t * PER + i]);
            tile[t * PER + i] = run;
        }
        sums[t] = run;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off << 1u) {
            var v = sums[t];
            if (t >= off) {
                v = (sums[t - off] + v);
            }
            workgroupBarrier();
            sums[t] = v;
            workgroupBarrier();
        }
        var before: T = carry;
        if (t > 0u) {
            before = (carry + sums[t - 1u]);
        }
        for (var i = 0u; i < PER; i++) {
            tile[t * PER + i] = (before + tile[t * PER + i]);
        }
        let total = (carry + sums[63u]);
        workgroupBarrier();
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            if (base + at < count) {
                let idx = (jb * 16777216u + first + base + at) * 1u + jr;
                out0[idx] = tile[at];
            }
        }
        carry = total;
        workgroupBarrier();
    }
}


// stage 3
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> scratch: array<T, 64>;

// The operand is 1 x 16777217 x 1, row-major. Workgroup `w` handles slice
// `part` of the rows for one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = wid.x + wid.y * 65535u;
    let j = w / 1024u;
    let part = w % 1024u;
    let jb = j / 1u;
    let jr = j % 1u;
    var acc: T = BIG;
    // `j` is the same for the whole workgroup, so the barriers below stay uniform.
    if (j < 1u) {
        for (var k = part * 16385u + lid.x; k < min(part * 16385u + 16385u, 16777217u); k += 64u) {
            let idx = (jb * 16777217u + k) * 1u + jr;
    let v1q: u32 = idx / 1u;
    let v1r: u32 = idx % 1u;
    let v1k: u32 = v1q % 16777217u;
    let v1b: u32 = v1q / 16777217u;
    var v2: T;
    if (v1k < 1u) {
        v2 = 0.0;
    } else {
    let v3: T = in0[((v1b * 16777216u + (v1k - 1u)) * 1u + v1r)];
        v2 = v3;
    }
            acc = min(acc, v2);
        }
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = min(scratch[lid.x], scratch[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u && j < 1u) {
        out0[(jb * 1024u + part) * 1u + jr] = scratch[0];
    }
}


// stage 4
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> tile: array<T, 2048>;
var<workgroup> sums: array<T, 64>;
const PER: u32 = 32u;

// The operand is 1 x 1024 x 1, row-major. Workgroup `w` scans block
// `part` (1024 rows) of one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let w = wid.x + wid.y * 65535u;
    let j = w / 1u;
    let part = w % 1u;
    let jb = j / 1u;
    let jr = j % 1u;
    // `j` is uniform across the workgroup; out-of-range ones just get empty blocks.
    let first = select(1024u, min(part * 1024u, 1024u), j < 1u);
    let count = min(first + 1024u, 1024u) - first;
    var carry: T = BIG;
    for (var base = 0u; base < count; base += 2048u) {
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            var x: T = BIG;
            if (base + at < count) {
                let idx = (jb * 1024u + first + base + at) * 1u + jr;
                x = in0[idx];
            }
            tile[at] = x;
        }
        workgroupBarrier();
        // Each thread scans its own run of the tile.
        var run: T = BIG;
        for (var i = 0u; i < PER; i++) {
            run = min(run, tile[t * PER + i]);
            tile[t * PER + i] = run;
        }
        sums[t] = run;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off << 1u) {
            var v = sums[t];
            if (t >= off) {
                v = min(sums[t - off], v);
            }
            workgroupBarrier();
            sums[t] = v;
            workgroupBarrier();
        }
        var before: T = carry;
        if (t > 0u) {
            before = min(carry, sums[t - 1u]);
        }
        for (var i = 0u; i < PER; i++) {
            tile[t * PER + i] = min(before, tile[t * PER + i]);
        }
        let total = min(carry, sums[63u]);
        workgroupBarrier();
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            if (base + at < count) {
                let idx = (jb * 1024u + first + base + at) * 1u + jr;
                out0[idx] = tile[at];
            }
        }
        carry = total;
        workgroupBarrier();
    }
}


// stage 5
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read> in1: array<T>;
@group(0) @binding(2) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> tile: array<T, 2048>;
var<workgroup> sums: array<T, 64>;
const PER: u32 = 32u;

// The operand is 1 x 16777217 x 1, row-major. Workgroup `w` scans block
// `part` (16385 rows) of one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let w = wid.x + wid.y * 65535u;
    let j = w / 1024u;
    let part = w % 1024u;
    let jb = j / 1u;
    let jr = j % 1u;
    // `j` is uniform across the workgroup; out-of-range ones just get empty blocks.
    let first = select(16777217u, min(part * 16385u, 16777217u), j < 1u);
    let count = min(first + 16385u, 16777217u) - first;
    var carry: T = BIG;
    if (part > 0u && j < 1u) {
        carry = min(in1[(jb * 1024u + part - 1u) * 1u + jr], carry);
    }
    for (var base = 0u; base < count; base += 2048u) {
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            var x: T = BIG;
            if (base + at < count) {
                let idx = (jb * 16777217u + first + base + at) * 1u + jr;
    let v1q: u32 = idx / 1u;
    let v1r: u32 = idx % 1u;
    let v1k: u32 = v1q % 16777217u;
    let v1b: u32 = v1q / 16777217u;
    var v2: T;
    if (v1k < 1u) {
        v2 = 0.0;
    } else {
    let v3: T = in0[((v1b * 16777216u + (v1k - 1u)) * 1u + v1r)];
        v2 = v3;
    }
                x = v2;
            }
            tile[at] = x;
        }
        workgroupBarrier();
        // Each thread scans its own run of the tile.
        var run: T = BIG;
        for (var i = 0u; i < PER; i++) {
            run = min(run, tile[t * PER + i]);
            tile[t * PER + i] = run;
        }
        sums[t] = run;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off << 1u) {
            var v = sums[t];
            if (t >= off) {
                v = min(sums[t - off], v);
            }
            workgroupBarrier();
            sums[t] = v;
            workgroupBarrier();
        }
        var before: T = carry;
        if (t > 0u) {
            before = min(carry, sums[t - 1u]);
        }
        for (var i = 0u; i < PER; i++) {
            tile[t * PER + i] = min(before, tile[t * PER + i]);
        }
        let total = min(carry, sums[63u]);
        workgroupBarrier();
        for (var i = 0u; i < PER; i++) {
            let at = i * 64u + t;
            if (base + at < count) {
                let idx = (jb * 16777217u + first + base + at) * 1u + jr;
                out0[idx] = tile[at];
            }
        }
        carry = total;
        workgroupBarrier();
    }
}


// stage 6
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read> in1: array<T>;
@group(0) @binding(2) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> scratch: array<T, 64>;

// The operand is 1 x 16777216 x 1, row-major. Workgroup `w` handles slice
// `part` of the rows for one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = wid.x + wid.y * 65535u;
    let j = w / 1024u;
    let part = w % 1024u;
    let jb = j / 1u;
    let jr = j % 1u;
    var acc: T = -BIG;
    // `j` is the same for the whole workgroup, so the barriers below stay uniform.
    if (j < 1u) {
        for (var k = part * 16384u + lid.x; k < min(part * 16384u + 16384u, 16777216u); k += 64u) {
            let idx = (jb * 16777216u + k) * 1u + jr;
    let v1q: u32 = idx / 1u;
    let v1r: u32 = idx % 1u;
    let v1k: u32 = v1q % 16777216u;
    let v1b: u32 = v1q / 16777216u;
    let cv2: u32 = ((v1b * 16777217u + v1k + 0u) * 1u + v1r);
    let v3: T = in1[cv2];
    let v4q: u32 = idx / 1u;
    let v4r: u32 = idx % 1u;
    let v4k: u32 = v4q % 16777216u;
    let v4b: u32 = v4q / 16777216u;
    let cv5: u32 = ((v4b * 16777217u + v4k + 1u) * 1u + v4r);
    let v6q: u32 = cv5 / 1u;
    let v6r: u32 = cv5 % 1u;
    let v6k: u32 = v6q % 16777217u;
    let v6b: u32 = v6q / 16777217u;
    var v7: T;
    if (v6k < 1u) {
        v7 = 0.0;
    } else {
    let v8: T = in0[((v6b * 16777216u + (v6k - 1u)) * 1u + v6r)];
        v7 = v8;
    }
    let v9: T = (v7 - v3);
            acc = max(acc, v9);
        }
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = max(scratch[lid.x], scratch[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u && j < 1u) {
        out0[(jb * 1024u + part) * 1u + jr] = scratch[0];
    }
}


// stage 7
@group(0) @binding(0) var<storage, read> in0: array<T>;
@group(0) @binding(1) var<storage, read_write> out0: array<T>;

alias T = f32;
const BIG: T = 3.4028235e38;
// Floored modulo, unlike WGSL's truncated `%`. GPU division isn't always
// correctly rounded, so `floor(b / a)` can be one off for exact multiples;
// the result is brought back into range.
fn umod(b: T, a: T) -> T {
    var r = b - a * floor(b / a);
    if (r * a < T(0.0)) {
        r += a;
    } else if (abs(r) >= abs(a)) {
        r -= a;
    }
    return r;
}

// Division, corrected to be as exact as an IEEE one: GPUs may divide with a
// reciprocal and so miss by a few ulps, which turns `6 / 3` into 1.9999999 and
// `⌊÷` into the wrong integer. One step with the exact remainder fixes it.
fn divx(b: T, a: T) -> T {
    let q = b / a;
    let r = fma(-q, a, b);
    return select(q, q + r / a, (r == r) && (a != T(0.0)) && (abs(q) < T(1.0e30)));
}
var<workgroup> scratch: array<T, 64>;

// The operand is 1 x 1024 x 1, row-major. Workgroup `w` handles slice
// `part` of the rows for one (batch, column) pair `j`.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = wid.x + wid.y * 65535u;
    let j = w / 1u;
    let part = w % 1u;
    let jb = j / 1u;
    let jr = j % 1u;
    var acc: T = -BIG;
    // `j` is the same for the whole workgroup, so the barriers below stay uniform.
    if (j < 1u) {
        for (var k = part * 1024u + lid.x; k < min(part * 1024u + 1024u, 1024u); k += 64u) {
            let idx = (jb * 1024u + k) * 1u + jr;
            acc = max(acc, in0[idx]);
        }
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = max(scratch[lid.x], scratch[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u && j < 1u) {
        out0[(jb * 1u + part) * 1u + jr] = scratch[0];
    }
}


