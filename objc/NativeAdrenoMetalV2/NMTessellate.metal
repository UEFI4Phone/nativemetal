// Tessellation of patches into an indexed triangle list, run before the render pass that draws them.
// Source of kNmTessellateMetallib (NMTessellateMetallib.h); see NMTessellation.inc for how it is used.
// Compiled with -std=metal3.1; regenerate the header after any change.
//
// Points and connectivity follow the Direct3D 11 fixed function tessellator reference, which Apple's GPUs
// match, after its OpenCL port in Mesa (src/poly/cl/tessellator.h):
//
//   Copyright (c) Microsoft Corporation
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without
//   limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
//   Software, and to permit persons to whom the Software is furnished to do so, subject to the following
//   conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions
//   of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
//   TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
//   THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
#include <metal_stdlib>
using namespace metal;

// NMV2TessParams in NMTessellation.inc.
struct Params {
    uint patchCount, instanceCount, patchStart, baseInstance;  // MTLDrawPatchIndirectArguments
    uint controlPoints, controlPointIndexed, patchIndexed;
    uint quad;            // 0 triangle
    uint partition;       // MTLTessellationPartitionMode
    uint counterclockwise;
    uint factorStep;      // MTLTessellationFactorStepFunction
    uint instanceStride;  // bytes
    float scale, maxFactor;  // the scale is one that a half can hold
    uint firstControlPoint;  // added to what the control point index buffer is read at
    uint headerAt, heapStart, heapEnd;  // bytes from the start of the buffer that also takes points and indices
};
struct Header { uint controlPoints, baseInstance, controlPointIndexed, firstControlPoint; };  // then point 0
struct Heap { atomic_uint used, needed; };  // units of 16 bytes, over all draws of the command buffer
struct Point { float u, v; uint patch, instance; };
struct Count { uint points, indices; };
struct DrawArgs { uint indexCount, instanceCount, indexStart; int baseVertex; uint baseInstance; };
constant uint kBlock = 64;

constant uint ONE = 0x10000, HALF = 0x8000;
static uint fxp(float f) { return uint(f * 65536.0f + 0.5f); }
static uint fxpCeil(uint x) { return (x + 0xffff) & 0x7fff0000; }
static uint dropTopBit(uint x) { return x ? x & ~(1u << (31 - clz(x))) : 0; }

// One edge or axis divided by its factor.
struct Axis {
    bool odd;
    uint invFloor, invCeil, fraction;
    int half_, split, points;
    void set(bool isOdd, uint f) {
        odd = isOdd;
        uint h = (f + 1) / 2;
        if (odd || h == HALF) h += HALF;
        const uint lo = h & 0x7fff0000, hi = fxpCeil(h);
        fraction = h - lo;
        half_ = int(hi >> 16);
        split = hi == lo ? half_ + 1
                : odd    ? (lo == ONE ? 0 : int(dropTopBit((lo >> 16) - 1) << 1) + 1)
                         : int(dropTopBit(lo >> 16) << 1) + 1;
        const int o = odd ? 1 : 0;
        invFloor = fxp(1.0f / float(int((lo * 2) >> 16) - o));
        invCeil = fxp(1.0f / float(int((hi * 2) >> 16) - o));
        const int r = int(fxpCeil((f + (odd ? ONE + 1 : 1)) / 2) >> 15);
        points = odd ? r : r + 1;
    }
    uint at(int p) const {
        const bool flip = p >= half_;
        if (flip) p = (half_ << 1) - p - (odd ? 1 : 0);
        if (p == half_) return HALF;
        const uint onCeil = uint(p), onFloor = p > split ? onCeil - 1 : onCeil;
        const uint x = (onFloor * invFloor * (ONE - fraction) + onCeil * invCeil * fraction + HALF) >> 16;
        return flip ? ONE - x : x;
    }
};

// A row of points: consecutive indices, where one entry may be a point of another row.
struct Row {
    int base, step, swapAt, swapTo;
    int operator[](int i) const { return i == swapAt ? swapTo : base + step * i; }
};
static Row row(int base, int step = 1, int swapAt = -1, int swapTo = 0) { return {base, step, swapAt, swapTo}; }

// The factors of a patch. `quad` is a constant wherever this is used, so that each kind compiles to its own code, and
// the edges are worked out where they are needed: an array of them costs far more than it saves.
struct Patch {
    bool quad, culled, single, reduced;
    device const half *factors;
    float scale, maxFactor;
    uint partition;
    Axis inside[2];
    int points, indices, insideBase;

    static float limit(float f, uint mode, float maxFactor, float largest) {
        // fractional odd: nothing divided means everything has a border once one edge is divided
        const float lower = mode == 3 ? 2.0f : mode == 2 && largest > 1.0f + 0x1p-17f ? 1.0f + 0x1p-16f : 1.0f;
        const float most = clamp(maxFactor, 1.0f, 64.0f);
        const float upper = max(mode == 2 ? floor((most - 1.0f) * 0.5f) * 2.0f + 1.0f : most, lower);  // odd: the odd number below
        f = clamp(f, lower, upper);
        if (mode <= 1) f = ceil(f);
        if (mode == 0) f = float(1u << (32 - clz(uint(f) - 1)));  // the next power of two; clz(0) is 32
        return f;
    }
    // Factor and scale are positive and numbers. By their bits: fast math ignores NaN, and Adreno may read a half so
    // small that it is denormal as zero.
    bool divides(int i) const {
        return as_type<uint>(scale) - 1 < 0x7f800000u && uint(as_type<ushort>(factors[i])) - 1 < 0x7c00u;
    }
    float factor(int i) const {  // with every factor at its minimum when `reduced`
        return !divides(i) ? 0.0f : reduced ? 1.0f : float(factors[i]) * scale;
    }
    float edgeFactor(int i) const { return limit(factor(i), partition, maxFactor, 0); }
    Axis edge(int i) const {
        const float f = edgeFactor(i);
        Axis a;
        a.set(partition <= 1 ? (int(f) & 1) != 0 : partition == 2, fxp(f));
        return a;
    }
    void set() {
        const int edges = quad ? 4 : 3;
        culled = false;
        single = false;
        points = indices = insideBase = 0;
        float largest = 0;
        bool ones = partition != 3;
        for (int i = 0; i < edges; ++i) {
            culled = culled || !divides(i);
            const float e = edgeFactor(i);
            largest = max(largest, e);
            ones = ones && fxp(e) == ONE;
        }
        if (culled) return;
        float u = factor(edges), v = quad ? factor(edges + 1) : 1.0f;
        if (quad) largest = max(largest, max(u, v));
        u = limit(u, partition, maxFactor, largest);
        v = quad ? limit(v, partition, maxFactor, largest) : 1.0f;
        single = ones && fxp(u) == ONE && fxp(v) == ONE;
        if (single) {
            points = quad ? 4 : 3;
            indices = quad ? 6 : 3;
            return;
        }
        int outer = 0;
        for (int i = 0; i < edges; ++i) outer += edge(i).points;
        insideBase = outer - edges;
        inside[0].set(partition <= 1 ? (int(u) & 1) != 0 && u != 1.0f : partition == 2, fxp(u));
        inside[0].points = max(inside[0].odd ? 4 : 3, inside[0].points);
        if (quad) {
            inside[1].set(partition <= 1 ? (int(v) & 1) != 0 && v != 1.0f : partition == 2, fxp(v));
            inside[1].points = max(inside[1].odd ? 4 : 3, inside[1].points);
            const int nu = inside[0].points, nv = inside[1].points;
            points = insideBase + (nu - 2) * (nv - 2);
            const int rings = min(nu + 1, nv + 1) >> 1;
            indices = outer * 3 + 12 * rings * (nu + nv) - (nu + nv) * 18 - 24 * rings * (rings - 1);
            const bool byU = nu > nv;
            const bool major = byU ? inside[0].odd : inside[1].odd, minor = byU ? inside[1].odd : inside[0].odd;
            if (minor) indices += 12 * ((max(nu, nv) >> 1) - (min(nu, nv) >> 1)) + (major ? 6 : 12);
        } else {
            const int n = inside[0].points, interior = (n >> 1) - 1, even = inside[0].odd ? 0 : 1, rings = (n + 1) >> 1;
            points = insideBase + 3 * (interior * (interior + even)) + even;
            indices = (rings * 18 - 27) * n + 3 * outer - rings * 18 * (rings - 1) + (inside[0].odd ? 3 : 0);
        }
    }
};

struct Writer {
    device Point *point;
    device uint *index;
    uint patch, instance, first;
    bool reverse;
    void at(uint u, uint v) {
        *point++ = {float(u) * 0x1p-16f, float(v) * 0x1p-16f, patch, instance};
    }
    void triangle(int a, int b, int c) {
        index[0] = first + uint(a);
        index[1] = first + uint(reverse ? c : b);
        index[2] = first + uint(reverse ? b : c);
        index += 3;
    }
    // Two rows of a regular ring; the outer one is two points longer when `trapezoid`.
    void regular(bool trapezoid, int diagonals, int n, Row in, Row out) {
        int i = 0, o = 0, p = 0;
        if (trapezoid) {
            triangle(out[0], out[1], in[0]);
            ++o;
        }
        if (diagonals == 0) {  // inside to outside
            for (; p < n - 1; ++p, ++i, ++o) {
                triangle(in[i], out[o], out[o + 1]);
                triangle(in[i], out[o + 1], in[i + 1]);
            }
        } else if (diagonals == 1) {  // the same except in the middle
            for (; p < n / 2 - 1; ++p, ++i, ++o) {
                triangle(out[o], out[o + 1], in[i]);
                triangle(in[i], out[o + 1], in[i + 1]);
            }
            triangle(out[o], in[i + 1], in[i]);
            triangle(out[o], out[o + 1], in[i + 1]);
            ++i;
            ++o;
            for (p += 2; p < n; ++p, ++i, ++o) {
                triangle(out[o], out[o + 1], in[i]);
                triangle(in[i], out[o + 1], in[i + 1]);
            }
        } else {  // mirrored
            for (; p < n / 2; ++p, ++i, ++o) {
                triangle(out[o], in[i + 1], in[i]);
                triangle(out[o], out[o + 1], in[i + 1]);
            }
            for (; p < n - 1; ++p, ++i, ++o) {
                triangle(in[i], out[o], out[o + 1]);
                triangle(in[i], out[o + 1], in[i + 1]);
            }
        }
        if (trapezoid) triangle(out[o], out[o + 1], in[i]);
    }
    // Where vertex i ends up on half an edge at the largest factor, in ruler function split order.
    static int order(int x) {
        if (x < 2) return x * 0x20;
        const int shift = (x & 1) == 0 ? 1 : (x & 3) == 3 ? 2 : (x & 7) == 5 ? 3 : x != 17 ? 4 : 5;
        return min(0xf, 0x20 >> shift) + (x >> shift);
    }
    static int loopStart(int n) { return n < 2 ? 1 : n == 2 ? 17 : n < 5 ? 9 : n < 9 ? 5 : n < 17 ? 3 : 2; }
    static int loopEnd(int n) { return n < 2 ? 0 : n < 4 ? 17 : n < 8 ? 25 : n < 16 ? 29 : n < 32 ? 31 : 32; }
    // Two rows with different factors.
    void transition(Row in, thread const Axis &ia, Row out, thread const Axis &oa) {
        const int ni = ia.half_ - (ia.odd ? 1 : 0), no = oa.half_ - (oa.odd ? 1 : 0);
        const int start = min(loopStart(ni), loopStart(no)), end = loopEnd(max(ni, no));
        int i = 0, o = 0;
        if (no > 0) {
            triangle(out[0], out[1], in[0]);
            ++o;
        }
        for (int k = start; k <= end; ++k) {
            const int bound = order(k);
            if (bound < ni) {
                triangle(in[i], out[o], in[i + 1]);
                ++i;
            }
            if (bound < no) {
                triangle(out[o], out[o + 1], in[i]);
                ++o;
            }
        }
        if (ia.odd && oa.odd) {
            triangle(in[i], out[o], in[i + 1]);
            triangle(in[i + 1], out[o], out[o + 1]);
            ++i;
            ++o;
        } else if (oa.odd) {
            triangle(in[i], out[o], out[o + 1]);
            ++o;
        } else if (ia.odd) {
            triangle(in[i], out[o], in[i + 1]);
            ++i;
        }
        for (int k = end; k >= start; --k) {
            const int bound = order(k);
            if (bound < no) {
                triangle(out[o], out[o + 1], in[i]);
                ++o;
            }
            if (bound < ni) {
                triangle(in[i], out[o], in[i + 1]);
                ++i;
            }
        }
        if (no > 0) triangle(out[o], out[o + 1], in[i]);
    }

    void triangles(thread const Patch &t) {
        for (int e = 0; e < 3; ++e) {
            const Axis edge = t.edge(e);
            const int end = edge.points - 1;
            for (int p = 0; p < end; ++p) {
                const uint x = edge.at(e == 1 ? p : end - p);
                at(e == 0 ? 0 : x, e == 0 ? x : e == 2 ? ONE - x : 0);
            }
        }
        thread const Axis &a = t.inside[0];
        for (int ring = 1; ring < a.points >> 1; ++ring) {
            const int end = a.points - 1 - ring;
            const uint perp = (a.at(ring) * 0xaaaa + HALF) >> 16;
            for (int e = 0; e < 3; ++e) {
                for (int p = ring; p < end; ++p) {
                    const uint x = a.at(e == 1 ? p : end - (p - ring)) - (perp + 1) / 2;
                    at(e == 0 ? perp : x, e == 0 ? x : e == 1 ? perp : ONE - x - perp);
                }
            }
        }
        if (!a.odd) at(0x5555, 0x5555);

        int in = t.insideBase, out = 0;
        for (int ring = 1; ring < (a.points + 1) >> 1; ++ring) {
            const int n = a.points - 2 * ring, in0 = in, out0 = out;
            for (int e = 0; e < 3; ++e) {
                Axis edge;
                if (ring == 1) edge = t.edge(e);
                const int m = ring == 1 ? edge.points : n + 2;
                const Row ir = e == 2 ? row(in, 1, n - 1, in0) : row(in), orow = e == 2 ? row(out, 1, m - 1, out0) : row(out);
                if (ring == 1) transition(ir, a, orow, edge);
                else regular(true, 2, n, ir, orow);
                out += m - 1;
                in += n - 1;
            }
        }
        if (a.odd) triangle(out, out + 1, out + 2);
    }

    void quads(thread const Patch &t) {
        for (int e = 0; e < 4; ++e) {
            const Axis edge = t.edge(e);
            const int end = edge.points - 1;
            for (int p = 0; p < end; ++p) {
                const uint x = edge.at(e == 1 || e == 2 ? p : end - p);
                at(e & 1 ? x : e == 2 ? ONE : 0, e & 1 ? (e == 3 ? ONE : 0) : x);
            }
        }
        thread const Axis *a = t.inside;
        const int nu = a[0].points, nv = a[1].points;
        const int pointRings = min(nu, nv) >> 1;
        for (int ring = 1; ring < pointRings; ++ring) {
            const int end[2] = {nu - 1 - ring, nv - 1 - ring};
            for (int e = 0; e < 4; ++e) {
                const int across = e & 1, along = 1 - across;  // the axis that is constant on this side, and the other
                const uint perp = a[across].at(e < 2 ? ring : end[across]);
                for (int p = ring; p < end[along]; ++p) {
                    const uint x = a[along].at(e == 1 || e == 2 ? p : end[along] - (p - ring));
                    at(along ? perp : x, along ? x : perp);
                }
            }
        }
        // An even factor leaves a row of points in the middle.
        if (nu > nv && !a[1].odd) {
            for (int p = pointRings; p <= nu - 1 - pointRings; ++p) at(a[0].at(p), HALF);
        } else if (nv >= nu && !a[0].odd) {
            for (int p = nv - 1 - pointRings; p >= pointRings; --p) at(HALF, a[1].at(p));
        }

        const int toCenter[2] = {(nu + 1) >> 1, (nv + 1) >> 1};
        const int degenerate[2] = {a[1].odd ? -1 : toCenter[1] - 1, a[0].odd ? -1 : toCenter[0] - 1};
        int in = t.insideBase, out = 0;
        for (int ring = 1; ring < min(toCenter[0], toCenter[1]); ++ring) {
            const int n[2] = {nu - 2 * ring, nv - 2 * ring}, in0 = in, out0 = out;
            for (int e = 0; e < 4; ++e) {
                const int x = (e + 1) & 1;
                const bool back = e >= 2 && ring == degenerate[x];  // along the middle row, the other way
                Axis edge;
                if (ring == 1) edge = t.edge(e);
                const int m = ring == 1 ? edge.points : n[x] + 2;
                const Row ir = back ? row(in, -1) : e == 3 ? row(in, 1, n[x] - 1, in0) : row(in);
                const Row orow = e == 3 ? row(out, 1, m - 1, out0) : row(out);
                if (ring == 1) transition(ir, a[x], orow, edge);
                else regular(true, 2, n[x], ir, orow);
                out += m - 1;
                in += e == 2 && back ? 1 - n[x] : n[x] - 1;
            }
        }
        // Odd factors leave a strip of quads in the middle.
        if (nu > nv && a[1].odd) {
            const int s = (((nu >> 1) - (nv >> 1)) << 1) + (a[0].odd ? 1 : 2);
            regular(false, 0, s + 1, row(out + 2 * s + 2, -1, 0, out), row(out + 1));
        } else if (nv >= nu && a[0].odd) {
            const int s = (((nv >> 1) - (nu >> 1)) << 1) + (a[1].odd ? 1 : 2);
            regular(false, a[1].odd ? 1 : 0, s + 1, row(out + 2 * s + 1, -1), row(out));
        }
    }
    void write(thread const Patch &t) {
        if (!t.single) {
            if (t.quad) quads(t);
            else triangles(t);
        } else if (t.quad) {
            at(0, 0);
            at(ONE, 0);
            at(ONE, ONE);
            at(0, ONE);
            triangle(0, 1, 3);
            triangle(1, 2, 3);
        } else {
            at(0, ONE);
            at(0, 0);
            at(ONE, 0);
            triangle(0, 1, 2);
        }
    }
};

// Patch `i` of the draw, counted through all instances. `reduced`: with every factor at its minimum.
static Patch patchAt(uint i, bool quad, device const Params &p, device const uchar *factors, device const uint *patchIndices,
                     bool reduced, thread uint &patch, thread uint &instance) {
    instance = i / p.patchCount;
    const uint place = p.patchStart + i % p.patchCount;
    patch = p.patchIndexed ? patchIndices[place] : place;
    uint at = 0;
    if (p.factorStep == 1 || p.factorStep == 3) at += place * (quad ? 12 : 8);  // whatever the patch index buffer says
    instance += p.baseInstance;
    if (p.factorStep >= 2) at += instance * p.instanceStride;
    Patch t;
    t.quad = quad;
    t.reduced = reduced;
    t.factors = (device const half *)(factors + at);
    t.scale = p.scale;
    t.maxFactor = p.maxFactor;
    t.partition = p.partition;
    t.set();
    return t;
}

// 1. How much every patch needs: points | indices << 13.
static void count(bool quad, device const Params &p, device const uchar *factors, device const uint *patchIndices, device uint *counts, uint i) {
    if (i >= p.patchCount * p.instanceCount) return;
    uint patch, instance;
    const Patch t = patchAt(i, quad, p, factors, patchIndices, false, patch, instance);
    counts[i] = uint(t.points) | uint(t.indices) << 13;
}
kernel void nm_tess_count(device const Params &p [[buffer(0)]], device const uchar *factors [[buffer(1)]],
                          device const uint *patchIndices [[buffer(2)]], device uint *counts [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    count(false, p, factors, patchIndices, counts, i);
}
kernel void nm_tess_count_quad(device const Params &p [[buffer(0)]], device const uchar *factors [[buffer(1)]],
                               device const uint *patchIndices [[buffer(2)]], device uint *counts [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    count(true, p, factors, patchIndices, counts, i);
}
static Count sumOf(device const uint *counts, uint from, uint to) {
    Count s = {0, 0};
    for (uint i = from; i < to; ++i) {
        s.points += counts[i] & 0x1fff;
        s.indices += counts[i] >> 13;
    }
    return s;
}
// 2. Sums over blocks of patches.
kernel void nm_tess_sum(device const Params &p [[buffer(0)]], device const uint *counts [[buffer(3)]],
                        device Count *blocks [[buffer(4)]], uint b [[thread_position_in_grid]]) {
    const uint n = p.patchCount * p.instanceCount;
    if (b * kBlock < n) blocks[b + 1] = sumOf(counts, b * kBlock, min(n, (b + 1) * kBlock));
}
static uint unitsFor(uint points, uint indices) { return points + (indices + 3) / 4; }
static bool take(device Heap &heap, uint units, uint size, thread uint &at) {
    at = atomic_fetch_add_explicit(&heap.used, units, memory_order_relaxed);
    if (at <= size && units <= size - at) return true;
    atomic_fetch_sub_explicit(&heap.used, units, memory_order_relaxed);
    return false;
}
// 3. A place for the points and indices, where every block starts, and the draw. When the heap is too full, all
//    patches are drawn with the smallest factors, and what does not fit even then is left out.
kernel void nm_tess_place(device const Params &p [[buffer(0)]], device Count *blocks [[buffer(4)]],
                          device DrawArgs &draw [[buffer(5)]], device Header &header [[buffer(6)]],
                          device Heap &heap [[buffer(7)]]) {
    const uint n = p.patchCount * p.instanceCount, blockCount = (n + kBlock - 1) / kBlock, size = (p.heapEnd - p.heapStart) / 16;
    Count sum = {0, 0};
    for (uint b = 0; b < blockCount; ++b) {
        const Count c = blocks[b + 1];
        blocks[b + 1] = sum;
        sum.points = min(sum.points + c.points, 1u << 26);  // more than any heap; a block has far fewer
        sum.indices = min(sum.indices + c.indices, 1u << 28);
    }
    const uint units = unitsFor(sum.points, sum.indices);
    atomic_fetch_add_explicit(&heap.needed, min(units, 1u << 25), memory_order_relaxed);
    uint at = 0;
    const bool fits = take(heap, units, size, at);
    if (!fits) {
        const uint eachPoints = p.quad ? 9 : 7, eachIndices = p.quad ? 24 : 18;  // a factor of two, fractional even's least
        const uint used = min(atomic_load_explicit(&heap.used, memory_order_relaxed), size);
        const uint room = min(n, (size - used) / unitsFor(eachPoints, eachIndices));
        sum = {room * eachPoints, room * eachIndices};
        if (!take(heap, unitsFor(sum.points, sum.indices), size, at)) sum = {0, 0};
        blocks[0] = {1, sum.indices / eachIndices};
    } else {
        blocks[0] = {0, 0};
    }
    // Point 0 follows the header.
    const Count base = {p.heapStart / 16 + at - p.headerAt / 16 - 1, p.heapStart / 4 + (at + sum.points) * 4};
    for (uint b = 0; b < blockCount; ++b) {
        const Count c = blocks[b + 1];
        blocks[b + 1] = {base.points + c.points, base.indices + c.indices};
    }
    draw = {sum.indices, 1, base.indices, 0, 0};
    header = {p.controlPoints, p.baseInstance, p.controlPointIndexed, p.firstControlPoint};
}
// 4. The points and triangles.
static void write(bool quad, device const Params &p, device const uchar *factors, device const uint *patchIndices,
                  device const uint *counts, device const Count *blocks, device Point *points, device uint *indices, uint i) {
    if (i >= p.patchCount * p.instanceCount) return;
    const bool reduced = blocks[0].points != 0;
    if (reduced && i >= blocks[0].indices) return;
    Writer w;
    const Patch t = patchAt(i, quad, p, factors, patchIndices, reduced, w.patch, w.instance);
    Count at;
    if (reduced) {
        const uint eachIndices = quad ? 24 : 18;
        at = blocks[1];
        at.points += i * (quad ? 9 : 7);
        at.indices += i * eachIndices;
        // Unused places are triangles without area.
        for (uint k = uint(t.indices); k < eachIndices; ++k) indices[at.indices + k] = at.points;
        if (t.culled) points[at.points] = {0, 0, w.patch, w.instance};
    } else {
        at = blocks[i / kBlock + 1];
        const Count before = sumOf(counts, i / kBlock * kBlock, i);
        at.points += before.points;
        at.indices += before.indices;
    }
    if (t.culled) return;
    w.first = at.points;
    w.point = points + at.points;
    w.index = indices + at.indices;
    w.reverse = p.counterclockwise == 0;  // Metal looks at it with v upwards
    w.write(t);
}
kernel void nm_tess_write(device const Params &p [[buffer(0)]], device const uchar *factors [[buffer(1)]],
                          device const uint *patchIndices [[buffer(2)]], device const uint *counts [[buffer(3)]],
                          device const Count *blocks [[buffer(4)]], device Point *points [[buffer(5)]],
                          device uint *indices [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    write(false, p, factors, patchIndices, counts, blocks, points, indices, i);
}
kernel void nm_tess_write_quad(device const Params &p [[buffer(0)]], device const uchar *factors [[buffer(1)]],
                               device const uint *patchIndices [[buffer(2)]], device const uint *counts [[buffer(3)]],
                               device const Count *blocks [[buffer(4)]], device Point *points [[buffer(5)]],
                               device uint *indices [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    write(true, p, factors, patchIndices, counts, blocks, points, indices, i);
}
// 0. For an indirect draw: the parameters with the draw's counts, and the sizes of the dispatches of 1 and 4, and of 2.
//    No more than `maxPatches` patches in all: instances are left out first, then patches.
kernel void nm_tess_indirect(device const Params &p [[buffer(0)]], device const uint *args [[buffer(1)]],
                             device Params &out [[buffer(2)]], device uint *dispatch [[buffer(3)]],
                             constant uint &maxPatches [[buffer(4)]]) {
    Params q = p;
    q.patchCount = min(args[0], maxPatches);
    q.instanceCount = q.patchCount == 0 ? 0 : min(args[1], maxPatches / q.patchCount);
    q.patchCount = max(q.patchCount, 1u);  // it divides
    q.patchStart = args[2];
    q.baseInstance = args[3];
    out = q;
    const uint n = q.patchCount * q.instanceCount;
    dispatch[0] = (n + 63) / 64;
    dispatch[1] = dispatch[2] = 1;
    dispatch[3] = ((n + kBlock - 1) / kBlock + 63) / 64;
    dispatch[4] = dispatch[5] = 1;
}
