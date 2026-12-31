// Runs one thread of a shader from the text NM_AIR_FLAG_CAPTURE_NIR returns, so that tests can compare what our
// compiler made of a function with what the Mac's GPU computes. Values up to 32 bits, branches and loops; an
// operation that is not here stops the test. To add one: its name in R40M_NIR_OPS and a case in step().
// clang-format off: one operation in a line reads better.
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#define R40M_NIR_OPS(X) X(mov) X(iadd) X(isub) X(imul) X(umul24) X(imul24) X(ineg) X(iabs) X(udiv) X(umul_high) X(ishl) X(ushr) X(ishr) X(iand) X(ior) X(ixor) \
    X(inot) X(ubfe) X(ibfe) X(extract_u8) X(extract_i8) X(extract_u16) X(extract_i16) X(u2f) X(i2f) X(f2i) X(f2u) X(u2u) X(i2i) X(f2f) X(b2i) X(b2f) \
    X(fadd) X(fmul) X(ffma) X(fmad) X(fneg) X(fabs) X(fmax) X(fmin) X(fsat) X(frcp) X(ffloor) X(fround_even) X(fceil) X(bcsel) X(ine) X(ieq) X(ult) X(uge) X(ilt) X(ige) \
    X(flt) X(fge) X(fneu) X(feq) X(imin) X(imax) X(umin) X(umax) X(uadd_sat) X(usub_sat) X(ufind_msb) \
    X(ftrunc) X(imul_high) X(bit_count) X(bitfield_reverse) X(find_lsb) X(fsign) X(urol)
struct R40mNir {
    typedef std::array<uint32_t, 4> Vec;
    struct Memory {
        uint8_t *p = nullptr;
        size_t n = 0;
        Memory() {}
        Memory(NSMutableData *d) : p((uint8_t *)d.mutableBytes), n(d.length) {}
        Memory(const void *bytes, size_t size) : p((uint8_t *)bytes), n(size) {}
    };
    std::map<uint32_t, Memory> buffers;              // by [[buffer(n)]] with NM_AIR_FLAG_BINDLESS
    std::map<uint32_t, Memory> directUbos;           // constant buffers in the compiler's own slots
    std::map<std::string, Vec> sysvals;              // by intrinsic name, e.g. "load_vertex_id"
    std::map<std::string, Vec> outputs;              // by location, e.g. "VARYING_SLOT_POS"
    std::string text;
    int reciprocalError = 0;                         // frcp gives the next float below (-1) or above (1) the exact value
    uint64_t executed = 0;

    enum Op : uint8_t { Const, Undefined, VecN, Phi, Bindless, Load, Store, Atomic, Output, Sysval, Break, Continue,
#define X(n) n##_,
        R40M_NIR_OPS(X)
#undef X
    };
    struct Src { int id; char swz[4]; };
    struct Ins {
        Op op;
        uint8_t bits = 32, comps = 1, shift = 0, comp = 0, mask = 0;
        int id = -1;
        std::vector<Src> src;
        std::vector<int> from;  // of a phi: the blocks
        Vec value{};
        std::string name, line;
    };
    struct Node;
    typedef std::vector<std::unique_ptr<Node>> List;
    struct Node {
        enum { Block, If, Loop } kind;
        int id = 0;  // of a block; the condition of an if
        std::vector<Ins> ins;
        List body, other;
    };
    List root;
    std::vector<Vec> v;
    std::vector<uint32_t> handle;
    std::vector<uint8_t> size;

    static float f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
    static uint32_t u(float x) { uint32_t r; memcpy(&r, &x, 4); return r; }

    [[noreturn]] void stop(const std::string &line, const char *why) const {
        fprintf(stderr, "%s\nR40M nir: %s: %s\n", text.c_str(), why, line.c_str());
        abort();
    }
    static std::vector<Src> sources(const std::string &s) {
        std::vector<Src> out;
        for (size_t p = s.find('%'); p != std::string::npos; p = s.find('%', p + 1)) {
            char *e = nullptr;
            Src x{(int)strtol(s.c_str() + p + 1, &e, 10), {0, 1, 2, 3}};
            if (*e == '.') {
                int n = 0;
                for (++e; *e && strchr("xyzw", *e) && n < 4; ++e) x.swz[n++] = *e == 'w' ? 3 : *e - 'x';
                if (n == 1) x.swz[1] = x.swz[2] = x.swz[3] = x.swz[0];
            }
            out.push_back(x);
        }
        return out;
    }
    static uint32_t param(const std::string &s, const char *name) {
        const size_t p = s.find(std::string(name) + "=");
        return p == std::string::npos ? 0u : (uint32_t)strtoul(s.c_str() + p + strlen(name) + 1, nullptr, 0);
    }
    static uint8_t mask(const std::string &s) {
        uint8_t m = 0;
        const size_t p = s.find("wrmask=");
        if (p != std::string::npos) for (const char *c = s.c_str() + p + 7; *c && strchr("xyzw", *c); ++c) m |= 1u << (*c == 'w' ? 3 : *c - 'x');
        return m;
    }
    Ins instruction(const std::string &line) {
        static const std::unordered_map<std::string, Op> ops = {
#define X(n) {#n, n##_},
            R40M_NIR_OPS(X)
#undef X
            {"umul24_relaxed", umul24_}, {"ubitfield_extract", ubfe_}, {"ibitfield_extract", ibfe_},
            {"fmulz", fmul_}, {"ffmaz", ffma_}, {"u2f32", u2f_}, {"u2f16", u2f_}, {"i2f32", i2f_}, {"i2f16", i2f_}, {"f2i32", f2i_},
            {"f2u32", f2u_}, {"u2u32", u2u_}, {"u2u16", u2u_}, {"u2u8", u2u_}, {"i2i32", i2i_}, {"i2i16", i2i_}, {"i2i8", i2i_},
            {"f2f32", f2f_}, {"f2f16", f2f_}, {"f2f16_rtne", f2f_}, {"b2i32", b2i_}, {"b2i16", b2i_}, {"b2i8", b2i_}, {"b2f32", b2f_}, {"b2f16", b2f_},
            {"load_const", Const}, {"undefined", Undefined}, {"phi", Phi}, {"vec2", VecN}, {"vec3", VecN}, {"vec4", VecN}, {"break", Break}, {"continue", Continue}};
        Ins i;
        i.line = line;
        std::string body = line;
        const size_t eq = line.find(" = ");
        if (line[0] != '@' && eq != std::string::npos) {  // [con|div] bits[xN] %id = body, or a body alone
            const size_t pc = line.find('%');
            i.id = atoi(line.c_str() + pc + 1);
            const std::string head = line.substr(4, pc - 4);
            const int bits = atoi(head.c_str());
            const size_t x = head.find('x');
            const int comps = x == std::string::npos ? 1 : atoi(head.c_str() + x + 1);
            if (bits > 32 || comps > 4) stop(line, "size");
            i.bits = (uint8_t)bits;
            i.comps = (uint8_t)comps;
            body = line.substr(eq + 3);
        }
        const std::string op = body.substr(0, body.find(' '));
        if (op[0] == '@') {
            i.name = op.substr(1);
            const size_t open = body.find('(');
            const std::string args = open == std::string::npos ? "" : body.substr(open);
            i.src = sources(args);
            i.shift = (uint8_t)param(args, "offset_shift");
            i.mask = mask(args);
            i.comp = (uint8_t)param(args, "component");
            if (i.name == "bindless_resource_ir3") i.op = Bindless;
            else if (i.name == "load_ssbo" || i.name == "load_ubo") i.op = Load;
            else if (i.name == "store_ssbo") i.op = Store;
            else if (i.name == "ssbo_atomic") {
                i.op = Atomic;
                i.comp = args.find("atomic_op=iadd") != std::string::npos;
                if (!i.comp && args.find("atomic_op=umax") == std::string::npos) stop(line, "atomic");
            }
            else if (i.name == "store_output") {
                i.op = Output;
                i.name = args.substr(args.find("location=") + 9);
                i.name = i.name.substr(0, i.name.find_first_of(" ,)"));
            } else if (sysvals.count(i.name)) i.op = Sysval;
            else stop(line, "intrinsic");
            return i;
        }
        const auto known = ops.find(op);
        if (known == ops.end()) stop(line, "operation");
        i.op = known->second;
        i.src = i.op == Const || i.op == Undefined ? std::vector<Src>() : sources(body);
        if (i.op == Undefined) i.value = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu};
        if (i.op == Phi) {
            for (size_t p = body.find(" b"); p != std::string::npos; p = body.find(" b", p + 1)) i.from.push_back(atoi(body.c_str() + p + 2));
            if (i.from.size() != i.src.size()) stop(line, "phi");
        }
        if (i.op == Const) {
            size_t p = body.find('(');
            const size_t close = body.find(')', p);
            for (uint32_t c = 0; c < i.comps; ++c) {
                // "0x.. = value" for scalars, "0x.., 0x.. = .." for vectors, "true"/"false" for bools
                if (i.bits == 1) {
                    while (body[p + 1] == ' ') ++p;
                    i.value[c] = body.compare(p + 1, 4, "true") == 0;
                    p = body.find(',', p);
                    continue;
                }
                p = body.find("0x", p);
                if (p == std::string::npos || p > close) stop(line, "constant");
                i.value[c] = (uint32_t)strtoul(body.c_str() + p, nullptr, 16);
                p += 2;
            }
        }
        return i;
    }
    void parse(size_t &at, List &out) {  // up to the brace that closes this list
        Node *block = nullptr;
        while (at < text.size()) {
            const size_t end = std::min(text.find('\n', at), text.size());
            std::string line = text.substr(at, end - at);
            at = end + 1;
            const size_t comment = line.find("//");
            if (comment != std::string::npos) line.resize(comment);
            const size_t first = line.find_first_not_of(' ');
            if (first == std::string::npos) continue;
            line = line.substr(first, line.find_last_not_of(' ') + 1 - first);
            if (line == "}" || line == "} else {") {
                closedByElse = line != "}";
                return;
            }
            const size_t name = line.find("block b");
            if (name != std::string::npos && line.back() == ':') {
                out.push_back(std::make_unique<Node>());
                block = out.back().get();
                block->kind = Node::Block;
                block->id = atoi(line.c_str() + name + 7);
            } else if (line.rfind("if %", 0) == 0) {
                out.push_back(std::make_unique<Node>());
                Node *n = out.back().get();
                n->kind = Node::If;
                n->id = atoi(line.c_str() + 4);
                parse(at, n->body);
                if (closedByElse) parse(at, n->other);
            } else if (line.size() >= 6 && line.compare(line.size() - 6, 6, "loop {") == 0) {
                out.push_back(std::make_unique<Node>());
                Node *n = out.back().get();
                n->kind = Node::Loop;
                parse(at, n->body);
            } else {
                if (!block) stop(line, "outside a block");
                block->ins.push_back(instruction(line));
                block_max = std::max(block_max, block->ins.back().id);
            }
        }
    }
    bool closedByElse = false;
    int block_max = 0, previous = -1;

    enum Flow { Next, Broke, Continued };
    Flow walk(const List &list) {
        for (const auto &n : list) {
            Flow w = Next;
            if (n->kind == Node::Block) {
                w = block(*n);
                previous = n->id;
            } else if (n->kind == Node::If) {
                w = walk(v[(size_t)n->id][0] ? n->body : n->other);
            } else {
                while ((w = walk(n->body)) != Broke) {
                    if (executed > 200000000u) stop("", "endless loop");
                }
                w = Next;
            }
            if (w != Next) return w;
        }
        return Next;
    }
    Flow block(const Node &n) {
        std::vector<std::pair<const Ins *, Vec>> phis;  // all read before any is written
        for (const Ins &i : n.ins) {
            if (i.op != Phi) break;
            size_t k = 0;
            while (k < i.from.size() && i.from[k] != previous) ++k;
            if (k == i.from.size()) stop(i.line, "phi from another block");
            phis.push_back({&i, v[(size_t)i.src[k].id]});
        }
        for (const auto &p : phis) set(*p.first, p.second);
        for (const Ins &i : n.ins) {
            ++executed;
            if (i.op == Phi) continue;
            if (i.op == Break) return Broke;
            if (i.op == Continue) return Continued;
            Vec r{};
            step(i, r);
            if (i.id >= 0) set(i, r);
        }
        return Next;
    }
    void set(const Ins &i, const Vec &r) {
        const uint32_t ones = i.bits == 32 ? ~0u : (1u << i.bits) - 1u;
        for (int c = 0; c < 4; ++c) v[(size_t)i.id][(size_t)c] = r[(size_t)c] & ones;
        size[(size_t)i.id] = i.bits;
    }
    Memory memory(const Ins &i, size_t s) {
        const uint32_t h = handle[(size_t)i.src[s].id];
        const auto &from = h ? buffers : directUbos;
        const auto m = from.find(h ? h - 1u : v[(size_t)i.src[s].id][0]);
        if (m == from.end() || !m->second.p) stop(i.line, "no such buffer");
        return m->second;
    }
    void step(const Ins &i, Vec &r) {
        const auto val = [&](size_t s, uint32_t c) { return v[(size_t)i.src[s].id][(size_t)i.src[s].swz[c]]; };
        switch (i.op) {
            case Const: case Undefined: r = i.value; return;
            case VecN: for (uint32_t c = 0; c < i.comps; ++c) r[c] = val(c, 0); return;
            case Bindless: handle[(size_t)i.id] = val(0, 0) + 1u; return;
            case Sysval: r = sysvals[i.name]; return;
            case Load: {
                const Memory m = memory(i, 0);
                const uint64_t off = (uint64_t)val(1, 0) << i.shift, bytes = i.bits / 8u;
                for (uint32_t c = 0; c < i.comps; ++c) {
                    if (off + (c + 1) * bytes <= m.n) memcpy(&r[c], m.p + off + c * bytes, bytes);
                }
                return;
            }
            case Store: {
                const Memory m = memory(i, 1);
                const uint64_t off = (uint64_t)val(2, 0) << i.shift, bytes = size[(size_t)i.src[0].id] / 8u;
                for (uint32_t c = 0; c < 4; ++c) {
                    if ((i.mask >> c & 1u) == 0u) continue;
                    if (off + (c + 1) * bytes > m.n) stop(i.line, "store outside the buffer");
                    const uint32_t x = val(0, c);
                    memcpy(m.p + off + c * bytes, &x, bytes);
                }
                return;
            }
            case Atomic: {
                const Memory m = memory(i, 0);
                const uint64_t off = (uint64_t)val(1, 0) << i.shift;
                if (off + 4 > m.n) stop(i.line, "atomic outside the buffer");
                uint32_t *p = (uint32_t *)(m.p + off);
                r[0] = *p;
                *p = i.comp ? *p + val(2, 0) : std::max(*p, val(2, 0));
                return;
            }
            case Output:
                for (uint32_t c = 0, k = 0; c < 4; ++c) if (i.mask >> c & 1u) outputs[i.name][i.comp + c] = val(0, k++);
                return;
            default: break;
        }
        const uint32_t bits = i.bits, from = size[(size_t)i.src[0].id];
        const auto real = [&](size_t s, uint32_t x) {
            if (s >= i.src.size() || size[(size_t)i.src[s].id] != 16) return f(x);
            _Float16 h;
            const uint16_t w = (uint16_t)x;
            memcpy(&h, &w, 2);
            return (float)h;
        };
        const auto u = [&](float x) {  // a float result in the size of this operation
            if (bits != 16) return R40mNir::u(x);
            const _Float16 h = (_Float16)x;
            uint16_t w;
            memcpy(&w, &h, 2);
            return (uint32_t)w;
        };
        const auto sign = [&](uint32_t x) { return from == 16 ? (int32_t)(int16_t)x : from == 8 ? (int32_t)(int8_t)x : (int32_t)x; };
        for (uint32_t c = 0; c < i.comps; ++c) {
            const uint32_t a = val(0, c), b = i.src.size() > 1 ? val(1, c) : 0, d = i.src.size() > 2 ? val(2, c) : 0;
            const int32_t ia = sign(a), ib = sign(b);
            const float fa = real(0, a), fb = real(1, b), fd = real(2, d);
            switch (i.op) {
                case mov_: case u2u_: r[c] = a; break;
                case iadd_: r[c] = a + b; break;
                case isub_: r[c] = a - b; break;
                case imul_: r[c] = a * b; break;
                case umul24_: r[c] = (a & 0xffffffu) * (b & 0xffffffu); break;
                case imul24_: r[c] = (uint32_t)((int32_t)(a << 8) >> 8) * (uint32_t)((int32_t)(b << 8) >> 8); break;
                case ineg_: r[c] = 0u - a; break;
                case iabs_: r[c] = ia < 0 ? 0u - (uint32_t)ia : (uint32_t)ia; break;
                case udiv_: r[c] = b ? a / b : 0; break;
                case umul_high_: r[c] = (uint32_t)((uint64_t)a * b >> 32); break;
                case ishl_: r[c] = a << (b & 31); break;
                case ushr_: r[c] = a >> (b & 31); break;
                case ishr_: r[c] = (uint32_t)(ia >> (b & 31)); break;
                case iand_: r[c] = a & b; break;
                case ior_: r[c] = a | b; break;
                case ixor_: r[c] = a ^ b; break;
                case inot_: r[c] = ~a; break;
                case ubfe_: r[c] = d ? a >> (b & 31) & (d >= 32 ? ~0u : (1u << d) - 1u) : 0; break;
                case ibfe_: r[c] = d ? (uint32_t)((int32_t)(a << (32 - (b & 31) - d)) >> (32 - d)) : 0; break;
                case extract_u8_: r[c] = a >> 8 * b & 0xff; break;
                case extract_i8_: r[c] = (uint32_t)(int32_t)(int8_t)(a >> 8 * b); break;
                case extract_u16_: r[c] = a >> 16 * b & 0xffff; break;
                case extract_i16_: r[c] = (uint32_t)(int32_t)(int16_t)(a >> 16 * b); break;
                case u2f_: r[c] = u((float)a); break;
                case i2f_: r[c] = u((float)ia); break;
                case f2i_: r[c] = (uint32_t)(int32_t)fa; break;
                case f2u_: r[c] = fa > 0 ? (uint32_t)fa : 0u; break;
                case i2i_: r[c] = (uint32_t)ia; break;
                case f2f_: r[c] = u(fa); break;
                case b2i_: r[c] = a; break;
                case b2f_: r[c] = u(a ? 1.0f : 0.0f); break;
                case fadd_: r[c] = u(fa + fb); break;
                case fmul_: r[c] = u(fa * fb); break;
                case ffma_: r[c] = u(fmaf(fa, fb, fd)); break;
                case fmad_: r[c] = u(fa * fb + fd); break;
                case fneg_: r[c] = a ^ (bits == 16 ? 0x8000u : 0x80000000u); break;
                case fabs_: r[c] = a & (bits == 16 ? 0x7fffu : 0x7fffffffu); break;
                case fmax_: r[c] = u(fmaxf(fa, fb)); break;
                case fmin_: r[c] = u(fminf(fa, fb)); break;
                case fsat_: r[c] = u(fminf(fmaxf(fa, 0), 1)); break;
                case frcp_: {
                    float q = 1.0f / fa;
                    const double exact = 1.0 / (double)fa;
                    if (bits == 32 && isfinite(q) && reciprocalError < 0 && (double)q > exact) q = nextafterf(q, -INFINITY);
                    if (bits == 32 && isfinite(q) && reciprocalError > 0 && (double)q < exact) q = nextafterf(q, INFINITY);
                    r[c] = u(q);
                    break;
                }
                case ffloor_: r[c] = u(floorf(fa)); break;
                case fround_even_: r[c] = u(nearbyintf(fa)); break;
                case fceil_: r[c] = u(ceilf(fa)); break;
                case bcsel_: r[c] = a ? b : d; break;
                case ine_: r[c] = a != b; break;
                case ieq_: r[c] = a == b; break;
                case ult_: r[c] = a < b; break;
                case uge_: r[c] = a >= b; break;
                case ilt_: r[c] = ia < ib; break;
                case ige_: r[c] = ia >= ib; break;
                case flt_: r[c] = fa < fb; break;
                case fge_: r[c] = fa >= fb; break;
                case feq_: r[c] = fa == fb; break;
                case fneu_: r[c] = fa != fb; break;
                case imin_: r[c] = (uint32_t)std::min(ia, ib); break;
                case imax_: r[c] = (uint32_t)std::max(ia, ib); break;
                case umin_: r[c] = std::min(a, b); break;
                case umax_: r[c] = std::max(a, b); break;
                case uadd_sat_: r[c] = a + b < a ? ~0u : a + b; break;
                case ufind_msb_: r[c] = a ? 31u - (uint32_t)__builtin_clz(a) : ~0u; break;
                case usub_sat_: r[c] = a < b ? 0u : a - b; break;
                case ftrunc_: r[c] = u(truncf(fa)); break;
                case imul_high_: r[c] = (uint32_t)((uint64_t)((int64_t)(int32_t)a * (int32_t)b) >> 32); break;
                case bit_count_: r[c] = (uint32_t)__builtin_popcount(a); break;
                case bitfield_reverse_: r[c] = __builtin_bitreverse32(a); break;
                case find_lsb_: r[c] = a ? (uint32_t)__builtin_ctz(a) : ~0u; break;
                case fsign_: r[c] = u(fa > 0 ? 1.0f : fa < 0 ? -1.0f : 0.0f); break;
                case urol_: r[c] = __builtin_rotateleft32(a, b & 31); break;
                default: stop(i.line, "operation");
            }
        }
    }
    void run() {
        if (root.empty()) {
            size_t at = text.find("impl main {");
            assert(at != std::string::npos);
            at = text.find('\n', at) + 1;
            parse(at, root);
            v.resize((size_t)block_max + 1);
            handle.assign(v.size(), 0);
            size.assign(v.size(), 0);
        }
        previous = -1;
        executed = 0;
        (void)walk(root);
    }
};

// The NIR of `fn` with the hidden constants a pipeline gave it.
static std::string r40m_nir(NmAirCompiler *cc, NSData *lib, const char *fn, NSData *constants) {
    NmAirCompileRequest rq{};
    rq.metallib_bytes = (const uint8_t *)lib.bytes;
    rq.metallib_size = lib.length;
    rq.function_name = fn;
    rq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_NIR;
    rq.func_constants = (const NmAirFuncConstValue *)constants.bytes;
    rq.func_constant_count = (uint32_t)(constants.length / sizeof(NmAirFuncConstValue));
    NmAirCompiledShader sh{};
    const NmAirStatus st = nm_air_compile(cc, &rq, &sh);
    if (st != NM_AIR_OK) fprintf(stderr, "R40M %s: status %d %s\n", fn, st, sh.error_detail_utf8 ?: "");
    assert(st == NM_AIR_OK && sh.nir_utf8);
    const std::string t = sh.nir_utf8;
    nm_air_shader_free(&sh);
    return t;
}
