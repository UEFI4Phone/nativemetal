// SPDX-License-Identifier: BSD-2-Clause-Patent
// Key the selected AIR entry and reachable helpers, not all the siblings
// in an archive. No change to NMAC v16 or to the ordinary key byte stream.
// Cache *local* facts only. External call names (including unresolved ones)
// are replayed against the current archive. Never retain input pointers.
struct AirFacts {
    unsigned mask = 0;
    bool childFragment = false;
    std::vector<std::string> calls;
};
static unsigned scan_module(const uint8_t *bytes, size_t len, const std::string &name, bool fragment, bool arc,
                            AirFacts &facts) {
    using namespace nm::air;
    AirModule m;
    std::string error;
    if (!parse_air_bitcode(bytes, len, m, error)) return 0;
    const AirFunction *entry = nullptr;
    for (auto &f : m.functions)
        if (!f.is_declaration && f.name == name) {
            entry = &f;
            break;
        }
    if (!entry || !arc || fragment) {
        if (parse_air_metadata(m, error))
            for (auto &e : m.entries) {
                if (e.func_name != name && m.entries.size() != 1) continue;
                entry = m.lookup_function(e.func_val_id);
                fragment |= e.stage == AirStage::Fragment;
                if (fragment)
                    for (auto &arg : e.inputs) switch (arg.kind) {
                            case AirArgKind::ThreadsPerSimdgroup:
                            case AirArgKind::ThreadIndexInSimdgroup:
                            case AirArgKind::SimdgroupIndexInThreadgroup:
                            case AirArgKind::SimdgroupsPerThreadgroup: return 4;
                            default: break;
                        }
                break;
            }
    }
    if (!entry) return 0;
    auto kind = [&](uint32_t id) {
        if (id < m.types.size() && m.types[id].kind == TypeKind::Vector) id = m.types[id].elem_type;
        return id < m.types.size() ? m.types[id].kind : TypeKind::Void;
    };
    std::vector<const AirFunction *> queue{entry};
    unsigned mask = 0;
    for (size_t i = 0; i < queue.size(); i++) {
        std::vector<uint32_t> halves;
        for (auto &bb : queue[i]->blocks)
            for (auto &op : bb.insts) {
                if (op.kind == InstKind::Cast && (op.opcode == 5 || op.opcode == 6) &&
                    kind(op.type_id) == TypeKind::Half)
                    halves.push_back(op.value_id);
                // Metal emits AIR convert calls as well as LLVM SI/UIToFP.
                if (op.kind == InstKind::Call && kind(op.type_id) == TypeKind::Half) {
                    auto c = m.lookup_function(op.callee_val_id);
                    if (c && c->name.rfind("air.convert.", 0) == 0 &&
                        (c->name.find(".s.") != std::string::npos || c->name.find(".u.") != std::string::npos))
                        halves.push_back(op.value_id);
                }
            }
        for (auto &bb : queue[i]->blocks)
            for (auto &op : bb.insts) {
                if (op.kind == InstKind::Cast && op.opcode == 8 && kind(op.type_id) == TypeKind::Float &&
                    !op.operands.empty() && std::find(halves.begin(), halves.end(), op.operands[0]) != halves.end())
                    mask |= 2;
                if (op.kind != InstKind::Call) continue;
                auto f = m.lookup_function(op.callee_val_id);
                if (!f) continue;
                if (!f->is_declaration) {
                    if (std::find(queue.begin(), queue.end(), f) == queue.end()) queue.push_back(f);
                    continue;
                }
                auto is = [&](const char *s) { return f->name.rfind(s, 0) == 0; };
                if (is("air.round.") || is("air.fast_round.")) mask |= 1;
                if (fragment && (is("air.simd_") || is("air.get_simdgroup") || is("air.get_thread_index_in_simdgroup")))
                    mask |= 4;
                if (is("air.simd_vote_")) mask |= 8;
                if (is("air.simdgroup_matrix_8x8_multiply")) mask |= 16;
                if (arc && !is("air.") && !is("llvm.")) {
                    facts.childFragment = fragment;
                    facts.calls.push_back(f->name);
                }
            }
    }
    return mask;
}

static unsigned air_key_mask(const uint8_t *bytes, size_t len, const std::string &name, bool fragment,
                             const nm::air::MtlbArchive *arc = nullptr, unsigned depth = 0,
                             const uint8_t *known = nullptr) {
    if (!bytes || !len || depth > 8) return 0;
    struct Key {
        std::array<uint8_t, 32> digest;
        std::string entry;
        bool fragment, archive;
        bool operator==(const Key &o) const {
            return digest == o.digest && fragment == o.fragment && archive == o.archive && entry == o.entry;
        }
    };
    struct Entry {
        Key key;
        AirFacts facts;
    };
    struct Bucket {
        std::mutex mu;
        std::shared_ptr<const Entry> slots[4];
        unsigned victim = 0;
    };
    static Bucket cache[1024];
    Key key{{}, name, fragment, arc != nullptr};
    if (known)
        std::memcpy(key.digest.data(), known, 32);
    else
        nm::air::sha256_bytes(bytes, len, key.digest.data());
    auto &bucket = cache[(key.digest[0] * 256u + key.digest[1]) % 1024];
    std::shared_ptr<const Entry> e;
    {
        std::lock_guard<std::mutex> guard(bucket.mu);
        for (auto &s : bucket.slots)
            if (s && s->key == key) {
                e = s;
                break;
            }
    }
    if (!e) {
        auto item = std::make_shared<Entry>();
        item->key = std::move(key);
        auto &f = item->facts;
        f.mask = scan_module(bytes, len, name, fragment, arc != nullptr, f);
        e = item;
        if (name.size() <= 512 && f.calls.capacity() <= 16 &&
            std::all_of(f.calls.begin(), f.calls.end(), [](const std::string &s) { return s.size() <= 128; })) {
            std::lock_guard<std::mutex> guard(bucket.mu);
            bucket.slots[bucket.victim++ % 4] = e;
        }
    }
    unsigned mask = e->facts.mask;
    if (arc)
        for (const auto &call : e->facts.calls) {
            auto s = arc->find_function(call);
            if (s && s->bitcode_ptr != bytes)
                mask |= air_key_mask(s->bitcode_ptr, s->bitcode_size, s->name, e->facts.childFragment, arc, depth + 1);
        }
    return mask;
}
