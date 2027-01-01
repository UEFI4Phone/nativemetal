// SPDX-License-Identifier: BSD-2-Clause-Patent
// Fixed process-local storage. Only the existing four eligible clients can
// export FRDIAG. Never identify a caller by a user-supplied process name.
namespace nm_app_report {
static std::atomic<uint64_t> peakNs{0};
struct Row {
    char name[96];
    uint64_t count;
};
struct Table {
    Row rows[96]{};
    unsigned used = 0;
    uint64_t overflow = 0;
};
static std::mutex guard;
static Table table;
static bool enabled() {
    static const bool yes = !getenv("NATIVE_METAL_DISABLE_APP_REPORT");
    return yes;
}
static void note(const char *kind, const char *what, long long code) {
    if (!enabled()) return;
    char key[96];
    snprintf(key, sizeof key, "%s:%lld:%.70s", kind, code, what ? what : "?");
    for (char *s = key; *s; s++)
        if (*s < 33 || *s > 126 || *s == '(' || *s == ')') *s = '_';
    std::lock_guard<std::mutex> hold(guard);
    for (unsigned i = 0; i < table.used; i++)
        if (!strcmp(key, table.rows[i].name)) {
            ++table.rows[i].count;
            return;
        }
    if (table.used == 96) {
        ++table.overflow;
        return;
    }
    Row &r = table.rows[table.used++];
    strlcpy(r.name, key, sizeof r.name);
    r.count = 1;
}
static BOOL answer(SEL sel, BOOL ok, long long arg = 0) {
    if (!ok) nm_frame_report::negative(sel_getName(sel));
    if (!ok) note("NO", sel_getName(sel), arg);
    return ok;
}
static void compile(uint64_t ns) {
    nm_frame_report::compiled(ns);
    uint64_t p = peakNs.load(std::memory_order_relaxed);
    while (ns > p && !peakNs.compare_exchange_weak(p, ns, std::memory_order_relaxed)) {}
}
static NSDictionary *events() {
    Table copy;
    {
        std::lock_guard<std::mutex> hold(guard);
        copy = table;
    }
    NSMutableDictionary *dict = [NSMutableDictionary dictionary];
    for (unsigned i = 0; i < copy.used; i++)
        dict[[NSString stringWithUTF8String:copy.rows[i].name]] = @(copy.rows[i].count);
    dict[@"overflow"] = @(copy.overflow);
    return [dict copy];
}
// Only on the existing asynchronous sender. Keep every fourth snapshot
// unchanged. Pages held for 250ms allow repeated fr polls to see a whole row.
static void page(NMFRDiagV1 &out, uint64_t tick) {
    if (!enabled() || tick % 4 == 0) return;
    static uint64_t last = UINT64_MAX;
    static unsigned pos = 0, chunk = 0;
    static char pageText[32];
    if (last == tick) {
        strlcpy(out.last_unres_sel, pageText, 32);
        return;
    }
    last = tick;
    static bool frames = false;
    if (nm_frame_report::board() && (frames = !frames)) {
        nm_frame_report::page(pageText);
        strlcpy(out.last_unres_sel, pageText, 32);
        return;
    }
    uint64_t values[7] = {};
#if NM_V2_HAS_AIR_CACHE
    auto &s = nm::air_lru::stats;
    values[0] = s.calls.load();
    values[1] = s.elapsedNs.load();
    values[2] = peakNs.load();
    values[3] = s.ram.load() + s.disk.load() + s.seed.load();
#endif
    NmShadowStats a{};
    const int valid = nm_pm4_a840_shadow_snapshot(&a, nullptr, 0);
    values[4] = a.gmem;
    values[5] = a.emitted - a.gmem;
    std::lock_guard<std::mutex> hold(guard);
    values[6] = table.overflow;
    if (pos >= 7 + table.used) pos = 0;
    if (pos < 7) {
        if (!valid && (pos == 4 || pos == 5))
            snprintf(pageText, 32, "42M%u:NA", pos);
        else
            snprintf(pageText, 32, "42M%u:%llu", pos, (unsigned long long)values[pos]);
        ++pos;
    } else {
        auto &r = table.rows[pos - 7];
        const char *tail = r.name + 20 * chunk;
        const bool end = strlen(tail) <= 20;
        snprintf(pageText, 32, "42E%02u%u%c:%.20s", pos - 7, chunk, end ? '!' : '+', tail);
        if (end) {
            ++pos;
            chunk = 0;
        } else
            ++chunk;
    }
    strlcpy(out.last_unres_sel, pageText, 32);
}
}  // namespace nm_app_report
#ifdef NM_V2_HOST_TEST
extern "C" void nm_test_app_report_page(char *dst, uint64_t tick) {
    NMFRDiagV1 f{};
    strlcpy(f.last_unres_sel, "original", 32);
    nm_app_report::page(f, tick);
    strlcpy(dst, f.last_unres_sel, 32);
}
#endif
