// SPDX-License-Identifier: BSD-2-Clause-Patent
// Uses local schema/PM4 fixture builders; the tablet and GPU aren't involved here.
#define main nm_pm4_existing_test_main
#include "pm4_a740_test.cpp"
#undef main
#include "pm4_a740/BaldurPassShadow.h"

namespace {
struct Shape {
    uint32_t w = 512, h = 512, draws = 4, vertices = 6, instances = 3, samples = 1;
    uint16_t load = NM_LOAD_ACTION_LOAD, store = NM_STORE_ACTION_STORE;
    bool depth = false, fb = false, scissor = false, ubwc = false, gmem = false, uav = false;
    uint32_t primitive = NM_PRIM_TRIANGLE_LIST;
};
std::vector<uint8_t> scene(const Shape &s, bool bad = false) {
    constexpr uint64_t gen = 42;
    std::vector<NmResourceDescriptor> slots{
        make_res(1, NM_RES_SHADER_BINARY, 0x210000000ull, 4096, gen),
        make_res(2, NM_RES_SHADER_BINARY, 0x220000000ull, 4096, gen)};
    NmRenderPassBeginPayload rp{};
    rp.render_width = s.w;
    rp.render_height = s.h;
    rp.sample_count = s.samples;
    rp.color_count = 1;
    rp.has_depth_stencil = s.depth;
    rp.render_mode = s.gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM;
    auto resource = [&](NmRenderPassAttachmentDesc &a, bool depth) {
        a.va = depth ? 0x240000000ull : 0x230000000ull;
        a.width = s.w;
        a.height = s.h;
        a.pixel_format = depth ? NM_FMT_DEPTH32_FLOAT : NM_FMT_BGRA8_UNORM;
        if (s.ubwc && !depth) {
            NmA740Ubwc4Layout u{};
            assert(nm_a740_compute_ubwc4_layout(s.w,s.h,a.pixel_format,s.samples,1,1,&u)==NM_EMIT_OK);
            a.stride_bytes = u.pixel_pitch;
            a.size_bytes = u.total_bo_bytes;
            a.layout = NM_LAYOUT_UBWC_4;
        } else if (s.samples > 1 || depth) {
            NmA740Tiled63Layout t{};
            assert(nm_a740_compute_tiled63_layout(s.w,s.h,a.pixel_format,s.samples,1,&t)==NM_EMIT_OK);
            a.stride_bytes = t.pixel_pitch;
            a.size_bytes = t.total_bo_bytes;
            a.layout = NM_LAYOUT_TILED_6_3;
        } else {
            a.layout = NM_LAYOUT_LINEAR;
            a.stride_bytes = ((s.w+15u)&~15u)*4u;
            a.size_bytes = uint64_t(a.stride_bytes) * ((s.h+3u)&~3u);
        }
        a.load_action = s.load;
        a.store_action = s.store;
        slots.push_back(make_res(slots.size()+1,NM_RES_TEXTURE_2D,a.va,a.size_bytes,gen,
                                 a.pixel_format,s.w,s.h,a.stride_bytes,a.layout));
    };
    resource(rp.colors[0],false);
    if (s.depth) resource(rp.depth_stencil,true);
    std::vector<NmCommandRecord> cmds;
    std::vector<uint8_t> payload;
    auto add = [&](uint16_t op, const void *p=nullptr, size_t len=0) -> NmCommandRecord& {
        NmCommandRecord r{};
        r.opcode = op;
        r.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        r.pass_id = 1;
        if (len) {
            while (payload.size()%8) payload.push_back(0);
            r.payload_offset = uint32_t(payload.size());
            r.payload_bytes = uint32_t(len);
            const auto *bytes = static_cast<const uint8_t *>(p);
            payload.insert(payload.end(), bytes, bytes+len);
        }
        cmds.push_back(r);
        return cmds.back();
    };
    auto &begin = add(NM_CMD_BEGIN_PASS, &rp, sizeof(rp));
    begin.resource_start = 2;
    begin.resource_count = uint32_t(slots.size()-2);
    begin.inline_args[0] = begin.inline_args[1] = 1;
    if (s.uav) begin.inline_args[2] = NM_BEGIN_PASS_FLAG_HAS_UAV_WRITES;
    NmRenderPipelinePayload o{};
    o.vs_va = slots[0].gpu_addr.va;
    o.fs_va = slots[1].gpu_addr.va;
    o.vs_constlen_vec4s = o.fs_constlen_vec4s = 4;
    o.vs_instrlen = o.fs_instrlen = 2;
    o.vs_full_regs = o.fs_full_regs = 2;
    o.vpc_stride = 4;
    o.psize_loc = 255;
    o.vs_out_count = 1;
    o.ps_ij_persp_pixel_regid = 0xfcu;
    o.sample_count = s.samples;
    o.mrt0_format = NM_FMT_BGRA8_UNORM;
    o.color_write_mask = 15;
    if (s.fb) o.fs_flags |= 1u<<8;
    add(NM_CMD_BIND_RENDER_PIPELINE,&o,sizeof(o)).resource_count = 2;
    if (s.scissor) {
        NmViewportScissorPayload v{};
        v.width = float(s.w); v.height = float(s.h); v.zfar = 1;
        v.viewport_count = 1;
        v.scissor_x = 1; v.scissor_y = 2; v.scissor_w = 63; v.scissor_h = 70;
        add(NM_CMD_SET_VIEWPORT_SCISSOR, &v, sizeof(v));
    }
    for (uint32_t i = 0; i < s.draws; ++i) {
        auto &d = add(NM_CMD_DRAW_PRIMITIVES);
        d.inline_args[0] = s.primitive;
        d.inline_args[1] = uint64_t(s.vertices) << 32;
        d.inline_args[2] = s.instances;
    }
    add(NM_CMD_END_PASS).inline_args[0] = 1;
    if (bad) add(NM_CMD_BEGIN_PASS).inline_args[0] = 2;
    return build_batch(gen,cmds,slots,{},{},payload);
}
void emit(const Shape &s, bool bad = false, uint32_t chip=0x44050a01u) {
    auto bytes = scene(s, bad);
    nm::pm4::IbLimits lim{};
    lim.chip_id = chip;
    lim.enable_gmem_ib2 = true;
    lim.prefer_gmem_1x = s.gmem;
    nm::pm4::SegmentedBatch out;
    const auto rc = nm::pm4::emit_command_batch(bytes.data(),bytes.size(),42,lim,out);
    assert((rc==NM_EMIT_OK)==!bad);
}
NmShadowStats counts() {
    NmShadowStats s{};
    assert(nm_pm4_a840_shadow_snapshot(&s,nullptr,0) && !s.copied);
    return s;
}
NmShadowPass latest() {
    NmShadowStats s{};
    NmShadowPass row{};
    assert(nm_pm4_a840_shadow_snapshot(&s,&row,1) && s.copied==1);
    return row;
}
NmShadowPass check(const Shape &s, uint8_t hint, uint8_t reason) {
    auto before = counts();
    emit(s);
    auto after = counts();
    assert(after.emitted==before.emitted+1 && after.hints[hint]==before.hints[hint]+1);
    auto row=latest();
    assert(row.width==s.w && row.height==s.h && row.draws==s.draws);
    assert(row.hint==hint && row.reason==reason);
    return row;
}
void timed(const Shape &s, uint64_t delta, bool truncate) {
    nm_pm4_a740_profile_arm(0x300000000ULL, 64);
    emit(s);
    NmPm4PassProfileEntry rows[16]{};
    uint32_t count=0, start=0, end=0;
    assert(nm_pm4_a740_profile_take(rows,16,&count,&start,&end)==1 && count<=64);
    assert(rows[0].kind==2 && rows[0].ts_start_slot < rows[0].ts_end_slot && rows[0].ts_end_slot<count);
    uint64_t ticks[64]{};
    ticks[rows[0].ts_start_slot]=100;
    ticks[rows[0].ts_end_slot]=100+delta;
    nm_pm4_a840_shadow_completed(ticks,truncate?rows[0].ts_end_slot:count);
    nm_pm4_a840_shadow_completed(ticks,count); // Never double-count late callbacks.
}
}
int main(int argc, char **argv) {
    assert(!nm_pm4_a840_shadow_snapshot(nullptr,nullptr,0));
    NmShadowStats out{};
    assert(!nm_pm4_a840_shadow_snapshot(&out,nullptr,2));
    Shape s;
    if (argc==2) {
        if (std::strcmp(argv[1],"off")==0) {
            emit(s);
            assert(!counts().emitted);
        } else {
            auto r=check(s,NM_SH_KEEP,NM_SH_FIXED_CLIENT);
            assert(r.route==nm::pm4::NM_A840_ROUTE_DIRECT);
        }
        std::puts("PASS: shadow gate");
        return 0;
    }
    emit(s,false,NM_ADRENO740_CHIP_ID);
    emit(s,true);
    assert(!counts().emitted);
    auto r=check(s,NM_SH_DIRECT,NM_SH_SMALL);
    assert(r.triangles==24 && r.linear==1 && r.colors==1 && r.load==1 && r.store==1);
    assert(r.logical_bytes==512ull*512*4*2 && r.prior_ns==0 && r.gpu_ns==0);
    s.uav=true;
    check(s,NM_SH_KEEP,NM_SH_ORDERING);
    s.uav=false;
    s.draws=5;
    check(s,NM_SH_KEEP,NM_SH_NO_PREFERENCE);
    s.fb=true;
    assert(check(s,NM_SH_KEEP,NM_SH_FEEDBACK).fb_mask==1);
    s=Shape{};s.w=1024;s.h=1024;s.draws=1;s.instances=1;
    assert(check(s,NM_SH_DIRECT,NM_SH_POST_CANDIDATE).triangles==2);
    ++s.vertices;s.primitive=NM_PRIM_TRIANGLE_STRIP;
    assert(check(s,NM_SH_KEEP,NM_SH_NO_PREFERENCE).triangles==5);
    s.scissor=true;
    r=check(s,NM_SH_GMEM_CLIPPED,NM_SH_PARTIAL_UI);
    assert((r.flags&NM_SH_KNOWN_BOX) && r.x0==1 && r.y0==2 && r.x1==64 && r.y1==72);
    s.load=NM_LOAD_ACTION_CLEAR;
    check(s,NM_SH_KEEP,NM_SH_PARTIAL_UI);
    s=Shape{};s.w=1024;s.h=768;s.depth=true;s.draws=32;
    r=check(s,NM_SH_GMEM_LRZ,NM_SH_DEPTH_SCENE);
    assert(r.min_tiles==1);
    s.w=2432;s.h=1520;
    r=check(s,NM_SH_GMEM_VSC_LRZ,NM_SH_DEPTH_SCENE);
    assert(r.min_tiles==2);
    assert(r.active==257 && r.tiled==256 && r.triangles==192);
    assert(!(r.flags&NM_SH_VSC) && (r.flags&NM_SH_NO_VSC_BUFFER));
    s=Shape{};s.ubwc=true;
    assert(check(s,NM_SH_DIRECT,NM_SH_COMPRESSED).ubwc==1);
    s=Shape{};s.load=NM_LOAD_ACTION_CLEAR;s.store=NM_STORE_ACTION_DONT_CARE;
    assert(check(s,NM_SH_GMEM,NM_SH_TRANSIENT).transient==1);
    s=Shape{};s.samples=4;s.load=NM_LOAD_ACTION_CLEAR;
    r=check(s,NM_SH_GMEM,NM_SH_TILED_ONLY);
    assert(r.samples==4 && r.clear==1 && r.logical_bytes==512ull*512*4*4);
    s=Shape{};s.gmem=true;
    r=check(s,NM_SH_DIRECT,NM_SH_SMALL);
    assert(r.actual==NM_RENDER_MODE_GMEM && r.tiles==1 && r.active_tiles==1);
    s=Shape{};
    timed(s,19200,true);
    timed(s,0,false);
    assert(!counts().timed && !latest().gpu_ns);
    timed(s,19200,false);
    assert(counts().timed==1 && latest().gpu_ns==1000000);
    timed(s,38400,false);
    assert(counts().timed==2 && latest().gpu_ns==2000000 && latest().prior_ns==1000000);
    emit(s);
    assert(latest().prior_ns==1250000 && !latest().gpu_ns);
    ++s.instances;
    emit(s);
    assert(!latest().prior_ns);
    for (unsigned i=0;i<NM_SHADOW_ROWS+7;++i) {
        s.instances=i+1;
        emit(s);
    }
    NmShadowPass ring[NM_SHADOW_ROWS]{};
    assert(nm_pm4_a840_shadow_snapshot(&out,ring,NM_SHADOW_ROWS));
    assert(out.copied==NM_SHADOW_ROWS && out.overwritten==out.emitted-out.copied);
    for (unsigned i=0;i<out.copied;++i) assert(ring[i].triangles==uint64_t(8+i)*8);
    std::puts("PASS: shadow decisions, fixed/invalid batches, direct and GMEM, timing and ring eviction");
}
