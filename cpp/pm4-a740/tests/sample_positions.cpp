// SPDX-License-Identifier: BSD-2-Clause-Patent
#define main pm4_regression_suite
#include "pm4_a740_test.cpp"
#undef main

static void run_pattern(unsigned n, bool tiled, bool invalid) {
    constexpr uint64_t gen = 1;
    constexpr uint32_t width = 2048, height = 1536;
    const uint32_t pitch = width * 4 * n;
    std::vector<NmResourceDescriptor> res = {
        make_res(1, NM_RES_TEXTURE_2D, 0x155000000ULL, pitch * height, gen, NM_FMT_BGRA8_UNORM, width, height, pitch,
                 NM_LAYOUT_LINEAR),
    };
    res.push_back(make_res(2, NM_RES_SHADER_BINARY, 0x165000000ULL, 4096, gen));
    res.push_back(make_res(3, NM_RES_SHADER_BINARY, 0x165100000ULL, 4096, gen));
    NmRenderPipelinePayload pso{};
    pso.vs_va = res[1].gpu_addr.va;
    pso.fs_va = res[2].gpu_addr.va;
    pso.vs_constlen_vec4s = pso.fs_constlen_vec4s = 4;
    pso.vs_instrlen = pso.fs_instrlen = 2;
    pso.vs_full_regs = pso.fs_full_regs = 2;
    pso.vpc_stride = 4;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xfc;
    pso.sample_count = n;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 15;
    NmRenderPassBeginPayload rp{};
    rp.render_width = width;
    rp.render_height = height;
    rp.color_count = 1;
    rp.render_mode = tiled ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM;
    auto &color = rp.colors[0];
    rp.sample_count = color.sample_count = n;
    color.va = res[0].gpu_addr.va;
    color.stride_bytes = pitch;
    color.size_bytes = pitch * height;
    color.width = width;
    color.height = height;
    color.pixel_format = NM_FMT_BGRA8_UNORM;
    color.layout = NM_LAYOUT_LINEAR;
    color.store_action = NM_STORE_ACTION_STORE;
    const uint32_t packed = n == 2 ? 0x5d21u : 0xe6b35d21u;
    std::vector<uint8_t> data(sizeof rp);
    memcpy(data.data(), &rp, sizeof rp);
    data.resize(sizeof rp + sizeof pso);
    memcpy(data.data() + sizeof rp, &pso, sizeof pso);
    std::vector<NmCommandRecord> cmds(7);
    for (auto &c : cmds) {
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
    }
    cmds[0].opcode = NM_CMD_BEGIN_PASS;
    cmds[0].inline_args[0] = cmds[0].inline_args[1] = 1;
    cmds[0].resource_count = 1;
    cmds[0].payload_bytes = sizeof rp;
    cmds[1].opcode = cmds[4].opcode = NM_CMD_SET_SAMPLE_POSITIONS;
    cmds[1].inline_args[0] = invalid ? 6 - n : n;
    cmds[1].inline_args[1] = packed;
    cmds[2].opcode = NM_CMD_BIND_RENDER_PIPELINE;
    cmds[2].payload_offset = sizeof rp;
    cmds[2].payload_bytes = sizeof pso;
    cmds[2].resource_start = 1;
    cmds[2].resource_count = 2;
    cmds[3].opcode = NM_CMD_DRAW_PRIMITIVES;
    cmds[3].inline_args[0] = NM_PRIM_TRIANGLE_LIST;
    cmds[3].inline_args[1] = 3ULL << 32;
    cmds[3].inline_args[2] = 1;
    cmds[5] = cmds[3];
    cmds[6].opcode = NM_CMD_END_PASS;
    cmds[6].inline_args[0] = 1;
    const auto blob = build_batch(gen, cmds, res, {}, {}, data);
    nm::pm4::IbLimits limits{};
    limits.chip_id = 0x44050a01;
    limits.max_dwords_per_ib = 65536;
    nm::pm4::SegmentedBatch batch{};
    const auto result = nm::pm4::emit_command_batch(blob.data(), blob.size(), gen, limits, batch);
    printf("%ux %s invalid=%d result=%d words=%zu\n", n, tiled ? "GMEM" : "SYSMEM", invalid, result,
           batch.words.size());
    if (invalid) {
        assert(result == NM_EMIT_ERR_INVALID_ARGUMENT);
        return;
    }
    assert(result == NM_EMIT_OK);
    unsigned patterns = 0, resets = 0, draws = 0, tiles = 0;
    const auto &w = batch.words;
    for (size_t i = 0; i < w.size();) {
        const auto h = w[i], type = h >> 28, size = h & (type == 4 ? 127 : 16383);
        assert((type == 4 || type == 7) && i + size < w.size());
        if (type == 7 && ((h >> 16) & 127) == CP_CONTEXT_REG_BUNCH && w[i + 1] == 0x8237) {
            assert(w[i + 3] == 0x8804 && w[i + 2] == w[i + 4]);
            if (w[i + 2] == 2) {
                assert(size == 12 && w[i + 5] == 0x8238 && w[i + 6] == packed && w[i + 7] == 0x8239 && !w[i + 8] &&
                       w[i + 9] == 0x8805 && w[i + 10] == packed && w[i + 11] == 0x8806 && !w[i + 12]);
                ++patterns;
            } else {
                assert(size == 4 && !w[i + 2]);
                ++resets;
            }
        }
        if (type == 7 && ((h >> 16) & 127) == CP_SET_MARKER && w[i + 1] == (RM6_BIN_RENDER_START | 0x80u)) ++tiles;
        if (type == 7 && ((h >> 16) & 127) == CP_DRAW_INDX_OFFSET) {
            assert(patterns == draws / 2 + 1 && resets == (draws + 1) / 2);
            ++draws;
        }
        i += size + 1;
    }
    printf("patterns=%u resets=%u draws=%u\n", patterns, resets, draws);
    printf("tiles=%u\n", tiles);
    assert(tiled ? tiles > 1 : tiles == 0);
    assert(draws == patterns * 2);
    assert(patterns > 0 && patterns == resets);
}
int main() {
    setbuf(stdout, nullptr);
    for (unsigned n : {2u, 4u})
        for (bool g : {false, true})
            for (bool invalid : {false, true}) run_pattern(n, g, invalid);
}
