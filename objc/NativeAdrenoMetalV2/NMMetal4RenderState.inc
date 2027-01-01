// SPDX-License-Identifier: BSD-2-Clause-Patent
// Encode dynamic state in order; a setter only pays for its own payload.
- (void)setDepthStencilState:(id<MTLDepthStencilState>)s {
    nm4_require(owner && render && (!s || s.device == owner.device), @"invalid depth/stencil state");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setDepthStencilState:s]; });
}
- (void)setCullMode:(MTLCullMode)m {
    nm4_require(owner && render && m <= MTLCullModeBack, @"invalid cull mode");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setCullMode:m]; });
}
- (void)setFrontFacingWinding:(MTLWinding)w {
    nm4_require(owner && render && w <= MTLWindingCounterClockwise, @"invalid winding");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setFrontFacingWinding:w]; });
}
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c {
    nm4_require(owner && render && std::isfinite(b) && std::isfinite(s) && std::isfinite(c), @"invalid depth bias");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setDepthBias:b slopeScale:s clamp:c]; });
}
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
    nm4_require(owner && render && std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && std::isfinite(a),
                @"invalid blend color");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setBlendColorRed:r green:g blue:b alpha:a]; });
}
- (void)setStencilReferenceValue:(uint32_t)s {
    nm4_require(owner && render, @"stencil state requires render encoder");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setStencilReferenceValue:s]; });
}
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
    nm4_require(owner && render, @"stencil state requires render encoder");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setStencilFrontReferenceValue:f backReferenceValue:b]; });
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)m {
    nm4_require(owner && render && m <= MTLTriangleFillModeLines, @"invalid fill mode");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setTriangleFillMode:m]; });
}
- (void)setDepthClipMode:(MTLDepthClipMode)m {
    nm4_require(owner && render && m <= MTLDepthClipModeClamp, @"invalid clip mode");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setDepthClipMode:m]; });
}
