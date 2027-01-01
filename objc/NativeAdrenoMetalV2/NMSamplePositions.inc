// SPDX-License-Identifier: BSD-2-Clause-Patent
- (void)_applyPattern:(NMSamplePattern)pattern {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    if (pattern.count == _activePattern.count && pattern.xy == _activePattern.xy) return;
    if (_pendingIndexedDrawCount && ![self _flushPendingIndexedDraws]) return;
    int32_t rc = nm_v2_batch_set_sample_positions(_cmdBuf->_batch, pattern.count, pattern.xy);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"recording sample positions failed"];
        return;
    }
    _activePattern = pattern;
}
- (void)setSamplePositions:(const MTLSamplePosition *)positions count:(NSUInteger)count {
    if (_ended) return;
    NMSamplePattern pattern{};
    if (!nm_sample_pattern(positions, count, _patternSamples, pattern)) { nm_default_samples(pattern); }
    [self _applyPattern:pattern];
}
