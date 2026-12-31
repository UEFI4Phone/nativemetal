#include "../NMRenderBoxGate.h"
#include <assert.h>
#include <stdio.h>

int main() {
    const char *rb = "/System/Library/PrivateFrameworks/RenderBox.framework/RenderBox";
    const char *qc = "/System/Library/Frameworks/QuartzCore.framework/QuartzCore";
    for (unsigned long f = 1003; f < 2000; ++f) {
        assert(nmRenderBoxWithholdsFamily(f, rb));
        assert(!nmRenderBoxWithholdsFamily(f, qc));
        assert(!nmRenderBoxWithholdsFamily(f, nullptr));
    }
    assert(!nmRenderBoxWithholdsFamily(1002, rb));
    assert(!nmRenderBoxWithholdsFamily(2000, rb));
    assert(!nmRenderBoxWithholdsFamily(1003, "/NotRenderBox.framework/RenderBox"));
    assert(!nmRenderBoxWithholdsFamily(1003, "/RenderBox.framework.bak/RenderBox"));
    puts("PASS: RenderBox family predicate");
}
