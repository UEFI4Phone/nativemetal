// SPDX-License-Identifier: BSD-2-Clause-Patent
extern "C" void nm_test_app_report_page(char *, uint64_t);
static void test_baldur_app_report(id<MTLDevice> dev) {
    assert(![dev supportsFamily:MTLGPUFamilyApple7]);
    assert(![dev supportsVertexAmplificationCount:3]);
    id q = [dev newCommandQueue];
    assert(q);
    SEL report = sel_registerName("nmAppReport");
    assert([dev respondsToSelector:report]);
    NSDictionary *d = ((NSDictionary * (*)(id, SEL)) objc_msgSend)(dev, report);
    assert([d[@"NO:1007:supportsFamily:"] unsignedIntValue] > 0);
    assert([d[@"NO:3:supportsVertexAmplificationCount:"] unsignedIntValue] > 0);
    char buf[32];
    bool saw = false;
    for (unsigned i = 0; i < 512; ++i) {
        nm_test_app_report_page(buf, i);
        if (i % 4 == 0)
            assert(!strcmp(buf, "original"));
        else
            assert(!strncmp(buf, "42", 2) && strlen(buf) < 32);
        if (strstr(buf, "NO:1007")) saw = true;
    }
    assert(saw);
    auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < 100000; ++i) nm_test_app_report_page(buf, i / 30);
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / 100000.;
    fprintf(stderr, "report page overhead %.1f ns/publish (mock 120Hz)\n", ns);
}
