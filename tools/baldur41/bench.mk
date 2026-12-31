# Incremental host build of objc-run (no AIR compiler) and objc-run-air (with it). make -f dev.mk -j4 air
# Workspace folder that holds r41/, UniXNU/ and mesa-host/
B ?= $(error set B to the workspace folder)
R := $(B)/r41
N := $(R)/NativeMetal
O := $(R)/tmp/benchobj
MS := $(B)/UniXNU/.cache/mesa-work
MB := $(B)/mesa-host
SDK := $(shell xcrun --sdk macosx --show-sdk-path)
P := $(N)/cpp/pm4-a740
J := $(N)/objc/NativeAdrenoMetalV2
A := $(N)/cpp/air-to-nir
CXX := xcrun clang++
CF := -std=c++20 -O2 -g -isysroot $(SDK) -Wall -Wextra -Wno-missing-field-initializers -Werror -Wno-unused-function -DNM_V2_HOST_TEST=1 -DNM_V2_TEST_IPAD_CAPS=1 -I$(N)/schema/include -I$(P)/include -I$(P)/third_party/mesa-registers/generated -I$(J) -MMD
OF := -fobjc-arc -Wno-deprecated-declarations
MF := -std=c++20 -O2 -g -isysroot $(SDK)  -Wall -Wextra -DHAVE_FUNC_ATTRIBUTE_PACKED=1 -DNM_AIR_HAS_MESA=1 -DNDEBUG -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 -DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1 -I$(A)/include -I$(A)/src $(foreach s,include src src/compiler src/compiler/nir src/freedreno src/freedreno/common src/freedreno/ir3,-isystem $(MS)/$(s)) $(foreach s,src src/compiler src/compiler/nir src/freedreno/ir3 src/freedreno/isa,-isystem $(MB)/$(s)) -MMD
PM4 := ib_writer emitter sysmem_3d gmem_a740 ubwc_a740 descriptors_a740
AIR := mtlb_parser bitcode_reader air_metadata air_to_nir ir3_pipeline air_to_nir_cabi air_cache
ML := $(addprefix $(MB)/src/,freedreno/ir3/libfreedreno_ir3.a freedreno/isa/libir3encode.a freedreno/isa/libir3decode.a freedreno/common/libfreedreno_common.a compiler/nir/libnir.a compiler/isaspec/libisaspec.a compiler/libcompiler.a util/libmesa_util.a c11/impl/libmesa_util_c11.a util/libmesa_util_simd.a util/blake3/libblake3.a)
FFI := $(R)/tmp/benchcargo/release/libnative_metal_v2_ffi.a
LF := -isysroot $(SDK) -F$(SDK)/System/Library/PrivateFrameworks -framework Foundation -framework Metal -framework IOSurface -framework IOKit -framework OSLog -Wl,-weak_framework,IOGPU
air: $(R)/objc-run-air
noair: $(R)/objc-run
$(FFI): $(shell find $(N)/rust $(N)/schema/rust -name '*.rs' -o -name Cargo.toml)
	cd $(N) && RUSTUP_TOOLCHAIN=1.98.0 CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=$(R)/tmp/benchcargo TMPDIR=$(R)/tmp cargo build --release --locked --offline -j3 -p native-metal-v2-ffi --features host-mock
$(O)/pm4_%.o: $(P)/src/%.cpp
	$(CXX) $(CF) -c $< -o $@
$(O)/air_%.o: $(A)/src/%.cpp
	$(CXX) $(MF) -c $< -o $@
$(O)/drv_air.o: $(J)/NativeAdrenoMetalV2.mm
	$(CXX) $(CF) $(OF) -I$(A)/include -c $< -o $@
$(O)/tst_air.o: $(J)/tests/nmv2_objc_runtime_test.mm
	$(CXX) $(CF) $(OF) -I$(A)/include -c $< -o $@
$(O)/drv.o: $(J)/NativeAdrenoMetalV2.mm
	$(CXX) $(CF) $(OF) -DNM_V2_NO_AIR_COMPILER=1 -c $< -o $@
$(O)/tst.o: $(J)/tests/nmv2_objc_runtime_test.mm
	$(CXX) $(CF) $(OF) -DNM_V2_NO_AIR_COMPILER=1 -c $< -o $@
$(R)/objc-run-air: $(PM4:%=$(O)/pm4_%.o) $(AIR:%=$(O)/air_%.o) $(O)/drv_air.o $(O)/tst_air.o $(FFI)
	$(CXX) $(filter %.o,$^) $(FFI) $(ML) -lz -L/opt/homebrew/lib -lzstd $(LF) -o $@
$(R)/objc-run: $(PM4:%=$(O)/pm4_%.o) $(O)/drv.o $(O)/tst.o $(FFI)
	$(CXX) $(filter %.o,$^) $(FFI) $(LF) -o $@
# Stand-alone scratch probe: make -f dev.mk probe SRC=/path/x.mm
probe: $(PM4:%=$(O)/pm4_%.o) $(AIR:%=$(O)/air_%.o) $(O)/drv_air.o $(FFI)
	$(CXX) $(CF) $(OF) -I$(A)/include -c $(SRC) -o $(O)/probe.o
	$(CXX) $(filter %.o,$^) $(O)/probe.o $(FFI) $(ML) -lz -L/opt/homebrew/lib -lzstd $(LF) -o $(O)/probe
-include $(wildcard $(O)/*.d)
