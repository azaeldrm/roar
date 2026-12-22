# Host PC unit tests for the zero-SDK Hexagon DSP runtime, dcache range
# coalescer/splitter, and FastRPC htp_iface stub<->skel marshalling.
# Included from core/CMakeLists.txt when ROAR_BUILD_TESTS is ON.

set(_roar_core_dir "${CMAKE_CURRENT_LIST_DIR}/..")

# 1. DSP compiler/libc/libm runtime helpers (rt.c)
add_executable(test_hexagon_dsp_rt "${_roar_core_dir}/hexagon/dsp/test_rt.c")
target_include_directories(test_hexagon_dsp_rt PRIVATE "${_roar_core_dir}/hexagon/dsp")
target_compile_options(test_hexagon_dsp_rt PRIVATE -Wall -Wextra)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hexagon_dsp_rt PRIVATE m)
endif()
add_test(NAME test_hexagon_dsp_rt COMMAND test_hexagon_dsp_rt)

# 2. Range-based dcache coalescing & HVX work-split (roar-dcache.c)
add_executable(test_hexagon_dsp_dcache
    "${_roar_core_dir}/hexagon/dsp/test_dcache.c"
    "${_roar_core_dir}/hexagon/htp/roar-dcache.c")
target_include_directories(test_hexagon_dsp_dcache PRIVATE "${_roar_core_dir}/hexagon/htp")
target_compile_options(test_hexagon_dsp_dcache PRIVATE -Wall -Wextra)
add_test(NAME test_hexagon_dsp_dcache COMMAND test_hexagon_dsp_dcache)

# 2b. Exhaustive 65536-input FP16 GELU_ERF LUT test (roar-gelu-lut.c)
add_executable(test_hexagon_dsp_gelu_lut
    "${_roar_core_dir}/hexagon/dsp/test_gelu_lut.c"
    "${_roar_core_dir}/hexagon/htp/roar-gelu-lut.c")
target_include_directories(test_hexagon_dsp_gelu_lut PRIVATE "${_roar_core_dir}/hexagon/htp")
target_compile_options(test_hexagon_dsp_gelu_lut PRIVATE -Wall -Wextra -ffp-contract=off)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hexagon_dsp_gelu_lut PRIVATE m)
endif()
add_test(NAME test_hexagon_dsp_gelu_lut COMMAND test_hexagon_dsp_gelu_lut)

# 2c. 4-row quad no-mask softmax host C mirror test (roar-fa-softmax-ref.h)
add_executable(test_hexagon_dsp_fa_softmax
    "${_roar_core_dir}/hexagon/dsp/test_fa_softmax.c")
target_include_directories(test_hexagon_dsp_fa_softmax PRIVATE "${_roar_core_dir}/hexagon/htp")
target_compile_options(test_hexagon_dsp_fa_softmax PRIVATE -Wall -Wextra -ffp-contract=off)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_hexagon_dsp_fa_softmax PRIVATE m)
endif()
add_test(NAME test_hexagon_dsp_fa_softmax COMMAND test_hexagon_dsp_fa_softmax)

# 3. FastRPC htp_iface stub<->skel loopback (all 9 methods + malformed packets)
if(DEFINED ROAR_FASTRPC_INC_DIR AND EXISTS "${ROAR_FASTRPC_INC_DIR}/remote.h")
    set(_roar_iface_test_inc "${ROAR_FASTRPC_INC_DIR}")
elseif(DEFINED FASTRPC_INC AND EXISTS "${FASTRPC_INC}/remote.h")
    set(_roar_iface_test_inc "${FASTRPC_INC}")
else()
    set(_roar_iface_test_inc "${_roar_core_dir}/hexagon/iface/test_inc")
endif()

add_executable(test_hexagon_iface_loopback
    "${_roar_core_dir}/hexagon/iface/test_iface_loopback.c"
    "${_roar_core_dir}/hexagon/iface/htp_iface_stub.c"
    "${_roar_core_dir}/hexagon/iface/htp_iface_skel.c")
target_include_directories(test_hexagon_iface_loopback PRIVATE
    "${_roar_core_dir}/hexagon/iface"
    "${_roar_iface_test_inc}")
target_compile_definitions(test_hexagon_iface_loopback PRIVATE HTP_IFACE_IMPL_PREFIX=mock_)
target_compile_options(test_hexagon_iface_loopback PRIVATE -Wall -Wextra)
add_test(NAME test_hexagon_iface_loopback COMMAND test_hexagon_iface_loopback)
