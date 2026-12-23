# Shared CMake helpers for fetching/patching transcribe.cpp and building roar engines.
# All upstream URLs, SHA-256 hashes and runtime versions come from core/models.json.
include_guard(GLOBAL)

include(ExternalProject)
find_program(PATCH_EXECUTABLE patch REQUIRED)

get_filename_component(ROAR_CORE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(ROAR_MODELS_JSON "${ROAR_CORE_DIR}/models.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ROAR_MODELS_JSON}")

file(READ "${ROAR_MODELS_JSON}" _roar_models_json)
string(JSON ROAR_ENGINE_URL GET "${_roar_models_json}" engine url)
string(JSON ROAR_ENGINE_SHA256 GET "${_roar_models_json}" engine sha256)
string(JSON ROAR_OPENCL_HEADERS_URL GET "${_roar_models_json}" openclHeaders url)
string(JSON ROAR_OPENCL_HEADERS_SHA256 GET "${_roar_models_json}" openclHeaders sha256)
string(JSON ROAR_OPENCL_ICD_URL GET "${_roar_models_json}" openclIcdLoader url)
string(JSON ROAR_OPENCL_ICD_SHA256 GET "${_roar_models_json}" openclIcdLoader sha256)
string(JSON ROAR_VULKAN_HEADERS_URL GET "${_roar_models_json}" vulkanHeaders url)
string(JSON ROAR_VULKAN_HEADERS_SHA256 GET "${_roar_models_json}" vulkanHeaders sha256)
string(JSON ROAR_SPIRV_HEADERS_URL GET "${_roar_models_json}" spirvHeaders url)
string(JSON ROAR_SPIRV_HEADERS_SHA256 GET "${_roar_models_json}" spirvHeaders sha256)
string(JSON ROAR_LLAMA_CPP_URL GET "${_roar_models_json}" llamaCpp url)
string(JSON ROAR_LLAMA_CPP_SHA256 GET "${_roar_models_json}" llamaCpp sha256)
string(JSON ROAR_FASTRPC_URL GET "${_roar_models_json}" fastrpc url)
string(JSON ROAR_FASTRPC_SHA256 GET "${_roar_models_json}" fastrpc sha256)
unset(_roar_models_json)

# Optional local archive override (still verified against ROAR_ENGINE_SHA256 and patched).
set(ROAR_TRANSCRIBE_URL "" CACHE STRING "Override URL or local archive path for transcribe.cpp")
if(ROAR_TRANSCRIBE_URL)
    set(_roar_tc_url "${ROAR_TRANSCRIBE_URL}")
else()
    set(_roar_tc_url "${ROAR_ENGINE_URL}")
endif()

# transcribe.cpp's source, fetched and patched once; every engine target builds from it.
ExternalProject_Add(transcribe_src
    URL "${_roar_tc_url}"
    URL_HASH "SHA256=${ROAR_ENGINE_SHA256}"
    TLS_VERIFY ON
    PATCH_COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/ggml-no-debugger.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-model-families.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-opencl.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-cohere-hints.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-decoder-device.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-whisper-hexagon.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/transcribe-whisper-fallback.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/ggml-vulkan-mobile.patch
        COMMAND ${PATCH_EXECUTABLE} -p1 -N -t -F0 -i ${ROAR_CORE_DIR}/patches/ggml-vulkan-mali.patch
    CONFIGURE_COMMAND "" BUILD_COMMAND "" INSTALL_COMMAND "")
ExternalProject_Get_Property(transcribe_src SOURCE_DIR)
set(TRANSCRIBE_SOURCE "${SOURCE_DIR}")

# Only public ABI / JNI entry points are exported; unused code is dropped.
# Asserts name their source file (__FILE__): rewrite absolute source and build paths so no build-machine folders leak
# into shipped libraries (last matching -ffile-prefix-map wins, so the build dir comes after ROAR_ROOT).
get_filename_component(ROAR_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
get_filename_component(ROAR_ROOT_REAL "${ROAR_ROOT}" REALPATH)
get_filename_component(ROAR_BIN_REAL "${CMAKE_BINARY_DIR}" REALPATH)
set(ROAR_PREFIX_MAP_FLAGS "-ffile-prefix-map=${ROAR_ROOT}=roar")
if(NOT ROAR_ROOT_REAL STREQUAL ROAR_ROOT)
    list(APPEND ROAR_PREFIX_MAP_FLAGS "-ffile-prefix-map=${ROAR_ROOT_REAL}=roar")
endif()
list(APPEND ROAR_PREFIX_MAP_FLAGS "-ffile-prefix-map=${CMAKE_BINARY_DIR}=.")
if(NOT ROAR_BIN_REAL STREQUAL CMAKE_BINARY_DIR)
    list(APPEND ROAR_PREFIX_MAP_FLAGS "-ffile-prefix-map=${ROAR_BIN_REAL}=.")
endif()
string(JOIN " " _roar_prefix_map_str ${ROAR_PREFIX_MAP_FLAGS})
set(ROAR_HIDDEN_FLAGS "-fvisibility=hidden -ffunction-sections -fdata-sections ${_roar_prefix_map_str}")
unset(_roar_prefix_map_str)

# Android libraries (ours, ggml and transcribe.cpp) register no static destructors: at process exit a speech thread may
# still be running, and bionic aborts when it locks a destroyed mutex (ggml guards ggml_init with a global one).
set(ROAR_CXX_FLAGS "-fvisibility-inlines-hidden")
if(ANDROID)
    string(APPEND ROAR_CXX_FLAGS " -fno-c++-static-destructors")
endif()

# Prepares a separate transcribe.cpp tree for the Hexagon build with ggml/src/ggml-hexagon replaced by
# the pinned llama.cpp copy (minus htp/hmx-utils.h) and fetches qualcomm/fastrpc headers.
# Leaves transcribe_src (used by CPU/OpenCL/host builds) untouched and byte-identical.
function(roar_prepare_hexagon_sources)
    set(ROAR_LLAMA_CPP_LOCAL "" CACHE STRING "Override URL or archive path for llama.cpp (verified by SHA-256)")
    set(ROAR_FASTRPC_LOCAL "" CACHE STRING "Override URL or archive path for qualcomm/fastrpc (verified by SHA-256)")
    set(ROAR_GGML_HEXAGON_DIR_OVERRIDE "" CACHE PATH "Optional pre-sanitized ggml-hexagon directory (without htp/hmx-utils.h)")
    set(ROAR_FASTRPC_INC_OVERRIDE "" CACHE PATH "Optional pre-unpacked qualcomm/fastrpc inc/ directory")

    set(_hex_src_deps transcribe_src)

    if(ROAR_FASTRPC_INC_OVERRIDE)
        set(_fastrpc_inc "${ROAR_FASTRPC_INC_OVERRIDE}")
        if(NOT TARGET fastrpc_src)
            add_custom_target(fastrpc_src)
        endif()
    else()
        if(ROAR_FASTRPC_LOCAL)
            set(_fastrpc_url "${ROAR_FASTRPC_LOCAL}")
        else()
            set(_fastrpc_url "${ROAR_FASTRPC_URL}")
        endif()
        ExternalProject_Add(fastrpc_src
            URL "${_fastrpc_url}"
            URL_HASH "SHA256=${ROAR_FASTRPC_SHA256}"
            TLS_VERIFY ON
            CONFIGURE_COMMAND "" BUILD_COMMAND "" INSTALL_COMMAND "")
        ExternalProject_Get_Property(fastrpc_src SOURCE_DIR)
        set(_fastrpc_inc "${SOURCE_DIR}/inc")
    endif()

    if(ROAR_GGML_HEXAGON_DIR_OVERRIDE)
        set(_ggml_hex_in "${ROAR_GGML_HEXAGON_DIR_OVERRIDE}")
    else()
        if(ROAR_LLAMA_CPP_LOCAL)
            set(_llama_url "${ROAR_LLAMA_CPP_LOCAL}")
        else()
            set(_llama_url "${ROAR_LLAMA_CPP_URL}")
        endif()
        ExternalProject_Add(llama_cpp_hexagon
            URL "${_llama_url}"
            URL_HASH "SHA256=${ROAR_LLAMA_CPP_SHA256}"
            TLS_VERIFY ON
            DOWNLOAD_NO_EXTRACT 1
            CONFIGURE_COMMAND ${CMAKE_COMMAND}
                -DMODE=extract
                -DARCHIVE=<DOWNLOADED_FILE>
                -DOUT_DIR=<BINARY_DIR>
                -P ${ROAR_CORE_DIR}/cmake/prepare-hexagon-src.cmake
            BUILD_COMMAND "" INSTALL_COMMAND "")
        ExternalProject_Get_Property(llama_cpp_hexagon BINARY_DIR)
        set(_ggml_hex_in "${BINARY_DIR}/ggml-hexagon")
        list(APPEND _hex_src_deps llama_cpp_hexagon)
    endif()

    ExternalProject_Add(transcribe_hexagon_src
        DOWNLOAD_COMMAND ${CMAKE_COMMAND} -E true
        DEPENDS ${_hex_src_deps}
        CONFIGURE_COMMAND ${CMAKE_COMMAND}
            -DMODE=stage
            -DTRANSCRIBE_SRC=${TRANSCRIBE_SOURCE}
            -DHEXAGON_SRC=${_ggml_hex_in}
            -DOUT_DIR=<SOURCE_DIR>
            -DPATCH_EXECUTABLE=${PATCH_EXECUTABLE}
            -DHOST_PATCH=${ROAR_CORE_DIR}/patches/ggml-hexagon-host.patch
            -P ${ROAR_CORE_DIR}/cmake/prepare-hexagon-src.cmake
        BUILD_COMMAND "" INSTALL_COMMAND "")
    ExternalProject_Get_Property(transcribe_hexagon_src SOURCE_DIR)

    set(ROAR_FASTRPC_INC_DIR "${_fastrpc_inc}" PARENT_SCOPE)
    set(TRANSCRIBE_HEXAGON_SOURCE "${SOURCE_DIR}" PARENT_SCOPE)
    set(ROAR_GGML_HEXAGON_DIR "${SOURCE_DIR}/ggml/src/ggml-hexagon" PARENT_SCOPE)
endfunction()

# Fetches pinned Vulkan-Headers and SPIRV-Headers from core/models.json (never invoked when Vulkan is off).
function(roar_prepare_vulkan_deps)
    set(ROAR_VULKAN_HEADERS_LOCAL "" CACHE STRING "Override URL or archive path for Vulkan-Headers (verified by SHA-256)")
    set(ROAR_SPIRV_HEADERS_LOCAL "" CACHE STRING "Override URL or archive path for SPIRV-Headers (verified by SHA-256)")

    if(NOT TARGET vulkan_headers)
        if(ROAR_VULKAN_HEADERS_LOCAL)
            set(_vk_hdr_url "${ROAR_VULKAN_HEADERS_LOCAL}")
        else()
            set(_vk_hdr_url "${ROAR_VULKAN_HEADERS_URL}")
        endif()
        ExternalProject_Add(vulkan_headers
            URL "${_vk_hdr_url}"
            URL_HASH "SHA256=${ROAR_VULKAN_HEADERS_SHA256}"
            TLS_VERIFY ON
            CONFIGURE_COMMAND "" BUILD_COMMAND "" INSTALL_COMMAND "")
    endif()
    ExternalProject_Get_Property(vulkan_headers SOURCE_DIR)
    set(ROAR_VULKAN_INCLUDE_DIR "${SOURCE_DIR}/include" PARENT_SCOPE)

    if(NOT TARGET spirv_headers)
        if(ROAR_SPIRV_HEADERS_LOCAL)
            set(_spv_hdr_url "${ROAR_SPIRV_HEADERS_LOCAL}")
        else()
            set(_spv_hdr_url "${ROAR_SPIRV_HEADERS_URL}")
        endif()
        set(_spv_cmake_args
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DCMAKE_INSTALL_DATADIR=share
            -DCMAKE_INSTALL_INCLUDEDIR=include
            -DSPIRV_HEADERS_ENABLE_TESTS=OFF
            -DSPIRV_HEADERS_ENABLE_INSTALL=ON)
        if(ANDROID)
            list(APPEND _spv_cmake_args
                -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
                -DANDROID_ABI=${ANDROID_ABI}
                -DANDROID_PLATFORM=${ANDROID_PLATFORM}
                -DANDROID_STL=${ANDROID_STL})
        else()
            if(CMAKE_C_COMPILER)
                list(APPEND _spv_cmake_args -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
            endif()
            if(CMAKE_CXX_COMPILER)
                list(APPEND _spv_cmake_args -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
            endif()
        endif()
        if(CMAKE_MAKE_PROGRAM)
            list(APPEND _spv_cmake_args -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM})
        endif()
        ExternalProject_Add(spirv_headers
            URL "${_spv_hdr_url}"
            URL_HASH "SHA256=${ROAR_SPIRV_HEADERS_SHA256}"
            TLS_VERIFY ON
            CMAKE_ARGS ${_spv_cmake_args}
            BUILD_COMMAND ""
            INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR>
            BUILD_BYPRODUCTS <INSTALL_DIR>/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake)
    endif()
    ExternalProject_Get_Property(spirv_headers INSTALL_DIR)
    set(ROAR_SPIRV_HEADERS_DIR "${INSTALL_DIR}/share/cmake/SPIRV-Headers" PARENT_SCOPE)
endfunction()

# roar_add_transcribe(<target> [BACKEND <ggml backend>...] [FLAGS <extra C/C++ flags>]
#                     [SOURCE_DIR <dir>] [SOURCE_TARGET <target>] [EXTRA_BYPRODUCTS <files>...]
#                     [ARGS <cmake args>...] [DEPENDS <targets>...] [NINJA_ON_PATH] [OUT_LIBS <var>])
function(roar_add_transcribe TARGET_NAME)
    cmake_parse_arguments(T "NINJA_ON_PATH" "FLAGS;OUT_LIBS;SOURCE_DIR;SOURCE_TARGET" "BACKEND;ARGS;DEPENDS;EXTRA_BYPRODUCTS" ${ARGN})

    if(NOT T_SOURCE_DIR)
        set(T_SOURCE_DIR "${TRANSCRIBE_SOURCE}")
    endif()
    if(NOT T_SOURCE_TARGET)
        set(T_SOURCE_TARGET transcribe_src)
    endif()

    set(build_cmd "")
    if(T_NINJA_ON_PATH AND CMAKE_MAKE_PROGRAM)
        # a nested CMake build (ggml's host tools, e.g. vulkan-shaders-gen) looks for Ninja on the PATH
        get_filename_component(ninja_dir "${CMAKE_MAKE_PROGRAM}" DIRECTORY)
        if(CMAKE_HOST_WIN32)
            set(_path_sep ";")
        else()
            set(_path_sep ":")
        endif()
        set(build_cmd BUILD_COMMAND ${CMAKE_COMMAND} -E env "PATH=${ninja_dir}${_path_sep}$ENV{PATH}" ${CMAKE_COMMAND} --build <BINARY_DIR>)
    endif()

    set(byproducts
        <BINARY_DIR>/src/libtranscribe.a
        <BINARY_DIR>/ggml/src/libggml.a
        <BINARY_DIR>/ggml/src/libggml-cpu.a
        <BINARY_DIR>/ggml/src/libggml-base.a)
    foreach(be IN LISTS T_BACKEND)
        list(APPEND byproducts <BINARY_DIR>/ggml/src/${be}/lib${be}.a)
    endforeach()
    if(T_EXTRA_BYPRODUCTS)
        list(APPEND byproducts ${T_EXTRA_BYPRODUCTS})
    endif()

    set(platform_args "")
    if(ANDROID)
        list(APPEND platform_args
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
            -DANDROID_ABI=${ANDROID_ABI}
            -DANDROID_PLATFORM=${ANDROID_PLATFORM}
            -DANDROID_STL=${ANDROID_STL}
            -DGGML_NATIVE=OFF)
        if(DEFINED ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES AND NOT "${ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES}" STREQUAL "")
            list(APPEND platform_args -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=${ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES})
        endif()
    else()
        list(APPEND platform_args
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DGGML_NATIVE=ON)
    endif()
    if(CMAKE_MAKE_PROGRAM)
        list(APPEND platform_args -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM})
    endif()

    set(c_flags "${ROAR_HIDDEN_FLAGS}")
    set(cxx_flags "${ROAR_HIDDEN_FLAGS} ${ROAR_CXX_FLAGS}")
    if(MSVC)
        set(c_flags "")
        set(cxx_flags "")
    endif()
    if(T_FLAGS)
        set(c_flags "${c_flags} ${T_FLAGS}")
        set(cxx_flags "${cxx_flags} ${T_FLAGS}")
    endif()

    ExternalProject_Add(${TARGET_NAME}
        SOURCE_DIR ${T_SOURCE_DIR}
        DOWNLOAD_COMMAND ${CMAKE_COMMAND} -E true
        DEPENDS ${T_SOURCE_TARGET} ${T_DEPENDS}
        CMAKE_ARGS
            ${platform_args}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            "-DCMAKE_C_FLAGS=${c_flags}"
            "-DCMAKE_CXX_FLAGS=${cxx_flags}"
            -DTRANSCRIBE_BUILD_TESTS=OFF
            -DTRANSCRIBE_BUILD_EXAMPLES=OFF
            -DTRANSCRIBE_BUILD_TOOLS=OFF
            -DTRANSCRIBE_METAL=OFF
            -DTRANSCRIBE_USE_SYSTEM_BLAS=OFF
            -DTRANSCRIBE_USE_OPENMP=OFF
            -DTRANSCRIBE_BUILD_SHARED=OFF
            -DTRANSCRIBE_GGML_BACKEND_DL=OFF
            -DTRANSCRIBE_INSTALL=OFF
            -DGGML_OPENMP=OFF
            ${T_ARGS}
        ${build_cmd}
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS ${byproducts})

    ExternalProject_Get_Property(${TARGET_NAME} BINARY_DIR)
    set(libs
        ${BINARY_DIR}/src/libtranscribe.a
        ${BINARY_DIR}/ggml/src/libggml.a
        ${BINARY_DIR}/ggml/src/libggml-cpu.a
        ${BINARY_DIR}/ggml/src/libggml-base.a)
    foreach(be IN LISTS T_BACKEND)
        list(APPEND libs ${BINARY_DIR}/ggml/src/${be}/lib${be}.a)
    endforeach()
    if(T_OUT_LIBS)
        set(${T_OUT_LIBS} "${libs}" PARENT_SCOPE)
    endif()
endfunction()

# roar_engine(<library> <JNI class> CPU <GGML_CPU_ARM_ARCH> [BACKEND <ggml backend library>...] [ARGS <cmake args>...]
#             [SOURCE_DIR <dir>] [SOURCE_TARGET <target>] [EXTRA_BYPRODUCTS <files>...]
#             [SOURCES <extra sources>...] [LINK <libraries>...] [LINK_OPTIONS <linker flags>...]
#             [DEPENDS <targets>...] [FLAGS <extra C/C++ flags>] [NINJA_ON_PATH] [EXPORT_C_API])
# Builds transcribe.cpp with those options and links it with roar's core and JNI bridge into lib<library>.so,
# whose JNI functions belong to dev.azaeldrm.roar.<JNI class>. With EXPORT_C_API, the library also compiles the
# roar_* C ABI sources with ROAR_SHARED/ROAR_BUILD and exports every ROAR_API function declared in core/include/roar.h.
function(roar_engine NAME CLASS)
    cmake_parse_arguments(E "NINJA_ON_PATH;EXPORT_C_API" "CPU;FLAGS;SOURCE_DIR;SOURCE_TARGET" "BACKEND;ARGS;SOURCES;LINK;LINK_OPTIONS;DEPENDS;EXTRA_BYPRODUCTS" ${ARGN})
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(cpu -DGGML_CPU_ARM_ARCH=${E_CPU})
    else()
        set(cpu ${CPU_ARGS})
    endif()

    set(tc_args "")
    if(E_SOURCE_DIR)
        list(APPEND tc_args SOURCE_DIR ${E_SOURCE_DIR})
    endif()
    if(E_SOURCE_TARGET)
        list(APPEND tc_args SOURCE_TARGET ${E_SOURCE_TARGET})
    endif()
    if(E_BACKEND)
        list(APPEND tc_args BACKEND ${E_BACKEND})
    endif()
    if(E_EXTRA_BYPRODUCTS)
        list(APPEND tc_args EXTRA_BYPRODUCTS ${E_EXTRA_BYPRODUCTS})
    endif()
    if(E_FLAGS)
        list(APPEND tc_args FLAGS ${E_FLAGS})
    endif()
    if(E_NINJA_ON_PATH)
        list(APPEND tc_args NINJA_ON_PATH)
    endif()
    if(E_DEPENDS)
        list(APPEND tc_args DEPENDS ${E_DEPENDS})
    endif()

    roar_add_transcribe(${NAME}_tc ${tc_args} ARGS ${cpu} ${E_ARGS} OUT_LIBS libs)

    if(E_SOURCE_DIR)
        set(tc_include "${E_SOURCE_DIR}/include")
    else()
        set(tc_include "${TRANSCRIBE_SOURCE}/include")
    endif()

    if(E_EXPORT_C_API)
        set(_engine_sources
            engine_jni.cpp
            ${E_SOURCES}
            ${ROAR_CORE_DIR}/src/log.cpp
            ${ROAR_CORE_DIR}/src/catalog.cpp
            ${ROAR_CORE_DIR}/src/capi_audio.cpp
            ${ROAR_CORE_DIR}/src/audio/chunker.cpp
            ${ROAR_CORE_DIR}/src/audio/merge.cpp
            ${ROAR_CORE_DIR}/src/audio/unicode.cpp
            ${ROAR_CORE_DIR}/src/audio/wav.cpp
            ${ROAR_CORE_DIR}/src/engine.cpp
            ${ROAR_CORE_DIR}/src/capi_engine.cpp)
        set(_audio_link "")
    else()
        set(_engine_sources
            engine_jni.cpp
            ${E_SOURCES}
            ${ROAR_CORE_DIR}/src/engine.cpp
            ${ROAR_CORE_DIR}/src/capi_engine.cpp)
        set(_audio_link roar_audio)
    endif()

    add_library(${NAME} SHARED ${_engine_sources})
    add_dependencies(${NAME} ${NAME}_tc)
    target_compile_features(${NAME} PRIVATE cxx_std_17)
    target_compile_options(${NAME} PRIVATE -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -fno-c++-static-destructors -ffunction-sections -fdata-sections ${ROAR_PREFIX_MAP_FLAGS})
    target_compile_definitions(${NAME} PRIVATE ROAR_JNI_CLASS=${CLASS})
    if(E_EXPORT_C_API)
        target_compile_definitions(${NAME} PRIVATE ROAR_SHARED ROAR_BUILD)
    endif()
    target_include_directories(${NAME} PRIVATE
        ${ROAR_CORE_DIR}/include
        ${ROAR_CORE_DIR}/src
        ${tc_include})
    target_link_libraries(${NAME} PRIVATE ${_audio_link} -Wl,--start-group ${libs} -Wl,--end-group ${E_LINK} android log)
    target_link_options(${NAME} PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL ${E_LINK_OPTIONS})
    if(E_EXPORT_C_API)
        # Bind internal calls to this library's own roar_* symbols so two C-ABI libraries in one process never mix.
        target_link_options(${NAME} PRIVATE -Wl,-Bsymbolic)
    endif()
    # Verify the library does not import process/dlopen calls and exports only JNI entry points (plus every roar_*
    # C ABI function declared in core/include/roar.h when EXPORT_C_API is enabled).
    set(_check_imports_args -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:${NAME}>)
    if(E_EXPORT_C_API)
        list(APPEND _check_imports_args -DALLOW_ROAR_C_API=ON -DROAR_HEADER=${ROAR_CORE_DIR}/include/roar.h)
    endif()
    add_custom_command(TARGET ${NAME} POST_BUILD VERBATIM
        COMMAND ${CMAKE_COMMAND} ${_check_imports_args} -P ${ROAR_CORE_DIR}/cmake/check-imports.cmake)
endfunction()
