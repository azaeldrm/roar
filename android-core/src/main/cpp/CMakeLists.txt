cmake_minimum_required(VERSION 3.22)
project(roar LANGUAGES C CXX)

# Android native libraries built over core/:
#   libroar.so          engine_jni.cpp (SpeechCpu) + core_jni.cpp (Core) + core (exports JNI + roar_* C ABI)
#   libroar_vulkan.so   engine_jni.cpp (SpeechVulkan) + core + ggml-vulkan (arm64 only, exports JNI + roar_* C ABI)
#   libroar_opencl.so   engine_jni.cpp (SpeechOpencl) + core + ggml-opencl (arm64 only, exports JNI only)
#   libroar_hexagon.so  engine_jni.cpp (SpeechHexagon) + core + ggml-vulkan + ggml-hexagon (arm64, default ON, exports JNI + roar_* C ABI)
# Every upstream URL and SHA-256 hash is read from core/models.json by core/cmake/transcribe.cmake.
get_filename_component(ROAR_CORE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../core" ABSOLUTE)
include("${ROAR_CORE_DIR}/cmake/transcribe.cmake")

# Build roar_audio from core/ without host engine or tests.
add_subdirectory("${ROAR_CORE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/roar_core")

# The CPU features ggml compiles for. arm64: dotprod and fp16 arithmetic (modern Android phones).
# x86_64 (emulator): Android's own baseline, SSE4.2, nothing newer.
set(ROAR_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "GGML_CPU_ARM_ARCH for arm64-v8a")
option(ROAR_HEXAGON "Build libroar_hexagon.so and the Hexagon DSP library (arm64-v8a only)" ON)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(CPU_ARGS -DGGML_CPU_ARM_ARCH=${ROAR_ARM_ARCH})
elseif(ANDROID_ABI STREQUAL "x86_64")
    set(CPU_ARGS -DTRANSCRIBE_X86_CONSERVATIVE=ON -DGGML_SSE42=ON)
else()
    message(FATAL_ERROR "roar builds for arm64-v8a and x86_64 only, not ${ANDROID_ABI}")
endif()

# Dictation on the CPU (Libraries.kt: SpeechCpu), Core audio helpers (Core.kt), and the roar.h C ABI.
roar_engine(roar SpeechCpu CPU ${ROAR_ARM_ARCH}
    EXPORT_C_API
    SOURCES core_jni.cpp
    ARGS -DTRANSCRIBE_VULKAN=OFF)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    # ─── Dictation on the GPU: Vulkan (libroar_vulkan.so, arm64) ───
    # Uses the NDK's bundled shader-tools glslc and sysroot libvulkan.so with pinned Vulkan-Headers + SPIRV-Headers.
    roar_prepare_vulkan_deps()

    set(_roar_ndk_root "${ANDROID_NDK}")
    if(NOT _roar_ndk_root AND CMAKE_TOOLCHAIN_FILE)
        get_filename_component(_roar_tc_dir "${CMAKE_TOOLCHAIN_FILE}" DIRECTORY)
        get_filename_component(_roar_ndk_root "${_roar_tc_dir}/../.." ABSOLUTE)
    endif()
    set(ROAR_ANDROID_GLSLC "")
    if(_roar_ndk_root AND ANDROID_HOST_TAG)
        set(_cand "${_roar_ndk_root}/shader-tools/${ANDROID_HOST_TAG}/glslc${CMAKE_HOST_EXECUTABLE_SUFFIX}")
        if(EXISTS "${_cand}")
            set(ROAR_ANDROID_GLSLC "${_cand}")
        endif()
    endif()
    if(NOT ROAR_ANDROID_GLSLC AND _roar_ndk_root)
        file(GLOB _glslc_cands "${_roar_ndk_root}/shader-tools/*/glslc${CMAKE_HOST_EXECUTABLE_SUFFIX}")
        if(_glslc_cands)
            list(GET _glslc_cands 0 ROAR_ANDROID_GLSLC)
        endif()
    endif()
    if(NOT ROAR_ANDROID_GLSLC)
        message(FATAL_ERROR "roar: could not find NDK glslc under '${_roar_ndk_root}/shader-tools'")
    endif()

    find_library(ROAR_ANDROID_VULKAN_LIB NAMES vulkan REQUIRED)

    roar_engine(roar_vulkan SpeechVulkan CPU ${ROAR_ARM_ARCH}
        EXPORT_C_API
        NINJA_ON_PATH
        BACKEND ggml-vulkan
        DEPENDS vulkan_headers spirv_headers
        ARGS -DTRANSCRIBE_VULKAN=ON
            -DVulkan_GLSLC_EXECUTABLE=${ROAR_ANDROID_GLSLC}
            -DVulkan_INCLUDE_DIR=${ROAR_VULKAN_INCLUDE_DIR}
            -DVulkan_LIBRARY=${ROAR_ANDROID_VULKAN_LIB}
            -DSPIRV-Headers_DIR=${ROAR_SPIRV_HEADERS_DIR}
        # Pass bare 'vulkan' (-lvulkan), not a file path, so Android Gradle never packages libvulkan.so.
        LINK vulkan)
    target_compile_definitions(roar_vulkan PRIVATE ROAR_JNI_VULKAN=1)

    # ─── Dictation on the GPU: OpenCL (libroar_opencl.so, arm64) ───
    set(ROAR_OPENCL_HEADERS_LOCAL "" CACHE STRING "Override URL or archive path for OpenCL-Headers (verified by SHA-256)")
    set(ROAR_OPENCL_ICD_LOCAL "" CACHE STRING "Override URL or archive path for OpenCL-ICD-Loader (verified by SHA-256)")
    if(ROAR_OPENCL_HEADERS_LOCAL)
        set(_cl_hdr_url "${ROAR_OPENCL_HEADERS_LOCAL}")
    else()
        set(_cl_hdr_url "${ROAR_OPENCL_HEADERS_URL}")
    endif()
    if(ROAR_OPENCL_ICD_LOCAL)
        set(_cl_icd_url "${ROAR_OPENCL_ICD_LOCAL}")
    else()
        set(_cl_icd_url "${ROAR_OPENCL_ICD_URL}")
    endif()

    set(_cl_icd_args
        -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
        -DANDROID_ABI=${ANDROID_ABI}
        -DANDROID_PLATFORM=${ANDROID_PLATFORM}
        -DANDROID_STL=${ANDROID_STL}
        -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
        -DCMAKE_BUILD_TYPE=Release
        -DBUILD_TESTING=OFF
        -DENABLE_OPENCL_LAYERINFO=OFF)
    if(DEFINED ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES AND NOT "${ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES}" STREQUAL "")
        list(APPEND _cl_icd_args -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=${ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES})
    endif()

    ExternalProject_Add(opencl_headers
        URL "${_cl_hdr_url}"
        URL_HASH "SHA256=${ROAR_OPENCL_HEADERS_SHA256}"
        TLS_VERIFY ON
        CONFIGURE_COMMAND "" BUILD_COMMAND "" INSTALL_COMMAND "")
    ExternalProject_Get_Property(opencl_headers SOURCE_DIR)
    set(OPENCL_HEADERS ${SOURCE_DIR})

    ExternalProject_Add(opencl_icd_loader
        URL "${_cl_icd_url}"
        URL_HASH "SHA256=${ROAR_OPENCL_ICD_SHA256}"
        TLS_VERIFY ON
        DEPENDS opencl_headers
        CMAKE_ARGS ${_cl_icd_args} -DOPENCL_ICD_LOADER_HEADERS_DIR=${OPENCL_HEADERS}
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS <BINARY_DIR>/libOpenCL.so)
    ExternalProject_Get_Property(opencl_icd_loader BINARY_DIR)
    set(OPENCL_STUB ${BINARY_DIR}/libOpenCL.so)
    set(OPENCL_STUB_DIR ${BINARY_DIR})

    roar_engine(roar_opencl SpeechOpencl CPU ${ROAR_ARM_ARCH} BACKEND ggml-opencl
        DEPENDS opencl_headers opencl_icd_loader
        ARGS -DTRANSCRIBE_VULKAN=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON
            # Qualcomm's prebuilt kernels are only published for Windows, and looking for them imports dlopen
            -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
            -DOpenCL_INCLUDE_DIR=${OPENCL_HEADERS} -DOpenCL_LIBRARY=${OPENCL_STUB}
        # a linker flag, not a library: Android Gradle packages every shared library a target links by path, and a packaged
        # libOpenCL.so would stand in for the phone's own
        LINK_OPTIONS -L${OPENCL_STUB_DIR} -lOpenCL)
    target_compile_definitions(roar_opencl PRIVATE ROAR_JNI_GPU=1)

    # ─── Dictation on Hexagon HTP + Vulkan + CPU (libroar_hexagon.so + libggml-htp-v75.so, arm64) ───
    # Enabled by default on arm64-v8a; opt out with -DROAR_HEXAGON=OFF (Gradle: -ProarHexagon=false).
    # libggml-htp-v75.so is written to ROAR_HEXAGON_DSP_OUT_DIR (never TARGET_FILE_DIR / jniLibs) so Gradle
    # packages it under assets/dsp/libggml-htp-v75.so instead of jniLibs.
    set(ROAR_HEXAGON_LLVM "" CACHE PATH "Path to upstream Hexagon LLVM toolchain root (containing bin/clang) or bin directory")
    set(ROAR_HEXAGON_IFACE_DIR "" CACHE PATH "Optional override for core/hexagon/iface")
    set(ROAR_HEXAGON_DSP_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/hexagon-dsp" CACHE PATH "Output directory for libggml-htp-v75.so (packaged as asset, not jniLibs)")
    if(ROAR_HEXAGON)
        set(_roar_hex_llvm_bin "")
        if(ROAR_HEXAGON_LLVM)
            if(EXISTS "${ROAR_HEXAGON_LLVM}/bin/clang")
                set(_roar_hex_llvm_bin "${ROAR_HEXAGON_LLVM}/bin")
            elseif(EXISTS "${ROAR_HEXAGON_LLVM}/clang")
                set(_roar_hex_llvm_bin "${ROAR_HEXAGON_LLVM}")
            endif()
        endif()

        set(_roar_hex_clang_ok FALSE)
        if(_roar_hex_llvm_bin
           AND EXISTS "${_roar_hex_llvm_bin}/clang"
           AND EXISTS "${_roar_hex_llvm_bin}/ld.lld"
           AND EXISTS "${_roar_hex_llvm_bin}/llvm-mc")
            execute_process(
                COMMAND "${_roar_hex_llvm_bin}/clang" -print-resource-dir
                OUTPUT_VARIABLE _roar_hex_res_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _roar_hex_res_rc
                ERROR_QUIET)
            if(_roar_hex_res_rc EQUAL 0 AND EXISTS "${_roar_hex_res_dir}/include")
                set(_roar_hex_clang_ok TRUE)
            endif()
        endif()

        if(NOT _roar_hex_clang_ok)
            get_filename_component(_roar_repo_root "${ROAR_CORE_DIR}/.." ABSOLUTE)
            message(FATAL_ERROR
                "roar: ROAR_HEXAGON=ON requires a usable upstream Hexagon LLVM toolchain (clang, ld.lld, llvm-mc), "
                "but none was found at ROAR_HEXAGON_LLVM='${ROAR_HEXAGON_LLVM}'. "
                "Build it with: ${_roar_repo_root}/scripts/build-hexagon-toolchain.sh "
                "(or opt out with -DROAR_HEXAGON=OFF / -ProarHexagon=false).")
        endif()

        roar_prepare_hexagon_sources()

        if(ROAR_HEXAGON_IFACE_DIR)
            set(_roar_hex_iface_dir "${ROAR_HEXAGON_IFACE_DIR}")
        else()
            set(_roar_hex_iface_dir "${ROAR_CORE_DIR}/hexagon/iface")
        endif()

        roar_engine(roar_hexagon SpeechHexagon CPU ${ROAR_ARM_ARCH}
            EXPORT_C_API
            NINJA_ON_PATH
            SOURCE_DIR "${TRANSCRIBE_HEXAGON_SOURCE}"
            SOURCE_TARGET transcribe_hexagon_src
            BACKEND ggml-vulkan ggml-hexagon
            DEPENDS vulkan_headers spirv_headers fastrpc_src
            EXTRA_BYPRODUCTS "<BINARY_DIR>/ggml/src/ggml-hexagon/cdsprpc-stub/libcdsprpc.so"
            ARGS -DTRANSCRIBE_VULKAN=ON
                -DVulkan_GLSLC_EXECUTABLE=${ROAR_ANDROID_GLSLC}
                -DVulkan_INCLUDE_DIR=${ROAR_VULKAN_INCLUDE_DIR}
                -DVulkan_LIBRARY=${ROAR_ANDROID_VULKAN_LIB}
                -DSPIRV-Headers_DIR=${ROAR_SPIRV_HEADERS_DIR}
                -DGGML_HEXAGON=ON
                -DROAR_HEXAGON_HOST_DIR=${ROAR_CORE_DIR}/hexagon/host
                -DROAR_HEXAGON_IFACE_DIR=${_roar_hex_iface_dir}
                -DROAR_FASTRPC_INC_DIR=${ROAR_FASTRPC_INC_DIR}
            LINK vulkan)
        ExternalProject_Get_Property(roar_hexagon_tc BINARY_DIR)
        target_link_options(roar_hexagon PRIVATE -L${BINARY_DIR}/ggml/src/ggml-hexagon/cdsprpc-stub -lcdsprpc)
        target_compile_definitions(roar_hexagon PRIVATE ROAR_JNI_HEXAGON=1 ROAR_HAS_HEXAGON=1)

        # Build the DSP skeleton (libggml-htp-v75.so) through core/hexagon/dsp's standalone CMake project.
        set(_dsp_cmake_args
            -DCMAKE_BUILD_TYPE=Release
            -DROAR_HEXAGON_LLVM=${_roar_hex_llvm_bin}
            -DGGML_HEXAGON_DIR=${TRANSCRIBE_HEXAGON_SOURCE}
            -DFASTRPC_INC=${ROAR_FASTRPC_INC_DIR})
        if(CMAKE_MAKE_PROGRAM)
            list(APPEND _dsp_cmake_args -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM})
        endif()
        ExternalProject_Add(roar_hexagon_dsp
            SOURCE_DIR "${ROAR_CORE_DIR}/hexagon/dsp"
            DEPENDS transcribe_hexagon_src fastrpc_src
            CMAKE_ARGS ${_dsp_cmake_args}
            BUILD_ALWAYS TRUE
            INSTALL_COMMAND ""
            BUILD_BYPRODUCTS <BINARY_DIR>/libggml-htp-v75.so)
        ExternalProject_Get_Property(roar_hexagon_dsp BINARY_DIR)
        ExternalProject_Add_Step(roar_hexagon_dsp copy_dsp
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ROAR_HEXAGON_DSP_OUT_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${BINARY_DIR}/libggml-htp-v75.so"
                "${ROAR_HEXAGON_DSP_OUT_DIR}/libggml-htp-v75.so"
            DEPENDEES build
            DEPENDERS install
            ALWAYS TRUE)
        add_dependencies(roar_hexagon roar_hexagon_dsp)
    endif()
endif()
