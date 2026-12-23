cmake_minimum_required(VERSION 3.22)
project(roar_core LANGUAGES C CXX)

# Roar's platform-neutral core.
#   roar_audio  chunking, WAV, text merging, thread count, model catalog: plain C++17, no dependencies
#   roar_core   the above plus the speech engine (transcribe.cpp): everything in include/roar.h
#   roar        the same as a shared library that exports only the C ABI
# Android builds its native libraries in android-core/src/main/cpp: libroar.so, libroar_vulkan.so, and
# libroar_hexagon.so export JNI plus the roar_* C ABI; libroar_opencl.so links roar_audio hidden (JNI only).
option(ROAR_BUILD_ENGINE "Build transcribe.cpp and roar_core" ${PROJECT_IS_TOP_LEVEL})
option(ROAR_BUILD_TESTS "Build the C++ tests" ${PROJECT_IS_TOP_LEVEL})
option(ROAR_BUILD_JVM "Build the JNI bridge for this computer, for the Kotlin tests" OFF)
option(ROAR_VULKAN "Build host engine libraries with Vulkan GPU support" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(roar_audio STATIC
    src/log.cpp
    src/catalog.cpp
    src/capi_audio.cpp
    src/audio/chunker.cpp
    src/audio/merge.cpp
    src/audio/unicode.cpp
    src/audio/wav.cpp)
target_include_directories(roar_audio PUBLIC include PRIVATE src)
get_filename_component(_roar_audio_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_roar_audio_root_real "${_roar_audio_root}" REALPATH)
get_filename_component(_roar_audio_bin_real "${CMAKE_BINARY_DIR}" REALPATH)
set(_roar_audio_prefix_maps "-ffile-prefix-map=${_roar_audio_root}=roar")
if(NOT _roar_audio_root_real STREQUAL _roar_audio_root)
    list(APPEND _roar_audio_prefix_maps "-ffile-prefix-map=${_roar_audio_root_real}=roar")
endif()
list(APPEND _roar_audio_prefix_maps "-ffile-prefix-map=${CMAKE_BINARY_DIR}=.")
if(NOT _roar_audio_bin_real STREQUAL CMAKE_BINARY_DIR)
    list(APPEND _roar_audio_prefix_maps "-ffile-prefix-map=${_roar_audio_bin_real}=.")
endif()
target_compile_options(roar_audio PRIVATE -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections
    ${_roar_audio_prefix_maps}
    $<$<BOOL:${ANDROID}>:-fno-c++-static-destructors>) # see ROAR_CXX_FLAGS in cmake/transcribe.cmake
set_target_properties(roar_audio PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(ROAR_BUILD_ENGINE)
    include(cmake/host.cmake)
endif()
if(ROAR_BUILD_JVM)
    include(cmake/jvm.cmake)
endif()
if(ROAR_BUILD_TESTS)
    enable_testing()
    include(tests/audio.cmake)
    include(tests/engine.cmake)
    include(tests/hexagon.cmake)
    include(tests/hexagon-dsp.cmake)
endif()
