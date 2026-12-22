# Host (Linux) builds of the full roar core:
#   roar_core  static library (roar_audio + engine + transcribe.cpp)
#   roar       shared library exporting only roar_* C ABI symbols
include(${CMAKE_CURRENT_LIST_DIR}/transcribe.cmake)

roar_add_transcribe(roar_tc
    ARGS -DTRANSCRIBE_VULKAN=OFF
    OUT_LIBS ROAR_HOST_TC_LIBS)

add_library(roar_core STATIC
    src/engine.cpp
    src/capi_engine.cpp)
add_dependencies(roar_core roar_tc)
target_include_directories(roar_core PUBLIC include PRIVATE src ${TRANSCRIBE_SOURCE}/include)
target_compile_options(roar_core PRIVATE -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections ${ROAR_PREFIX_MAP_FLAGS})
set_target_properties(roar_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(roar_core PUBLIC roar_audio Threads::Threads PRIVATE -Wl,--start-group ${ROAR_HOST_TC_LIBS} -Wl,--end-group ${CMAKE_DL_LIBS})

# Recompile roar_audio + engine sources with ROAR_SHARED so every ROAR_API entry point has default visibility,
# while version-script and --exclude-libs hide transcribe.cpp, ggml and C++ internals.
add_library(roar SHARED
    src/log.cpp
    src/catalog.cpp
    src/capi_audio.cpp
    src/audio/chunker.cpp
    src/audio/merge.cpp
    src/audio/unicode.cpp
    src/audio/wav.cpp
    src/engine.cpp
    src/capi_engine.cpp)
add_dependencies(roar roar_tc)
target_compile_definitions(roar PUBLIC ROAR_SHARED PRIVATE ROAR_BUILD)
target_include_directories(roar PUBLIC include PRIVATE src ${TRANSCRIBE_SOURCE}/include)
target_compile_options(roar PRIVATE -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections ${ROAR_PREFIX_MAP_FLAGS})
target_link_libraries(roar PRIVATE -Wl,--start-group ${ROAR_HOST_TC_LIBS} -Wl,--end-group Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(roar PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL -Wl,--version-script=${CMAKE_CURRENT_LIST_DIR}/roar.map)
