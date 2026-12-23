# Host (Linux / Windows) builds of the full roar core:
#   roar_core  static library (roar_audio + engine + transcribe.cpp)
#   roar       shared library exporting only roar_* C ABI symbols
include(${CMAKE_CURRENT_LIST_DIR}/transcribe.cmake)

set(_roar_host_tc_args -DTRANSCRIBE_VULKAN=OFF)
set(_roar_host_tc_extra "")
set(_roar_host_vk_libs "")

if(ROAR_VULKAN)
    roar_prepare_vulkan_deps()

    # Locate glslc: explicit cache override, system PATH / VULKAN_SDK, then Android NDK shader-tools.
    set(_roar_glslc "")
    if(Vulkan_GLSLC_EXECUTABLE AND EXISTS "${Vulkan_GLSLC_EXECUTABLE}")
        set(_roar_glslc "${Vulkan_GLSLC_EXECUTABLE}")
    else()
        find_program(_roar_sys_glslc NAMES glslc
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
        if(_roar_sys_glslc)
            set(_roar_glslc "${_roar_sys_glslc}")
        endif()
    endif()

    if(NOT _roar_glslc)
        if(CMAKE_HOST_WIN32)
            set(_roar_host_tag "windows-x86_64")
        elseif(CMAKE_HOST_APPLE)
            set(_roar_host_tag "darwin-x86_64")
        else()
            set(_roar_host_tag "linux-x86_64")
        endif()

        set(_roar_ndk_candidates "")
        foreach(_env_var IN ITEMS ANDROID_NDK ANDROID_NDK_HOME ANDROID_NDK_ROOT)
            if(DEFINED ENV{${_env_var}} AND EXISTS "$ENV{${_env_var}}")
                list(APPEND _roar_ndk_candidates "$ENV{${_env_var}}")
            endif()
        endforeach()
        set(_roar_sdk_roots "")
        foreach(_env_var IN ITEMS ANDROID_HOME ANDROID_SDK_ROOT)
            if(DEFINED ENV{${_env_var}} AND EXISTS "$ENV{${_env_var}}/ndk")
                list(APPEND _roar_sdk_roots "$ENV{${_env_var}}")
            endif()
        endforeach()
        if(CMAKE_HOST_WIN32 AND DEFINED ENV{LOCALAPPDATA} AND EXISTS "$ENV{LOCALAPPDATA}/Android/Sdk/ndk")
            list(APPEND _roar_sdk_roots "$ENV{LOCALAPPDATA}/Android/Sdk")
        elseif(DEFINED ENV{HOME} AND EXISTS "$ENV{HOME}/Android/Sdk/ndk")
            list(APPEND _roar_sdk_roots "$ENV{HOME}/Android/Sdk")
        endif()
        foreach(_sdk IN LISTS _roar_sdk_roots)
            file(GLOB _ndk_dirs LIST_DIRECTORIES true "${_sdk}/ndk/*")
            list(SORT _ndk_dirs ORDER DESCENDING)
            list(APPEND _roar_ndk_candidates ${_ndk_dirs})
        endforeach()

        foreach(_ndk IN LISTS _roar_ndk_candidates)
            set(_cand "${_ndk}/shader-tools/${_roar_host_tag}/glslc${CMAKE_HOST_EXECUTABLE_SUFFIX}")
            if(EXISTS "${_cand}")
                set(_roar_glslc "${_cand}")
                break()
            endif()
        endforeach()
    endif()

    if(NOT _roar_glslc)
        message(FATAL_ERROR
            "roar: ROAR_VULKAN=ON requires glslc (on PATH, in VULKAN_SDK, or in an Android NDK under ANDROID_NDK*/ANDROID_HOME).")
    endif()

    # Locate the system Vulkan loader (accepting libvulkan.so.1 when no -dev symlink is installed).
    if(Vulkan_LIBRARY AND EXISTS "${Vulkan_LIBRARY}")
        set(_roar_vk_lib "${Vulkan_LIBRARY}")
    elseif(WIN32)
        find_library(_roar_vk_lib NAMES vulkan-1
            HINTS "$ENV{VULKAN_SDK}/Lib" "$ENV{VULKAN_SDK}/Lib32")
    else()
        find_library(_roar_vk_lib NAMES vulkan libvulkan.so.1
            PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /lib/x86_64-linux-gnu /lib/aarch64-linux-gnu)
    endif()
    if(NOT _roar_vk_lib)
        message(FATAL_ERROR
            "roar: ROAR_VULKAN=ON requires the system Vulkan loader library (libvulkan.so.1 / libvulkan.so / vulkan-1.lib).")
    endif()

    set(_roar_host_tc_args
        -DTRANSCRIBE_VULKAN=ON
        -DVulkan_GLSLC_EXECUTABLE=${_roar_glslc}
        -DVulkan_INCLUDE_DIR=${ROAR_VULKAN_INCLUDE_DIR}
        -DVulkan_LIBRARY=${_roar_vk_lib}
        -DSPIRV-Headers_DIR=${ROAR_SPIRV_HEADERS_DIR})
    set(_roar_host_tc_extra BACKEND ggml-vulkan DEPENDS vulkan_headers spirv_headers NINJA_ON_PATH)
    set(_roar_host_vk_libs "${_roar_vk_lib}")
endif()

roar_add_transcribe(roar_tc
    ${_roar_host_tc_extra}
    ARGS ${_roar_host_tc_args}
    OUT_LIBS ROAR_HOST_TC_LIBS)

if(MSVC)
    set(_roar_host_compile_opts /W3)
    set(_roar_host_tc_link ${ROAR_HOST_TC_LIBS})
else()
    set(_roar_host_compile_opts -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections ${ROAR_PREFIX_MAP_FLAGS})
    set(_roar_host_tc_link -Wl,--start-group ${ROAR_HOST_TC_LIBS} -Wl,--end-group)
endif()

add_library(roar_core STATIC
    src/engine.cpp
    src/capi_engine.cpp)
add_dependencies(roar_core roar_tc)
target_include_directories(roar_core PUBLIC include PRIVATE src ${TRANSCRIBE_SOURCE}/include)
target_compile_options(roar_core PRIVATE ${_roar_host_compile_opts})
set_target_properties(roar_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(roar_core PUBLIC roar_audio Threads::Threads PRIVATE ${_roar_host_tc_link} ${_roar_host_vk_libs} ${CMAKE_DL_LIBS})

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
target_compile_options(roar PRIVATE ${_roar_host_compile_opts})
target_link_libraries(roar PRIVATE ${_roar_host_tc_link} ${_roar_host_vk_libs} Threads::Threads ${CMAKE_DL_LIBS})
if(NOT MSVC AND NOT APPLE)
    target_link_options(roar PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL -Wl,-Bsymbolic -Wl,--version-script=${CMAKE_CURRENT_LIST_DIR}/roar.map)
endif()
