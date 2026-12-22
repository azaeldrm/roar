# Host JNI bridge for running android-core's JVM Kotlin tests against the real C++ core.
# Only jni.h and jni_md.h are needed (the JVM provides its own runtime), so headless JDKs work without AWT.
set(_roar_jdk_hints "")
if(DEFINED ENV{JAVA_HOME} AND EXISTS "$ENV{JAVA_HOME}/include")
    list(APPEND _roar_jdk_hints "$ENV{JAVA_HOME}/include")
endif()
find_program(_roar_javac javac)
if(_roar_javac)
    file(REAL_PATH "${_roar_javac}" _roar_javac_real)
    get_filename_component(_roar_jdk_bin "${_roar_javac_real}" DIRECTORY)
    get_filename_component(_roar_jdk_root "${_roar_jdk_bin}" DIRECTORY)
    if(EXISTS "${_roar_jdk_root}/include")
        list(APPEND _roar_jdk_hints "${_roar_jdk_root}/include")
    endif()
endif()
list(APPEND _roar_jdk_hints /usr/lib/jvm/default-java/include)

find_path(ROAR_JNI_INCLUDE_DIR jni.h HINTS ${_roar_jdk_hints} REQUIRED)
find_path(ROAR_JNI_MD_INCLUDE_DIR jni_md.h
    HINTS
        "${ROAR_JNI_INCLUDE_DIR}/linux"
        "${ROAR_JNI_INCLUDE_DIR}/darwin"
        "${ROAR_JNI_INCLUDE_DIR}/win32"
        "${ROAR_JNI_INCLUDE_DIR}"
    REQUIRED)

get_filename_component(ROAR_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

add_library(roar_core_jni SHARED
    "${ROAR_REPO_ROOT}/android-core/src/main/cpp/core_jni.cpp")
target_include_directories(roar_core_jni PRIVATE "${ROAR_JNI_INCLUDE_DIR}" "${ROAR_JNI_MD_INCLUDE_DIR}")
target_compile_options(roar_core_jni PRIVATE -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections)
target_link_libraries(roar_core_jni PRIVATE roar_audio)
target_link_options(roar_core_jni PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
