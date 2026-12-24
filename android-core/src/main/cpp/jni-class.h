#pragma once

// Each engine library (transcribe.cmake's roar_engine) answers for its own Kotlin class: libroar.so for SpeechCpu,
// libroar_vulkan.so for SpeechVulkan, and libroar_hexagon.so for SpeechHexagon (Libraries.kt), so they can coexist.
// JNI(nativeLoad) names dev.azaeldrm.roar.<ROAR_JNI_CLASS>.nativeLoad.
#ifndef ROAR_JNI_CLASS
#define ROAR_JNI_CLASS SpeechCpu
#endif
#define ROAR_PASTE_(a, b) a##b
#define ROAR_PASTE(a, b) ROAR_PASTE_(a, b)
#define ROAR_PASTE3(a, b, c) ROAR_PASTE(ROAR_PASTE(a, b), c)
#define ROAR_JNI_NAME(cls, name) ROAR_PASTE3(Java_dev_azaeldrm_roar_, cls, ROAR_PASTE(_, name))
#define JNI(name) ROAR_JNI_NAME(ROAR_JNI_CLASS, name)
