# The unified pure-Rust libroar.so exports JNI functions found by class and method name:
# Java_dev_azaeldrm_roar_Core_* plus callback bridges invoked from native code.
-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }
-keepclassmembers class dev.azaeldrm.roar.NativeLogBridge { void onLog(int, java.lang.String); }
-keepclassmembers class dev.azaeldrm.roar.NativeHardwareBridge { void onEvent(int, int, int, long, double); }
-keepclassmembers class dev.azaeldrm.roar.TranscribeListener { boolean onText(java.lang.String, java.lang.String); }
