# The unified pure-Rust libroar.so exports JNI functions found by class and method name:
# Java_dev_azaeldrm_roar_Core_*, SpeechCpu_*, SpeechVulkan_*, and SpeechHexagon_*.
-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechCpu { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechVulkan { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechHexagon { native <methods>; }
