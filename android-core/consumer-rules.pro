# The engine libraries' JNI functions are found by class and method name: libroar.so's
# (Java_dev_azaeldrm_roar_Core_* and SpeechCpu_*), libroar_vulkan.so's (SpeechVulkan),
# libroar_opencl.so's (SpeechOpencl), and libroar_hexagon.so's (SpeechHexagon).
-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechCpu { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechVulkan { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechOpencl { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechHexagon { native <methods>; }
