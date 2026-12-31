//! Minimal zero-dependency `#[repr(C)]` bindings matching JDK/NDK `jni.h` (`JNI_VERSION_1_6`).
//!
//! Every slot index is verified against the real `jni.h` header in `tests/jni_exports.rs`.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub const JNI_OK: jint = 0;
pub const JNI_EDETACHED: jint = -2;
pub const JNI_VERSION_1_6: i32 = 0x0001_0006;

pub const JNI_FALSE: jboolean = 0;
pub const JNI_TRUE: jboolean = 1;

pub const JNI_ABORT: jint = 2;

pub type jboolean = u8;
pub type jbyte = i8;
pub type jshort = i16;
pub type jint = i32;
pub type jlong = i64;
pub type jsize = i32;
pub type jfloat = f32;
pub type jdouble = f64;

pub enum _jobject {}
pub type jobject = *mut _jobject;
pub type jclass = jobject;
pub type jstring = jobject;
pub type jarray = jobject;
pub type jbyteArray = jobject;
pub type jshortArray = jobject;
pub type jintArray = jobject;
pub type jlongArray = jobject;
pub type jfloatArray = jobject;
pub type jdoubleArray = jobject;
pub type jobjectArray = jobject;

pub enum _jmethodID {}
pub type jmethodID = *mut _jmethodID;

#[repr(C)]
#[derive(Clone, Copy)]
pub union jvalue {
    pub z: jboolean,
    pub b: jbyte,
    pub c: u16,
    pub s: jshort,
    pub i: jint,
    pub j: jlong,
    pub f: jfloat,
    pub d: jdouble,
    pub l: jobject,
}

impl jvalue {
    #[inline]
    pub const fn int(v: jint) -> Self {
        Self { i: v }
    }
    #[inline]
    pub const fn long(v: jlong) -> Self {
        Self { j: v }
    }
    #[inline]
    pub const fn double(v: jdouble) -> Self {
        Self { d: v }
    }
    #[inline]
    pub const fn obj(v: jobject) -> Self {
        Self { l: v }
    }
}

pub type JavaVM = *mut *const JNIInvokeInterface;

#[repr(C)]
pub struct JNIInvokeInterface {
    pub reserved0: *const c_void,
    pub reserved1: *const c_void,
    pub reserved2: *const c_void,
    pub DestroyJavaVM: *const c_void,
    pub AttachCurrentThread:
        unsafe extern "system" fn(vm: JavaVM, penv: *mut *mut c_void, args: *mut c_void) -> jint,
    pub DetachCurrentThread: unsafe extern "system" fn(vm: JavaVM) -> jint,
    pub GetEnv:
        unsafe extern "system" fn(vm: JavaVM, penv: *mut *mut c_void, version: jint) -> jint,
    pub AttachCurrentThreadAsDaemon:
        unsafe extern "system" fn(vm: JavaVM, penv: *mut *mut c_void, args: *mut c_void) -> jint,
}

pub type JNIEnv = *mut *const JNINativeInterface;

#[repr(C)]
pub struct JNINativeInterface {
    // 0..=3
    pub reserved0: *const c_void,
    pub reserved1: *const c_void,
    pub reserved2: *const c_void,
    pub reserved3: *const c_void,

    // 4..=6
    pub GetVersion: *const c_void,
    pub DefineClass: *const c_void,
    pub FindClass: unsafe extern "system" fn(env: JNIEnv, name: *const c_char) -> jclass,

    // 7..=14
    pub FromReflectedMethod: *const c_void,
    pub FromReflectedField: *const c_void,
    pub ToReflectedMethod: *const c_void,
    pub GetSuperclass: *const c_void,
    pub IsAssignableFrom: *const c_void,
    pub ToReflectedField: *const c_void,
    pub Throw: *const c_void,
    pub ThrowNew:
        unsafe extern "system" fn(env: JNIEnv, clazz: jclass, msg: *const c_char) -> jint,

    // 15..=20
    pub ExceptionOccurred: *const c_void,
    pub ExceptionDescribe: *const c_void,
    pub ExceptionClear: unsafe extern "system" fn(env: JNIEnv),
    pub FatalError: *const c_void,
    pub PushLocalFrame: *const c_void,
    pub PopLocalFrame: *const c_void,

    // 21..=26
    pub NewGlobalRef: unsafe extern "system" fn(env: JNIEnv, lobj: jobject) -> jobject,
    pub DeleteGlobalRef: unsafe extern "system" fn(env: JNIEnv, gref: jobject),
    pub DeleteLocalRef: unsafe extern "system" fn(env: JNIEnv, obj: jobject),
    pub IsSameObject: *const c_void,
    pub NewLocalRef: *const c_void,
    pub EnsureLocalCapacity: *const c_void,

    // 27..=33
    pub AllocObject: *const c_void,
    pub NewObject: *const c_void,
    pub NewObjectV: *const c_void,
    pub NewObjectA: *const c_void,
    pub GetObjectClass: unsafe extern "system" fn(env: JNIEnv, obj: jobject) -> jclass,
    pub IsInstanceOf: *const c_void,
    pub GetMethodID: unsafe extern "system" fn(
        env: JNIEnv,
        clazz: jclass,
        name: *const c_char,
        sig: *const c_char,
    ) -> jmethodID,

    // 34..=63: Call<Type>Method{,V,A} (10 types * 3)
    pub CallObjectMethod: *const c_void,
    pub CallObjectMethodV: *const c_void,
    pub CallObjectMethodA: *const c_void,
    pub CallBooleanMethod: *const c_void,
    pub CallBooleanMethodV: *const c_void,
    pub CallBooleanMethodA: unsafe extern "system" fn(
        env: JNIEnv,
        obj: jobject,
        methodID: jmethodID,
        args: *const jvalue,
    ) -> jboolean,
    pub CallByteMethod: *const c_void,
    pub CallByteMethodV: *const c_void,
    pub CallByteMethodA: *const c_void,
    pub CallCharMethod: *const c_void,
    pub CallCharMethodV: *const c_void,
    pub CallCharMethodA: *const c_void,
    pub CallShortMethod: *const c_void,
    pub CallShortMethodV: *const c_void,
    pub CallShortMethodA: *const c_void,
    pub CallIntMethod: *const c_void,
    pub CallIntMethodV: *const c_void,
    pub CallIntMethodA: *const c_void,
    pub CallLongMethod: *const c_void,
    pub CallLongMethodV: *const c_void,
    pub CallLongMethodA: *const c_void,
    pub CallFloatMethod: *const c_void,
    pub CallFloatMethodV: *const c_void,
    pub CallFloatMethodA: *const c_void,
    pub CallDoubleMethod: *const c_void,
    pub CallDoubleMethodV: *const c_void,
    pub CallDoubleMethodA: *const c_void,
    pub CallVoidMethod: *const c_void,
    pub CallVoidMethodV: *const c_void,
    pub CallVoidMethodA: unsafe extern "system" fn(
        env: JNIEnv,
        obj: jobject,
        methodID: jmethodID,
        args: *const jvalue,
    ),

    // 64..=93: CallNonvirtual<Type>Method{,V,A} (10 types * 3)
    pub CallNonvirtualObjectMethod: *const c_void,
    pub CallNonvirtualObjectMethodV: *const c_void,
    pub CallNonvirtualObjectMethodA: *const c_void,
    pub CallNonvirtualBooleanMethod: *const c_void,
    pub CallNonvirtualBooleanMethodV: *const c_void,
    pub CallNonvirtualBooleanMethodA: *const c_void,
    pub CallNonvirtualByteMethod: *const c_void,
    pub CallNonvirtualByteMethodV: *const c_void,
    pub CallNonvirtualByteMethodA: *const c_void,
    pub CallNonvirtualCharMethod: *const c_void,
    pub CallNonvirtualCharMethodV: *const c_void,
    pub CallNonvirtualCharMethodA: *const c_void,
    pub CallNonvirtualShortMethod: *const c_void,
    pub CallNonvirtualShortMethodV: *const c_void,
    pub CallNonvirtualShortMethodA: *const c_void,
    pub CallNonvirtualIntMethod: *const c_void,
    pub CallNonvirtualIntMethodV: *const c_void,
    pub CallNonvirtualIntMethodA: *const c_void,
    pub CallNonvirtualLongMethod: *const c_void,
    pub CallNonvirtualLongMethodV: *const c_void,
    pub CallNonvirtualLongMethodA: *const c_void,
    pub CallNonvirtualFloatMethod: *const c_void,
    pub CallNonvirtualFloatMethodV: *const c_void,
    pub CallNonvirtualFloatMethodA: *const c_void,
    pub CallNonvirtualDoubleMethod: *const c_void,
    pub CallNonvirtualDoubleMethodV: *const c_void,
    pub CallNonvirtualDoubleMethodA: *const c_void,
    pub CallNonvirtualVoidMethod: *const c_void,
    pub CallNonvirtualVoidMethodV: *const c_void,
    pub CallNonvirtualVoidMethodA: *const c_void,

    // 94: GetFieldID
    pub GetFieldID: *const c_void,

    // 95..=103: Get<Type>Field (9 types)
    pub GetObjectField: *const c_void,
    pub GetBooleanField: *const c_void,
    pub GetByteField: *const c_void,
    pub GetCharField: *const c_void,
    pub GetShortField: *const c_void,
    pub GetIntField: *const c_void,
    pub GetLongField: *const c_void,
    pub GetFloatField: *const c_void,
    pub GetDoubleField: *const c_void,

    // 104..=112: Set<Type>Field (9 types)
    pub SetObjectField: *const c_void,
    pub SetBooleanField: *const c_void,
    pub SetByteField: *const c_void,
    pub SetCharField: *const c_void,
    pub SetShortField: *const c_void,
    pub SetIntField: *const c_void,
    pub SetLongField: *const c_void,
    pub SetFloatField: *const c_void,
    pub SetDoubleField: *const c_void,

    // 113: GetStaticMethodID
    pub GetStaticMethodID: *const c_void,

    // 114..=143: CallStatic<Type>Method{,V,A} (10 types * 3)
    pub CallStaticObjectMethod: *const c_void,
    pub CallStaticObjectMethodV: *const c_void,
    pub CallStaticObjectMethodA: *const c_void,
    pub CallStaticBooleanMethod: *const c_void,
    pub CallStaticBooleanMethodV: *const c_void,
    pub CallStaticBooleanMethodA: *const c_void,
    pub CallStaticByteMethod: *const c_void,
    pub CallStaticByteMethodV: *const c_void,
    pub CallStaticByteMethodA: *const c_void,
    pub CallStaticCharMethod: *const c_void,
    pub CallStaticCharMethodV: *const c_void,
    pub CallStaticCharMethodA: *const c_void,
    pub CallStaticShortMethod: *const c_void,
    pub CallStaticShortMethodV: *const c_void,
    pub CallStaticShortMethodA: *const c_void,
    pub CallStaticIntMethod: *const c_void,
    pub CallStaticIntMethodV: *const c_void,
    pub CallStaticIntMethodA: *const c_void,
    pub CallStaticLongMethod: *const c_void,
    pub CallStaticLongMethodV: *const c_void,
    pub CallStaticLongMethodA: *const c_void,
    pub CallStaticFloatMethod: *const c_void,
    pub CallStaticFloatMethodV: *const c_void,
    pub CallStaticFloatMethodA: *const c_void,
    pub CallStaticDoubleMethod: *const c_void,
    pub CallStaticDoubleMethodV: *const c_void,
    pub CallStaticDoubleMethodA: *const c_void,
    pub CallStaticVoidMethod: *const c_void,
    pub CallStaticVoidMethodV: *const c_void,
    pub CallStaticVoidMethodA: *const c_void,

    // 144: GetStaticFieldID
    pub GetStaticFieldID: *const c_void,

    // 145..=153: GetStatic<Type>Field (9 types)
    pub GetStaticObjectField: *const c_void,
    pub GetStaticBooleanField: *const c_void,
    pub GetStaticByteField: *const c_void,
    pub GetStaticCharField: *const c_void,
    pub GetStaticShortField: *const c_void,
    pub GetStaticIntField: *const c_void,
    pub GetStaticLongField: *const c_void,
    pub GetStaticFloatField: *const c_void,
    pub GetStaticDoubleField: *const c_void,

    // 154..=162: SetStatic<Type>Field (9 types)
    pub SetStaticObjectField: *const c_void,
    pub SetStaticBooleanField: *const c_void,
    pub SetStaticByteField: *const c_void,
    pub SetStaticCharField: *const c_void,
    pub SetStaticShortField: *const c_void,
    pub SetStaticIntField: *const c_void,
    pub SetStaticLongField: *const c_void,
    pub SetStaticFloatField: *const c_void,
    pub SetStaticDoubleField: *const c_void,

    // 163..=170: Strings
    pub NewString: *const c_void,
    pub GetStringLength: *const c_void,
    pub GetStringChars: *const c_void,
    pub ReleaseStringChars: *const c_void,
    pub NewStringUTF: unsafe extern "system" fn(env: JNIEnv, utf: *const c_char) -> jstring,
    pub GetStringUTFLength: *const c_void,
    pub GetStringUTFChars: unsafe extern "system" fn(
        env: JNIEnv,
        str: jstring,
        is_copy: *mut jboolean,
    ) -> *const c_char,
    pub ReleaseStringUTFChars:
        unsafe extern "system" fn(env: JNIEnv, str: jstring, chars: *const c_char),

    // 171..=174: Array length & object arrays
    pub GetArrayLength: unsafe extern "system" fn(env: JNIEnv, array: jarray) -> jsize,
    pub NewObjectArray: unsafe extern "system" fn(
        env: JNIEnv,
        len: jsize,
        clazz: jclass,
        init: jobject,
    ) -> jobjectArray,
    pub GetObjectArrayElement: *const c_void,
    pub SetObjectArrayElement: unsafe extern "system" fn(
        env: JNIEnv,
        array: jobjectArray,
        index: jsize,
        val: jobject,
    ),

    // 175..=182: New<Prim>Array
    pub NewBooleanArray: *const c_void,
    pub NewByteArray: unsafe extern "system" fn(env: JNIEnv, len: jsize) -> jbyteArray,
    pub NewCharArray: *const c_void,
    pub NewShortArray: *const c_void,
    pub NewIntArray: unsafe extern "system" fn(env: JNIEnv, len: jsize) -> jintArray,
    pub NewLongArray: *const c_void,
    pub NewFloatArray: *const c_void,
    pub NewDoubleArray: *const c_void,

    // 183..=190: Get<Prim>ArrayElements
    pub GetBooleanArrayElements: *const c_void,
    pub GetByteArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jbyteArray,
        is_copy: *mut jboolean,
    ) -> *mut jbyte,
    pub GetCharArrayElements: *const c_void,
    pub GetShortArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jshortArray,
        is_copy: *mut jboolean,
    ) -> *mut jshort,
    pub GetIntArrayElements: *const c_void,
    pub GetLongArrayElements: *const c_void,
    pub GetFloatArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jfloatArray,
        is_copy: *mut jboolean,
    ) -> *mut jfloat,
    pub GetDoubleArrayElements: *const c_void,

    // 191..=198: Release<Prim>ArrayElements
    pub ReleaseBooleanArrayElements: *const c_void,
    pub ReleaseByteArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jbyteArray,
        elems: *mut jbyte,
        mode: jint,
    ),
    pub ReleaseCharArrayElements: *const c_void,
    pub ReleaseShortArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jshortArray,
        elems: *mut jshort,
        mode: jint,
    ),
    pub ReleaseIntArrayElements: *const c_void,
    pub ReleaseLongArrayElements: *const c_void,
    pub ReleaseFloatArrayElements: unsafe extern "system" fn(
        env: JNIEnv,
        array: jfloatArray,
        elems: *mut jfloat,
        mode: jint,
    ),
    pub ReleaseDoubleArrayElements: *const c_void,

    // 199..=206: Get<Prim>ArrayRegion
    pub GetBooleanArrayRegion: *const c_void,
    pub GetByteArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jbyteArray,
        start: jsize,
        len: jsize,
        buf: *mut jbyte,
    ),
    pub GetCharArrayRegion: *const c_void,
    pub GetShortArrayRegion: *const c_void,
    pub GetIntArrayRegion: *const c_void,
    pub GetLongArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jlongArray,
        start: jsize,
        len: jsize,
        buf: *mut jlong,
    ),
    pub GetFloatArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jfloatArray,
        start: jsize,
        len: jsize,
        buf: *mut jfloat,
    ),
    pub GetDoubleArrayRegion: *const c_void,

    // 207..=214: Set<Prim>ArrayRegion
    pub SetBooleanArrayRegion: *const c_void,
    pub SetByteArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jbyteArray,
        start: jsize,
        len: jsize,
        buf: *const jbyte,
    ),
    pub SetCharArrayRegion: *const c_void,
    pub SetShortArrayRegion: *const c_void,
    pub SetIntArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jintArray,
        start: jsize,
        len: jsize,
        buf: *const jint,
    ),
    pub SetLongArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jlongArray,
        start: jsize,
        len: jsize,
        buf: *const jlong,
    ),
    pub SetFloatArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jfloatArray,
        start: jsize,
        len: jsize,
        buf: *const jfloat,
    ),
    pub SetDoubleArrayRegion: unsafe extern "system" fn(
        env: JNIEnv,
        array: jdoubleArray,
        start: jsize,
        len: jsize,
        buf: *const jdouble,
    ),

    // 215..=227
    pub RegisterNatives: *const c_void,
    pub UnregisterNatives: *const c_void,
    pub MonitorEnter: *const c_void,
    pub MonitorExit: *const c_void,
    pub GetJavaVM: *const c_void,
    pub GetStringRegion: *const c_void,
    pub GetStringUTFRegion: *const c_void,
    pub GetPrimitiveArrayCritical: *const c_void,
    pub ReleasePrimitiveArrayCritical: *const c_void,
    pub GetStringCritical: *const c_void,
    pub ReleaseStringCritical: *const c_void,
    pub NewWeakGlobalRef: *const c_void,
    pub DeleteWeakGlobalRef: *const c_void,

    // 228..=231
    pub ExceptionCheck: unsafe extern "system" fn(env: JNIEnv) -> jboolean,
    pub NewDirectByteBuffer: *const c_void,
    pub GetDirectBufferAddress:
        unsafe extern "system" fn(env: JNIEnv, buf: jobject) -> *mut c_void,
    pub GetDirectBufferCapacity: unsafe extern "system" fn(env: JNIEnv, buf: jobject) -> jlong,

    // 232 (JNI 1.6)
    pub GetObjectRefType: *const c_void,
}

#[inline]
pub(crate) unsafe fn table(env: JNIEnv) -> &'static JNINativeInterface {
    unsafe { &**env }
}

#[inline]
pub(crate) unsafe fn exception_check(env: JNIEnv) -> bool {
    unsafe { (table(env).ExceptionCheck)(env) != JNI_FALSE }
}

#[inline]
pub(crate) unsafe fn exception_clear(env: JNIEnv) {
    unsafe {
        if exception_check(env) {
            (table(env).ExceptionClear)(env);
        }
    }
}

#[inline]
pub(crate) unsafe fn throw_exception(env: JNIEnv, cls_name: &std::ffi::CStr, msg: *const c_char) {
    unsafe {
        if exception_check(env) {
            return;
        }
        let t = table(env);
        let cls = (t.FindClass)(env, cls_name.as_ptr());
        if cls.is_null() {
            return;
        }
        let _ = (t.ThrowNew)(env, cls, if msg.is_null() { c"".as_ptr() } else { msg });
        (t.DeleteLocalRef)(env, cls);
    }
}

#[inline]
pub(crate) unsafe fn throw_iae(env: JNIEnv, msg: &std::ffi::CStr) {
    unsafe {
        throw_exception(env, c"java/lang/IllegalArgumentException", msg.as_ptr());
    }
}

#[inline]
pub(crate) unsafe fn throw_iae_ptr(env: JNIEnv, msg: *const c_char) {
    unsafe {
        throw_exception(env, c"java/lang/IllegalArgumentException", msg);
    }
}

#[inline]
pub(crate) unsafe fn throw_oom(env: JNIEnv, msg: &std::ffi::CStr) {
    unsafe {
        throw_exception(env, c"java/lang/OutOfMemoryError", msg.as_ptr());
    }
}

#[inline]
pub(crate) unsafe fn throw_oom_ptr(env: JNIEnv, msg: *const c_char) {
    unsafe {
        throw_exception(env, c"java/lang/OutOfMemoryError", msg);
    }
}

#[inline]
pub(crate) unsafe fn throw_runtime(env: JNIEnv, msg: &std::ffi::CStr) {
    unsafe {
        throw_exception(env, c"java/lang/RuntimeException", msg.as_ptr());
    }
}
