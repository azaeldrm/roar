import 'dart:convert';
import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'types.dart';

/// Ensures [value] contains no interior NUL (`\u0000`) code unit.
void assertNoInteriorNul(String value, String name) {
  for (var i = 0; i < value.length; i++) {
    if (value.codeUnitAt(i) == 0) {
      throw RoarException(
        RoarStatus.invalidArg,
        '$name must not contain interior NUL bytes',
      );
    }
  }
}

/// Converts [value] to a NUL-terminated native UTF-8 string after verifying
/// that it contains no interior NUL bytes.
Pointer<Utf8> toNativeUtf8Checked(
  String value,
  String name, {
  Allocator allocator = malloc,
}) {
  assertNoInteriorNul(value, name);
  return value.toNativeUtf8(allocator: allocator);
}

/// Converts a nullable [value] to a native UTF-8 string, returning [nullptr]
/// when [value] is `null`.
Pointer<Utf8> toNullableNativeUtf8Checked(
  String? value,
  String name, {
  Allocator allocator = malloc,
}) {
  if (value == null) {
    return nullptr;
  }
  return toNativeUtf8Checked(value, name, allocator: allocator);
}

/// Reads a NUL-terminated native UTF-8 string into a Dart [String].
///
/// When [allowMalformed] is `true`, invalid UTF-8 byte sequences are replaced
/// with U+FFFD instead of throwing [FormatException].
String fromNativeUtf8(Pointer<Utf8> ptr, {bool allowMalformed = false}) {
  if (!allowMalformed) {
    return ptr.toDartString();
  }
  final bytes = ptr.cast<Uint8>();
  var length = 0;
  while (bytes[length] != 0) {
    length++;
  }
  return utf8.decode(bytes.asTypedList(length), allowMalformed: true);
}

/// Reads a nullable NUL-terminated UTF-8 string pointer into a Dart [String].
///
/// When [allowMalformed] is `true`, invalid UTF-8 byte sequences are replaced
/// with U+FFFD instead of throwing [FormatException].
String? fromNullableNativeUtf8(
  Pointer<Utf8> ptr, {
  bool allowMalformed = false,
}) {
  if (ptr == nullptr) {
    return null;
  }
  return fromNativeUtf8(ptr, allowMalformed: allowMalformed);
}
