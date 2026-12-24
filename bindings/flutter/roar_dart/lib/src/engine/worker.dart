part of '../engine.dart';

final class _PendingJob {
  _PendingJob({
    required this.jobId,
    required this.isLong,
    required this.strict,
    required this.transferableAudio,
    required this.sampleCount,
    required this.hints,
    required this.language,
    required this.cancelToken,
    required this.completer,
  });

  final int jobId;
  final bool isLong;
  final bool strict;
  final TransferableTypedData? transferableAudio;
  final int sampleCount;
  final String? hints;
  final String? language;
  final RoarCancelToken? cancelToken;
  final Completer<Transcript> completer;
  void Function()? cancelListener;

  void detachCancelListener() {
    final token = cancelToken;
    final listener = cancelListener;
    if (token != null && listener != null) {
      token.removeListener(listener);
      cancelListener = null;
    }
  }
}

final class _WorkerInit {
  const _WorkerInit({
    required this.libraryPath,
    required this.modelPath,
    required this.backendCode,
    required this.threads,
    required this.decoderBackendCode,
    required this.dspLibDir,
    required this.pipelineCacheDir,
    required this.lowPriority,
    required this.replyPort,
  });

  final String libraryPath;
  final String modelPath;
  final int backendCode;
  final int threads;
  final int decoderBackendCode;
  final String? dspLibDir;
  final String? pipelineCacheDir;
  final bool lowPriority;
  final SendPort replyPort;
}

sealed class _InitReply {
  const _InitReply();
}

final class _InitSuccess extends _InitReply {
  const _InitSuccess({
    required this.workerPort,
    required this.cancellerAddress,
    required this.backendCode,
    required this.decoderBackendCode,
  });

  final SendPort workerPort;
  final int cancellerAddress;
  final int backendCode;
  final int decoderBackendCode;
}

final class _InitFailure extends _InitReply {
  const _InitFailure({required this.statusCode, required this.detail});

  final int statusCode;
  final String? detail;
}

final class _RunJobCmd {
  const _RunJobCmd({
    required this.jobId,
    required this.isLong,
    required this.strict,
    required this.transferableAudio,
    required this.sampleCount,
    required this.hints,
    required this.language,
  });

  final int jobId;
  final bool isLong;
  final bool strict;
  final TransferableTypedData? transferableAudio;
  final int sampleCount;
  final String? hints;
  final String? language;
}

final class _JobReply {
  const _JobReply({
    required this.jobId,
    required this.statusCode,
    required this.text,
    required this.language,
    required this.detail,
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    required this.totalMs,
  });

  final int jobId;
  final int statusCode;
  final String? text;
  final String? language;
  final String? detail;
  final double melMs;
  final double encodeMs;
  final double decodeMs;
  final double totalMs;
}

final class _DisposeCmd {
  const _DisposeCmd();
}

final class _DisposedAck {
  const _DisposedAck();
}

void _workerMain(_WorkerInit init) {
  final dylib = DynamicLibrary.open(init.libraryPath);
  final bindings = RoarBindings(dylib);

  final canceller = bindings.cancellerCreate();
  if (canceller == nullptr) {
    init.replyPort.send(
      _InitFailure(
        statusCode: RoarStatus.oom.code,
        detail: 'roar_canceller_create returned null',
      ),
    );
    return;
  }

  final paramsPtr = calloc<RoarEngineParamsNative>();
  final engineOut = calloc<Pointer<RoarEngineOpaque>>();
  final detailOut = calloc<Pointer<Utf8>>();
  Pointer<Utf8> modelPathPtr = nullptr;
  Pointer<Utf8> dspLibDirPtr = nullptr;
  Pointer<Utf8> pipelineCacheDirPtr = nullptr;

  Pointer<RoarEngineOpaque> engine = nullptr;
  try {
    bindings.engineParamsInitSized(paramsPtr, sizeOf<RoarEngineParamsNative>());
    modelPathPtr = init.modelPath.toNativeUtf8();
    if (init.dspLibDir != null) {
      dspLibDirPtr = init.dspLibDir!.toNativeUtf8();
    }
    if (init.pipelineCacheDir != null) {
      pipelineCacheDirPtr = init.pipelineCacheDir!.toNativeUtf8();
    }

    final ref = paramsPtr.ref;
    ref.modelPath = modelPathPtr;
    ref.backend = init.backendCode;
    ref.threads = init.threads;
    ref.decoderBackend = init.decoderBackendCode;
    ref.dspLibDir = dspLibDirPtr;
    ref.pipelineCacheDir = pipelineCacheDirPtr;
    ref.lowPriority = init.lowPriority ? 1 : 0;

    final status = bindings.engineLoad(paramsPtr, engineOut, detailOut);
    if (status != RoarStatus.ok.code || engineOut.value == nullptr) {
      final detail = fromNullableNativeUtf8(
        detailOut.value,
        allowMalformed: true,
      );
      bindings.cancellerFree(canceller);
      init.replyPort.send(_InitFailure(statusCode: status, detail: detail));
      return;
    }
    engine = engineOut.value;
  } finally {
    if (modelPathPtr != nullptr) malloc.free(modelPathPtr);
    if (dspLibDirPtr != nullptr) malloc.free(dspLibDirPtr);
    if (pipelineCacheDirPtr != nullptr) malloc.free(pipelineCacheDirPtr);
    calloc.free(detailOut);
    calloc.free(engineOut);
    calloc.free(paramsPtr);
  }

  final cmdPort = ReceivePort();
  init.replyPort.send(
    _InitSuccess(
      workerPort: cmdPort.sendPort,
      cancellerAddress: canceller.address,
      backendCode: bindings.engineBackend(engine),
      decoderBackendCode: bindings.engineDecoderBackend(engine),
    ),
  );

  cmdPort.listen((message) {
    if (message is _DisposeCmd) {
      bindings.engineFree(engine);
      bindings.cancellerFree(canceller);
      init.replyPort.send(const _DisposedAck());
      cmdPort.close();
      return;
    }

    if (message is _RunJobCmd) {
      final reply = _executeJob(bindings, engine, canceller, message);
      init.replyPort.send(reply);
    }
  });
}

_JobReply _executeJob(
  RoarBindings bindings,
  Pointer<RoarEngineOpaque> engine,
  Pointer<RoarCancellerOpaque> canceller,
  _RunJobCmd cmd,
) {
  Pointer<Float> samplesPtr = nullptr;
  Pointer<Utf8> hintsPtr = nullptr;
  Pointer<Utf8> langPtr = nullptr;
  final runParamsPtr = calloc<RoarRunParamsNative>();
  final resultOut = calloc<Pointer<RoarResultOpaque>>();

  try {
    if (cmd.sampleCount > 0 && cmd.transferableAudio != null) {
      final audio = cmd.transferableAudio!.materialize().asFloat32List(
        0,
        cmd.sampleCount,
      );
      samplesPtr = malloc.allocate<Float>(cmd.sampleCount * sizeOf<Float>());
      samplesPtr.asTypedList(cmd.sampleCount).setAll(0, audio);
    }

    bindings.runParamsInit(runParamsPtr);
    if (cmd.hints != null) {
      hintsPtr = cmd.hints!.toNativeUtf8();
    }
    if (cmd.language != null) {
      langPtr = cmd.language!.toNativeUtf8();
    }
    final runRef = runParamsPtr.ref;
    runRef.hints = hintsPtr;
    runRef.language = langPtr;
    runRef.canceller = canceller;
    runRef.job = cmd.jobId;

    final int status;
    if (cmd.isLong) {
      status = bindings.transcribeLong(
        engine,
        samplesPtr,
        cmd.sampleCount,
        cmd.strict ? 1 : 0,
        runParamsPtr,
        resultOut,
      );
    } else {
      status = bindings.transcribe(
        engine,
        samplesPtr,
        cmd.sampleCount,
        runParamsPtr,
        resultOut,
      );
    }

    final resultPtr = resultOut.value;
    try {
      String? text;
      String? language;
      String? detail;
      var melMs = 0.0;
      var encodeMs = 0.0;
      var decodeMs = 0.0;
      var totalMs = 0.0;

      if (resultPtr != nullptr) {
        text = fromNullableNativeUtf8(
          bindings.resultText(resultPtr),
          allowMalformed: true,
        );
        language = fromNullableNativeUtf8(
          bindings.resultLanguage(resultPtr),
          allowMalformed: true,
        );
        detail = fromNullableNativeUtf8(
          bindings.resultDetail(resultPtr),
          allowMalformed: true,
        );
        final timings = bindings.resultTimings(resultPtr);
        melMs = timings.melMs;
        encodeMs = timings.encodeMs;
        decodeMs = timings.decodeMs;
        totalMs = timings.totalMs;
      }

      return _JobReply(
        jobId: cmd.jobId,
        statusCode: status,
        text: text,
        language: language,
        detail: detail,
        melMs: melMs,
        encodeMs: encodeMs,
        decodeMs: decodeMs,
        totalMs: totalMs,
      );
    } finally {
      if (resultPtr != nullptr) {
        bindings.resultFree(resultPtr);
      }
    }
  } finally {
    if (samplesPtr != nullptr) malloc.free(samplesPtr);
    if (hintsPtr != nullptr) malloc.free(hintsPtr);
    if (langPtr != nullptr) malloc.free(langPtr);
    calloc.free(runParamsPtr);
    calloc.free(resultOut);
  }
}
