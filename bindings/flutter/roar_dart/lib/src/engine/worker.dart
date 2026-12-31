part of '../engine.dart';

sealed class _PendingTask {
  _PendingTask({required this.jobId, required this.cancelToken});

  final int jobId;
  final RoarCancelToken? cancelToken;
  void Function()? cancelListener;

  bool get isCompleted;
  void completeError(Object error, [StackTrace? stackTrace]);

  void detachCancelListener() {
    final token = cancelToken;
    final listener = cancelListener;
    if (token != null && listener != null) {
      token.removeListener(listener);
      cancelListener = null;
    }
  }
}

final class _PendingTranscribeTask extends _PendingTask {
  _PendingTranscribeTask({
    required super.jobId,
    required this.strict,
    required this.transferableAudio,
    required this.sampleCount,
    required this.hints,
    required this.language,
    required super.cancelToken,
    required this.completer,
  });

  final bool? strict;
  final TransferableTypedData? transferableAudio;
  final int sampleCount;
  final String? hints;
  final String? language;
  final Completer<TranscribeResult> completer;

  @override
  bool get isCompleted => completer.isCompleted;

  @override
  void completeError(Object error, [StackTrace? stackTrace]) {
    if (!completer.isCompleted) {
      completer.completeError(error, stackTrace);
    }
  }
}

final class _PendingLiveStepTask extends _PendingTask {
  _PendingLiveStepTask({
    required super.jobId,
    required this.liveAddress,
    required super.cancelToken,
    required this.completer,
  });

  final int liveAddress;
  final Completer<RoarLiveStepResult> completer;

  @override
  bool get isCompleted => completer.isCompleted;

  @override
  void completeError(Object error, [StackTrace? stackTrace]) {
    if (!completer.isCompleted) {
      completer.completeError(error, stackTrace);
    }
  }
}

final class _WorkerInit {
  const _WorkerInit({
    required this.libraryPath,
    required this.modelPath,
    required this.routeCode,
    required this.threads,
    required this.lowPriority,
    required this.npuWaitMs,
    required this.dspLibDir,
    required this.pipelineCacheDir,
    required this.strict,
    required this.disableVulkan,
    required this.skipRoutesMask,
    required this.replyPort,
  });

  final String libraryPath;
  final String modelPath;
  final int routeCode;
  final int threads;
  final bool lowPriority;
  final int npuWaitMs;
  final String? dspLibDir;
  final String? pipelineCacheDir;
  final bool? strict;
  final bool disableVulkan;
  final int skipRoutesMask;
  final SendPort replyPort;
}

sealed class _InitReply {
  const _InitReply();
}

final class _InitSuccess extends _InitReply {
  const _InitSuccess({
    required this.workerPort,
    required this.engineAddress,
    required this.modelInfo,
  });

  final SendPort workerPort;
  final int engineAddress;
  final RoarModelInfo modelInfo;
}

final class _InitFailure extends _InitReply {
  const _InitFailure({required this.statusCode, required this.detail});

  final int statusCode;
  final String detail;
}

final class _RunJobCmd {
  const _RunJobCmd({
    required this.jobId,
    required this.strict,
    required this.transferableAudio,
    required this.sampleCount,
    required this.hints,
    required this.language,
  });

  final int jobId;
  final bool? strict;
  final TransferableTypedData? transferableAudio;
  final int sampleCount;
  final String? hints;
  final String? language;
}

final class _JobReply {
  const _JobReply({
    required this.jobId,
    required this.statusCode,
    required this.detail,
    required this.routeCode,
    required this.fellBack,
    required this.fallbackReasonCode,
    required this.hardwareWaitMs,
    required this.firstOutputMs,
    required this.totalMs,
    required this.stopped,
    required this.text,
    required this.language,
    required this.routeDetail,
    required this.audioMs,
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    this.swapMs = 0.0,
  });

  final int jobId;
  final int statusCode;
  final String detail;
  final int routeCode;
  final bool fellBack;
  final int fallbackReasonCode;
  final double hardwareWaitMs;
  final double firstOutputMs;
  final double totalMs;
  final bool stopped;
  final String text;
  final String? language;
  final String routeDetail;
  final int audioMs;
  final double melMs;
  final double encodeMs;
  final double decodeMs;
  final double swapMs;
}

final class _LiveStepCmd {
  const _LiveStepCmd({required this.jobId, required this.liveAddress});

  final int jobId;
  final int liveAddress;
}

final class _LiveReleaseCmd {
  const _LiveReleaseCmd(this.liveAddress);

  final int liveAddress;
}

final class _LiveStepReply {
  const _LiveStepReply({
    required this.jobId,
    required this.statusCode,
    required this.detail,
    required this.committed,
    required this.partial,
    required this.language,
    required this.changed,
    required this.ran,
    required this.done,
    required this.finalPhrase,
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    required this.totalMs,
  });

  final int jobId;
  final int statusCode;
  final String detail;
  final String committed;
  final String partial;
  final String? language;
  final bool changed;
  final bool ran;
  final bool done;
  final bool finalPhrase;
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

  final paramsPtr = calloc<RoarOptionsNative>();
  final engineOut = calloc<Pointer<RoarEngineOpaque>>();
  final infoPtr = calloc<RoarModelInfoNative>();
  Pointer<Utf8> modelPathPtr = nullptr;
  Pointer<Utf8> dspLibDirPtr = nullptr;
  Pointer<Utf8> pipelineCacheDirPtr = nullptr;

  Pointer<RoarEngineOpaque> engine = nullptr;
  late final RoarModelInfo modelInfo;
  try {
    bindings.optionsInit(paramsPtr, sizeOf<RoarOptionsNative>());
    modelPathPtr = init.modelPath.toNativeUtf8();
    if (init.dspLibDir != null) {
      dspLibDirPtr = init.dspLibDir!.toNativeUtf8();
    }
    if (init.pipelineCacheDir != null) {
      pipelineCacheDirPtr = init.pipelineCacheDir!.toNativeUtf8();
    }

    final ref = paramsPtr.ref;
    ref.modelPath = modelPathPtr;
    ref.route = init.routeCode;
    ref.threads = init.threads;
    ref.lowPriority = init.lowPriority ? 1 : 0;
    ref.npuWaitMs = init.npuWaitMs;
    ref.dspLibDir = dspLibDirPtr;
    ref.pipelineCacheDir = pipelineCacheDirPtr;
    ref.strict = init.strict == null ? -1 : (init.strict! ? 1 : 0);
    ref.disableVulkan = init.disableVulkan ? 1 : 0;
    ref.skipRoutes = init.skipRoutesMask;

    final status = bindings.load(paramsPtr, engineOut);
    if (status != 0 || engineOut.value == nullptr) {
      final detail = bindings.lastError().toDartString();
      init.replyPort.send(_InitFailure(statusCode: status, detail: detail));
      return;
    }
    engine = engineOut.value;

    bindings.modelInfoInit(infoPtr, sizeOf<RoarModelInfoNative>());
    final infoStatus = bindings.getModelInfo(engine, infoPtr);
    if (infoStatus != 0) {
      final detail = bindings.lastError().toDartString();
      bindings.unload(engine);
      init.replyPort.send(
        _InitFailure(statusCode: infoStatus, detail: detail),
      );
      return;
    }
    final mRef = infoPtr.ref;
    modelInfo = RoarModelInfo(
      id: fromNullableNativeUtf8(mRef.id) ?? '',
      name: fromNullableNativeUtf8(mRef.name) ?? '',
      family: fromNullableNativeUtf8(mRef.family) ?? '',
      license: fromNullableNativeUtf8(mRef.license) ?? '',
      memoryBytes: mRef.memoryBytes,
      fileName: fromNullableNativeUtf8(mRef.fileName) ?? '',
      size: mRef.size,
      sha256: fromNullableNativeUtf8(mRef.sha256) ?? '',
      url: fromNullableNativeUtf8(mRef.url) ?? '',
      gpu: mRef.gpu != 0,
      hints: mRef.hints != 0,
      strict: mRef.strict != 0,
      npu: mRef.npu != 0,
    );
  } finally {
    if (modelPathPtr != nullptr) malloc.free(modelPathPtr);
    if (dspLibDirPtr != nullptr) malloc.free(dspLibDirPtr);
    if (pipelineCacheDirPtr != nullptr) malloc.free(pipelineCacheDirPtr);
    calloc.free(infoPtr);
    calloc.free(engineOut);
    calloc.free(paramsPtr);
  }

  final cmdPort = ReceivePort();
  init.replyPort.send(
    _InitSuccess(
      workerPort: cmdPort.sendPort,
      engineAddress: engine.address,
      modelInfo: modelInfo,
    ),
  );

  cmdPort.listen((message) {
    if (message is _DisposeCmd) {
      bindings.unload(engine);
      init.replyPort.send(const _DisposedAck());
      cmdPort.close();
      return;
    }

    if (message is _RunJobCmd) {
      final reply = _executeJob(bindings, engine, message);
      init.replyPort.send(reply);
      return;
    }

    if (message is _LiveStepCmd) {
      final reply = _executeLiveStep(bindings, engine, message);
      init.replyPort.send(reply);
      return;
    }

    if (message is _LiveReleaseCmd) {
      final live = Pointer<RoarLiveOpaque>.fromAddress(message.liveAddress);
      if (live != nullptr) {
        bindings.liveFree(live);
      }
    }
  });
}

_JobReply _executeJob(
  RoarBindings bindings,
  Pointer<RoarEngineOpaque> engine,
  _RunJobCmd cmd,
) {
  Pointer<Float> samplesPtr = nullptr;
  Pointer<Utf8> hintsPtr = nullptr;
  Pointer<Utf8> langPtr = nullptr;
  final paramsPtr = calloc<RoarTranscribeParamsNative>();
  final resultPtr = calloc<RoarResultNative>();

  try {
    if (cmd.sampleCount > 0 && cmd.transferableAudio != null) {
      final audio = cmd.transferableAudio!.materialize().asFloat32List(
        0,
        cmd.sampleCount,
      );
      samplesPtr = malloc.allocate<Float>(cmd.sampleCount * sizeOf<Float>());
      samplesPtr.asTypedList(cmd.sampleCount).setAll(0, audio);
    }

    bindings.transcribeParamsInit(
      paramsPtr,
      sizeOf<RoarTranscribeParamsNative>(),
    );
    if (cmd.hints != null) {
      hintsPtr = cmd.hints!.toNativeUtf8();
    }
    if (cmd.language != null) {
      langPtr = cmd.language!.toNativeUtf8();
    }
    final pRef = paramsPtr.ref;
    pRef.samples = samplesPtr;
    pRef.sampleCount = cmd.sampleCount;
    pRef.job = cmd.jobId;
    pRef.hints = hintsPtr;
    pRef.language = langPtr;
    pRef.strict = cmd.strict == null ? -1 : (cmd.strict! ? 1 : 0);

    bindings.resultInit(resultPtr, sizeOf<RoarResultNative>());
    final status = bindings.transcribe(engine, paramsPtr, resultPtr);
    if (status != 0) {
      final detail = bindings.lastError().toDartString();
      return _JobReply(
        jobId: cmd.jobId,
        statusCode: status,
        detail: detail,
        routeCode: 0,
        fellBack: false,
        fallbackReasonCode: 0,
        hardwareWaitMs: 0.0,
        firstOutputMs: 0.0,
        totalMs: 0.0,
        stopped: false,
        text: '',
        language: null,
        routeDetail: '',
        audioMs: 0,
        melMs: 0.0,
        encodeMs: 0.0,
        decodeMs: 0.0,
        swapMs: 0.0,
      );
    }

    final rRef = resultPtr.ref;
    return _JobReply(
      jobId: rRef.job,
      statusCode: 0,
      detail: '',
      routeCode: rRef.route,
      fellBack: rRef.fellBack != 0,
      fallbackReasonCode: rRef.fallbackReason,
      hardwareWaitMs: rRef.hardwareWaitMs,
      firstOutputMs: rRef.firstOutputMs,
      totalMs: rRef.totalMs,
      stopped: rRef.stopped != 0,
      text: fromNullableNativeUtf8(rRef.text, allowMalformed: true) ?? '',
      language: fromNullableNativeUtf8(rRef.language, allowMalformed: true),
      routeDetail:
          fromNullableNativeUtf8(rRef.routeDetail, allowMalformed: true) ?? '',
      audioMs: rRef.audioMs,
      melMs: rRef.melMs,
      encodeMs: rRef.encodeMs,
      decodeMs: rRef.decodeMs,
      swapMs: rRef.swapMs,
    );
  } finally {
    bindings.resultFree(resultPtr);
    if (samplesPtr != nullptr) malloc.free(samplesPtr);
    if (hintsPtr != nullptr) malloc.free(hintsPtr);
    if (langPtr != nullptr) malloc.free(langPtr);
    calloc.free(paramsPtr);
    calloc.free(resultPtr);
  }
}

_LiveStepReply _executeLiveStep(
  RoarBindings bindings,
  Pointer<RoarEngineOpaque> engine,
  _LiveStepCmd cmd,
) {
  final live = Pointer<RoarLiveOpaque>.fromAddress(cmd.liveAddress);
  final jobPtr = calloc<RoarLiveJobNative>();
  final updatePtr = calloc<RoarLiveUpdateNative>();
  final paramsPtr = calloc<RoarTranscribeParamsNative>();
  final resultPtr = calloc<RoarResultNative>();
  Pointer<Float> samplesPtr = nullptr;

  try {
    bindings.liveJobInit(jobPtr, sizeOf<RoarLiveJobNative>());
    var ran = false;
    var isFinalPhrase = false;
    var status = 0;
    var detail = '';
    var melMs = 0.0;
    var encodeMs = 0.0;
    var decodeMs = 0.0;
    var totalMs = 0.0;

    if (bindings.liveNext(live, jobPtr) != 0) {
      ran = true;
      final jobRef = jobPtr.ref;
      isFinalPhrase = jobRef.finalPhrase != 0;
      final sampleCount = jobRef.samples;
      if (sampleCount > 0) {
        samplesPtr = malloc.allocate<Float>(sampleCount * sizeOf<Float>());
        final audioStatus = bindings.liveAudio(live, samplesPtr, sampleCount);
        if (audioStatus != 0) {
          status = audioStatus;
          detail = bindings.lastError().toDartString();
        }
      }
      if (status == 0) {
        bindings.transcribeParamsInit(
          paramsPtr,
          sizeOf<RoarTranscribeParamsNative>(),
        );
        final pRef = paramsPtr.ref;
        pRef.samples = samplesPtr;
        pRef.sampleCount = sampleCount;
        pRef.job = cmd.jobId;
        pRef.hints = jobRef.hints;
        pRef.language = jobRef.language;
        pRef.strict = -1;

        bindings.resultInit(resultPtr, sizeOf<RoarResultNative>());
        final txStatus = bindings.transcribe(engine, paramsPtr, resultPtr);
        try {
          final rRef = resultPtr.ref;
          melMs = rRef.melMs;
          encodeMs = rRef.encodeMs;
          decodeMs = rRef.decodeMs;
          totalMs = rRef.totalMs;

          if (txStatus == ErrorKind.cancelled.code) {
            return _LiveStepReply(
              jobId: cmd.jobId,
              statusCode: txStatus,
              detail: bindings.lastError().toDartString(),
              committed: '',
              partial: '',
              language: null,
              changed: false,
              ran: true,
              done: false,
              finalPhrase: isFinalPhrase,
              melMs: melMs,
              encodeMs: encodeMs,
              decodeMs: decodeMs,
              totalMs: totalMs,
            );
          }

          if (txStatus != 0) {
            detail = bindings.lastError().toDartString();
          }
          final textPtr = txStatus == 0 ? rRef.text : nullptr;
          final langPtr = txStatus == 0 ? rRef.language : nullptr;
          final routeCode =
              txStatus == 0 ? rRef.route : bindings.activeRoute(engine);
          final accepted = bindings.liveAccept(
            live,
            textPtr,
            langPtr,
            totalMs,
            routeCode,
          );
          status = (txStatus != 0 && isFinalPhrase) ? txStatus : accepted;
          if (status != 0 && detail.isEmpty) {
            detail = bindings.lastError().toDartString();
          }
        } finally {
          bindings.resultFree(resultPtr);
        }
      }
    }

    bindings.liveUpdateInit(updatePtr, sizeOf<RoarLiveUpdateNative>());
    final textStatus = bindings.liveText(live, updatePtr);
    if (textStatus != 0 && status == 0) {
      status = textStatus;
      detail = bindings.lastError().toDartString();
    }
    final uRef = updatePtr.ref;
    final committed =
        fromNullableNativeUtf8(uRef.committed, allowMalformed: true) ?? '';
    final partial =
        fromNullableNativeUtf8(uRef.partial, allowMalformed: true) ?? '';
    final language = fromNullableNativeUtf8(
      uRef.language,
      allowMalformed: true,
    );

    return _LiveStepReply(
      jobId: cmd.jobId,
      statusCode: status,
      detail: detail,
      committed: committed,
      partial: partial,
      language: language,
      changed: uRef.changed != 0,
      ran: ran,
      done: uRef.done != 0,
      finalPhrase: isFinalPhrase,
      melMs: melMs,
      encodeMs: encodeMs,
      decodeMs: decodeMs,
      totalMs: totalMs,
    );
  } finally {
    if (samplesPtr != nullptr) malloc.free(samplesPtr);
    calloc.free(resultPtr);
    calloc.free(paramsPtr);
    calloc.free(updatePtr);
    calloc.free(jobPtr);
  }
}
