import 'dart:async';
import 'dart:collection';
import 'dart:ffi';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'library.dart';
import 'model_store.dart';
import 'native_structs.dart';
import 'raw_bindings.dart';
import 'types.dart';
import 'utf8_utils.dart';

/// Asynchronous speech-to-text engine backed by a dedicated long-lived worker
/// [Isolate].
///
/// The worker isolate owns the native `roar_engine` and `roar_canceller`
/// handles and runs blocking C transcription calls off the calling isolate so
/// UI timers and event loops remain responsive.
///
/// - Audio is sent across isolates with [TransferableTypedData].
/// - Queued jobs run strictly in FIFO order; cancelling a queued job completes
///   immediately without ever entering C.
/// - Cancelling the currently running job invokes `roar_cancel` directly from
///   the calling isolate on the shared native canceller address.
/// - [dispose] cancels any in-flight job, waits for the worker to finish it,
///   then frees the engine and canceller. Calling [dispose] multiple times is
///   safe.
/// - If the worker isolate dies unexpectedly, all pending futures complete
///   with a [StateError].
final class RoarEngine {
  RoarEngine._({
    required RoarLibrary library,
    required Isolate isolate,
    required SendPort workerPort,
    required ReceivePort responsePort,
    required ReceivePort exitPort,
    required ReceivePort errorPort,
    required StreamSubscription<Object?> responseSub,
    required StreamSubscription<Object?> exitSub,
    required StreamSubscription<Object?> errorSub,
    required int cancellerAddress,
    required this.backend,
    required this.decoderBackend,
    this.storedModel,
  }) : _library = library,
       _isolate = isolate,
       _workerPort = workerPort,
       _responsePort = responsePort,
       _exitPort = exitPort,
       _errorPort = errorPort,
       _responseSub = responseSub,
       _exitSub = exitSub,
       _errorSub = errorSub,
       _cancellerAddress = cancellerAddress;

  /// Loads a [StoredModel] returned by [ModelStore.ensureModel] on a dedicated
  /// worker isolate, attaching its `strict` and `hints` flags to the engine so
  /// [transcribeFile] and [DictationSession] inherit them automatically.
  static Future<RoarEngine> openModel(
    StoredModel model, {
    RoarLibrary? library,
    RoarBackend backend = RoarBackend.auto,
    int threads = 4,
    RoarBackend decoderBackend = RoarBackend.auto,
    String? dspLibDir,
    String? pipelineCacheDir,
    bool lowPriority = false,
  }) {
    return _loadInternal(
      RoarEngineOptions.forModel(
        model,
        backend: backend,
        threads: threads,
        decoderBackend: decoderBackend,
        dspLibDir: dspLibDir,
        pipelineCacheDir: pipelineCacheDir,
        lowPriority: lowPriority,
      ),
      library: library,
      storedModel: model,
    );
  }

  /// Loads a Roar model on a dedicated worker isolate.
  ///
  /// Uses [library] if provided, or opens one via [RoarLibrary.open].
  /// Rejects interior NUL bytes in [options] strings before spawning.
  static Future<RoarEngine> load(
    RoarEngineOptions options, {
    RoarLibrary? library,
  }) => _loadInternal(options, library: library);

  static Future<RoarEngine> _loadInternal(
    RoarEngineOptions options, {
    RoarLibrary? library,
    StoredModel? storedModel,
  }) async {
    assertNoInteriorNul(options.modelPath, 'modelPath');
    if (options.dspLibDir != null) {
      assertNoInteriorNul(options.dspLibDir!, 'dspLibDir');
    }
    if (options.pipelineCacheDir != null) {
      assertNoInteriorNul(options.pipelineCacheDir!, 'pipelineCacheDir');
    }

    final lib = library ?? RoarLibrary.open();
    final responsePort = ReceivePort();
    final exitPort = ReceivePort();
    final errorPort = ReceivePort();

    final initCompleter = Completer<_InitReply>();
    RoarEngine? liveEngine;

    void onDeath(String reason) {
      final engine = liveEngine;
      if (engine != null) {
        engine._handleWorkerDeath(reason);
      } else if (!initCompleter.isCompleted) {
        initCompleter.completeError(StateError(reason));
      }
    }

    final responseSub = responsePort.listen((message) {
      final engine = liveEngine;
      if (engine != null) {
        engine._onWorkerMessage(message);
      } else if (message is _InitReply && !initCompleter.isCompleted) {
        initCompleter.complete(message);
      }
    });
    final errorSub = errorPort.listen((_) {
      onDeath('Roar worker isolate crashed');
    });
    final exitSub = exitPort.listen((_) {
      onDeath('Roar worker isolate exited unexpectedly');
    });

    Future<void> cleanupPorts() async {
      await responseSub.cancel();
      await exitSub.cancel();
      await errorSub.cancel();
      responsePort.close();
      exitPort.close();
      errorPort.close();
    }

    final Isolate isolate;
    try {
      isolate = await Isolate.spawn(
        _workerMain,
        _WorkerInit(
          libraryPath: lib.libraryPath,
          modelPath: options.modelPath,
          backendCode: options.backend.code,
          threads: options.threads,
          decoderBackendCode: options.decoderBackend.code,
          dspLibDir: options.dspLibDir,
          pipelineCacheDir: options.pipelineCacheDir,
          lowPriority: options.lowPriority,
          replyPort: responsePort.sendPort,
        ),
        onExit: exitPort.sendPort,
        onError: errorPort.sendPort,
        errorsAreFatal: true,
        debugName: 'roar_engine_worker',
      );
    } catch (_) {
      await cleanupPorts();
      rethrow;
    }

    final _InitReply reply;
    try {
      reply = await initCompleter.future;
    } catch (_) {
      await cleanupPorts();
      isolate.kill(priority: Isolate.immediate);
      rethrow;
    }

    if (reply is _InitFailure) {
      await cleanupPorts();
      final status = RoarStatus.fromCode(reply.statusCode);
      if (status == RoarStatus.cancelled) {
        throw RoarCancelledException(reply.detail);
      }
      throw RoarException(status, reply.detail);
    }

    final success = reply as _InitSuccess;
    final engine = RoarEngine._(
      library: lib,
      isolate: isolate,
      workerPort: success.workerPort,
      responsePort: responsePort,
      exitPort: exitPort,
      errorPort: errorPort,
      responseSub: responseSub,
      exitSub: exitSub,
      errorSub: errorSub,
      cancellerAddress: success.cancellerAddress,
      backend: RoarBackend.fromCode(success.backendCode),
      decoderBackend: RoarBackend.fromCode(success.decoderBackendCode),
      storedModel: storedModel,
    );
    liveEngine = engine;
    return engine;
  }

  final RoarLibrary _library;
  final Isolate _isolate;
  final SendPort _workerPort;
  final ReceivePort _responsePort;
  final ReceivePort _exitPort;
  final ReceivePort _errorPort;
  final StreamSubscription<Object?> _responseSub;
  final StreamSubscription<Object?> _exitSub;
  final StreamSubscription<Object?> _errorSub;

  /// Native library opened for this engine.
  RoarLibrary get library => _library;

  /// Actual encoder backend loaded by Roar (`roar_engine_backend`).
  final RoarBackend backend;

  /// Actual decoder backend loaded by Roar (`roar_engine_decoder_backend`).
  final RoarBackend decoderBackend;

  /// Optional [StoredModel] this engine was opened with via [RoarEngine.openModel].
  final StoredModel? storedModel;

  int _cancellerAddress;
  int _nextJobId = 1;
  bool _disposed = false;
  bool _disposeSent = false;
  bool _workerDead = false;
  Completer<void>? _disposeCompleter;

  _PendingJob? _activeJob;
  final Queue<_PendingJob> _queue = Queue<_PendingJob>();

  /// Whether [dispose] has been called or the worker has terminated.
  bool get isDisposed => _disposed;

  /// Transcribes a single audio piece (at most 30 seconds /
  /// [roarMaxPieceSamples] samples at 16 kHz mono).
  ///
  /// Passing more than 30 seconds of audio silently loses speech; use
  /// [transcribeLong] for longer recordings.
  Future<Transcript> transcribe(
    Float32List samples, {
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) {
    return _enqueue(
      samples: samples,
      isLong: false,
      strict: false,
      hints: hints,
      language: language,
      cancelToken: cancelToken,
    );
  }

  /// Transcribes an audio recording of any length by splitting and merging
  /// pieces (`roar_transcribe_long`).
  Future<Transcript> transcribeLong(
    Float32List samples, {
    bool strict = false,
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) {
    return _enqueue(
      samples: samples,
      isLong: true,
      strict: strict,
      hints: hints,
      language: language,
      cancelToken: cancelToken,
    );
  }

  /// Reads a 16 kHz mono WAV file at [wavPath] and transcribes it.
  ///
  /// Audio up to 30 seconds ([roarMaxPieceSamples] samples) uses single-piece
  /// [transcribe]; longer audio uses [transcribeLong].
  ///
  /// Speech-detection strictness and hint support come from [storedModel],
  /// [model], [modelId] (looked up in the C catalog), or [RoarEngine.storedModel]
  /// (when loaded with [RoarEngine.openModel]). For custom models, set [strict]
  /// (defaults to `false`) and [acceptsHints] (defaults to `true`). Hints are
  /// omitted automatically for models that do not take them.
  Future<Transcript> transcribeFile(
    String wavPath, {
    StoredModel? storedModel,
    RoarModelInfo? model,
    String? modelId,
    bool? strict,
    bool? acceptsHints,
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) async {
    if (_disposed) {
      throw StateError('RoarEngine has been disposed');
    }
    assertNoInteriorNul(wavPath, 'wavPath');
    if (modelId != null) {
      assertNoInteriorNul(modelId, 'modelId');
    }
    if (hints != null) {
      assertNoInteriorNul(hints, 'hints');
    }
    if (language != null) {
      assertNoInteriorNul(language, 'language');
    }

    final RoarModelInfo? resolvedModel =
        model ?? (modelId != null ? _library.findModel(modelId) : null);
    final effectiveStored = storedModel ?? this.storedModel;
    final effectiveStrict =
        strict ?? resolvedModel?.strict ?? effectiveStored?.strict ?? false;
    final effectiveAcceptsHints =
        acceptsHints ?? resolvedModel?.hints ?? effectiveStored?.hints ?? true;

    if (cancelToken != null && cancelToken.isCancelled) {
      throw const RoarCancelledException('cancelled before start');
    }

    final bytes = await File(wavPath).readAsBytes();
    if (cancelToken != null && cancelToken.isCancelled) {
      throw const RoarCancelledException('cancelled before start');
    }

    final samples = _library.readWav(bytes);
    final effectiveHints = (effectiveAcceptsHints && hints != null)
        ? hints
        : null;
    if (samples.length <= roarMaxPieceSamples) {
      return transcribe(
        samples,
        hints: effectiveHints,
        language: language,
        cancelToken: cancelToken,
      );
    }
    return transcribeLong(
      samples,
      strict: effectiveStrict,
      hints: effectiveHints,
      language: language,
      cancelToken: cancelToken,
    );
  }

  Future<Transcript> _enqueue({
    required Float32List samples,
    required bool isLong,
    required bool strict,
    required String? hints,
    required String? language,
    required RoarCancelToken? cancelToken,
  }) async {
    if (_disposed) {
      throw StateError('RoarEngine has been disposed');
    }
    if (hints != null) {
      assertNoInteriorNul(hints, 'hints');
    }
    if (language != null) {
      assertNoInteriorNul(language, 'language');
    }
    if (cancelToken != null && cancelToken.isCancelled) {
      throw const RoarCancelledException('cancelled before start');
    }

    final jobId = _nextJobId++;
    // Snapshot the caller's audio immediately at enqueue so reusing/mutating
    // the Float32List while this job is queued cannot alter what C transcribes.
    final transferableAudio = samples.isEmpty
        ? null
        : TransferableTypedData.fromList([samples]);
    final completer = Completer<Transcript>();
    final job = _PendingJob(
      jobId: jobId,
      isLong: isLong,
      strict: strict,
      transferableAudio: transferableAudio,
      sampleCount: samples.length,
      hints: hints,
      language: language,
      cancelToken: cancelToken,
      completer: completer,
    );

    if (cancelToken != null) {
      void onCancel() {
        _onJobCancelRequested(job);
      }

      job.cancelListener = onCancel;
      cancelToken.addListener(onCancel);
    }

    if (_activeJob == null) {
      _dispatch(job);
    } else {
      _queue.addLast(job);
    }

    return completer.future;
  }

  void _onJobCancelRequested(_PendingJob job) {
    if (job.completer.isCompleted) {
      return;
    }
    if (identical(_activeJob, job)) {
      _cancelActiveNative(job.jobId);
      return;
    }
    if (_queue.remove(job)) {
      job.detachCancelListener();
      job.completer.completeError(
        const RoarCancelledException('cancelled while queued'),
      );
    }
  }

  void _cancelActiveNative(int jobId) {
    final addr = _cancellerAddress;
    if (addr != 0) {
      _library.bindings.cancel(
        Pointer<RoarCancellerOpaque>.fromAddress(addr),
        jobId,
      );
    }
  }

  void _dispatch(_PendingJob job) {
    _activeJob = job;
    _workerPort.send(
      _RunJobCmd(
        jobId: job.jobId,
        isLong: job.isLong,
        strict: job.strict,
        transferableAudio: job.transferableAudio,
        sampleCount: job.sampleCount,
        hints: job.hints,
        language: job.language,
      ),
    );
  }

  void _onWorkerMessage(Object? message) {
    if (message is _JobReply) {
      final job = _activeJob;
      _activeJob = null;
      if (job != null) {
        job.detachCancelListener();
        if (!job.completer.isCompleted) {
          final status = RoarStatus.fromCode(message.statusCode);
          if (status == RoarStatus.ok) {
            job.completer.complete(
              Transcript(
                text: message.text ?? '',
                language: message.language,
                detail: message.detail,
                timings: RoarTimings(
                  melMs: message.melMs,
                  encodeMs: message.encodeMs,
                  decodeMs: message.decodeMs,
                  totalMs: message.totalMs,
                ),
              ),
            );
          } else if (status == RoarStatus.cancelled) {
            job.completer.completeError(RoarCancelledException(message.detail));
          } else {
            job.completer.completeError(RoarException(status, message.detail));
          }
        }
      }

      if (_disposed) {
        _sendDisposeToWorker();
      } else if (_queue.isNotEmpty) {
        final next = _queue.removeFirst();
        _dispatch(next);
      }
      return;
    }

    if (message is _DisposedAck) {
      _finishDisposal();
    }
  }

  /// Cancels any active or queued jobs, waits for the worker to finish any
  /// in-flight C call, frees the native engine and canceller, and stops the
  /// worker isolate.
  ///
  /// Safe to call multiple times.
  Future<void> dispose() {
    if (_disposeCompleter != null) {
      return _disposeCompleter!.future;
    }
    _disposed = true;
    final completer = Completer<void>();
    _disposeCompleter = completer;

    // Immediately cancel all queued jobs so they never enter C.
    while (_queue.isNotEmpty) {
      final job = _queue.removeFirst();
      job.detachCancelListener();
      if (!job.completer.isCompleted) {
        job.completer.completeError(
          const RoarCancelledException('engine disposed while queued'),
        );
      }
    }

    if (_workerDead) {
      _finishDisposal();
      return completer.future;
    }

    final active = _activeJob;
    if (active != null) {
      // Cancel in-flight C call; _onWorkerMessage will send _DisposeCmd once it returns.
      _cancelActiveNative(active.jobId);
    } else {
      _sendDisposeToWorker();
    }
    return completer.future;
  }

  void _sendDisposeToWorker() {
    if (_disposeSent || _workerDead) {
      return;
    }
    _disposeSent = true;
    // Clear canceller address BEFORE telling the worker to free it.
    _cancellerAddress = 0;
    _workerPort.send(const _DisposeCmd());
  }

  void _handleWorkerDeath(String reason) {
    if (_workerDead) {
      return;
    }
    _workerDead = true;
    _disposed = true;
    _cancellerAddress = 0;

    final active = _activeJob;
    _activeJob = null;
    if (active != null) {
      active.detachCancelListener();
      if (!active.completer.isCompleted) {
        active.completer.completeError(StateError(reason));
      }
    }

    while (_queue.isNotEmpty) {
      final job = _queue.removeFirst();
      job.detachCancelListener();
      if (!job.completer.isCompleted) {
        job.completer.completeError(StateError(reason));
      }
    }

    _finishDisposal();
  }

  void _finishDisposal() {
    _cancellerAddress = 0;
    unawaited(_responseSub.cancel());
    unawaited(_errorSub.cancel());
    unawaited(_exitSub.cancel());
    _responsePort.close();
    _errorPort.close();
    _exitPort.close();
    final completer = _disposeCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.complete();
    }
  }

  /// Force-kills the worker isolate to test abnormal termination recovery.
  @visibleForTesting
  void killWorkerForTesting() {
    _isolate.kill(priority: Isolate.immediate);
  }
}

/// One-call helper that loads a temporary [RoarEngine] for [storedModel] or
/// [modelPath], transcribes the 16 kHz mono WAV file at [wavPath], and disposes
/// the engine.
///
/// Provide either [storedModel] (preferred, from [ModelStore.ensureModel], so
/// `strict` and `hints` match the file automatically) or [modelPath] (with
/// optional [model] / [modelId] or custom [strict] / [acceptsHints]).
///
/// Audio up to 30 seconds uses single-piece transcription; longer recordings use
/// long-form splitting and merging. For transcribing multiple files, load one
/// [RoarEngine] (via [RoarEngine.openModel] or [RoarEngine.load]) and call
/// [RoarEngine.transcribeFile] to avoid reloading the model each time.
Future<Transcript> transcribeFile(
  String wavPath, {
  String? modelPath,
  StoredModel? storedModel,
  RoarLibrary? library,
  RoarModelInfo? model,
  String? modelId,
  RoarBackend backend = RoarBackend.auto,
  int threads = 4,
  RoarBackend decoderBackend = RoarBackend.auto,
  String? dspLibDir,
  String? pipelineCacheDir,
  bool lowPriority = false,
  bool? strict,
  bool? acceptsHints,
  String? hints,
  String? language,
  RoarCancelToken? cancelToken,
}) async {
  final resolvedPath = storedModel?.path ?? modelPath;
  if (resolvedPath == null || resolvedPath.isEmpty) {
    throw ArgumentError('Provide either storedModel or a non-empty modelPath');
  }
  if (cancelToken != null && cancelToken.isCancelled) {
    throw const RoarCancelledException('cancelled before start');
  }
  final engine = storedModel != null
      ? await RoarEngine.openModel(
          storedModel,
          library: library,
          backend: backend,
          threads: threads,
          decoderBackend: decoderBackend,
          dspLibDir: dspLibDir,
          pipelineCacheDir: pipelineCacheDir,
          lowPriority: lowPriority,
        )
      : await RoarEngine.load(
          RoarEngineOptions(
            modelPath: resolvedPath,
            backend: backend,
            threads: threads,
            decoderBackend: decoderBackend,
            dspLibDir: dspLibDir,
            pipelineCacheDir: pipelineCacheDir,
            lowPriority: lowPriority,
          ),
          library: library,
        );
  try {
    return await engine.transcribeFile(
      wavPath,
      storedModel: storedModel,
      model: model,
      modelId: modelId,
      strict: strict,
      acceptsHints: acceptsHints,
      hints: hints,
      language: language,
      cancelToken: cancelToken,
    );
  } finally {
    await engine.dispose();
  }
}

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
