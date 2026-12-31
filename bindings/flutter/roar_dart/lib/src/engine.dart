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

part 'engine/worker.dart';

/// Asynchronous speech-to-text engine implementing the Draft 7 shared engine contract.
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
    required int engineAddress,
    required this.modelInfo,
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
       _engineAddress = engineAddress;

  static Future<RoarEngine> openModel(
    StoredModel model, {
    RoarLibrary? library,
    Route route = Route.auto,
    int threads = 0,
    bool lowPriority = true,
    int npuWaitMs = 250,
    String? dspLibDir,
    String? pipelineCacheDir,
    bool disableVulkan = false,
    Set<Route> skipRoutes = const <Route>{},
  }) {
    return _loadInternal(
      RoarOptions.forModel(
        model,
        route: route,
        threads: threads,
        lowPriority: lowPriority,
        npuWaitMs: npuWaitMs,
        dspLibDir: dspLibDir,
        pipelineCacheDir: pipelineCacheDir,
        disableVulkan: disableVulkan,
        skipRoutes: skipRoutes,
      ),
      library: library,
      storedModel: model,
    );
  }

  static Future<RoarEngine> load(
    RoarOptions options, {
    RoarLibrary? library,
  }) => _loadInternal(options, library: library);

  static void verifyModel(String modelPath, {RoarLibrary? library}) {
    final lib = library ?? RoarLibrary.open();
    lib.verifyModel(modelPath);
  }

  static bool isSupported(
    Route route, {
    String? dspLibDir,
    RoarLibrary? library,
  }) {
    final lib = library ?? RoarLibrary.open();
    return lib.isSupported(route, dspLibDir: dspLibDir);
  }

  static int nextJob({RoarLibrary? library}) {
    final lib = library ?? RoarLibrary.open();
    return lib.nextJob();
  }

  static Future<RoarEngine> _loadInternal(
    RoarOptions options, {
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
    var skipRoutesMask = 0;
    for (final r in options.skipRoutes) {
      if (r == Route.auto) {
        throw RoarException(
          ErrorKind.invalidUse,
          'skipRoutes must not contain Route.auto',
        );
      }
      skipRoutesMask |= 1 << r.code;
    }
    if (options.route != Route.auto) {
      skipRoutesMask = 0;
    } else if (skipRoutesMask == ((1 << Route.npu.code) | (1 << Route.gpu.code) | (1 << Route.cpu.code))) {
      throw RoarException(
        ErrorKind.invalidUse,
        'skipRoutes cannot skip all routes under Route.auto',
      );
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
          routeCode: options.route.code,
          threads: options.threads,
          lowPriority: options.lowPriority,
          npuWaitMs: options.npuWaitMs,
          dspLibDir: options.dspLibDir,
          pipelineCacheDir: options.pipelineCacheDir,
          strict: options.strict,
          disableVulkan: options.disableVulkan,
          skipRoutesMask: skipRoutesMask,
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
      final kind = ErrorKind.fromCode(reply.statusCode);
      if (kind == ErrorKind.cancelled) {
        throw RoarCancelledException(reply.detail);
      }
      throw RoarException(kind, reply.detail);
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
      engineAddress: success.engineAddress,
      modelInfo: success.modelInfo,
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

  RoarLibrary get library => _library;
  final RoarModelInfo modelInfo;
  final StoredModel? storedModel;

  int _engineAddress;
  bool _disposed = false;
  bool _disposeSent = false;
  bool _workerDead = false;
  Completer<void>? _disposeCompleter;

  _PendingTask? _activeJob;
  final Queue<_PendingTask> _queue = Queue<_PendingTask>();

  bool get isDisposed => _disposed;

  Route get route {
    final addr = _engineAddress;
    if (addr == 0) {
      return Route.cpu;
    }
    return Route.fromCode(
      _library.bindings.activeRoute(
        Pointer<RoarEngineOpaque>.fromAddress(addr),
      ),
    );
  }

  bool get isHardwareYielded {
    final addr = _engineAddress;
    if (addr == 0) {
      return false;
    }
    return _library.bindings.isHardwareYielded(
          Pointer<RoarEngineOpaque>.fromAddress(addr),
        ) !=
        0;
  }

  void cancel([int job = currentJob]) {
    final addr = _engineAddress;
    if (addr != 0) {
      _library.bindings.cancel(
        Pointer<RoarEngineOpaque>.fromAddress(addr),
        job,
      );
    }
  }

  bool yieldHardware({int timeoutMs = 1000}) {
    final addr = _engineAddress;
    if (addr == 0) {
      throw RoarException(ErrorKind.invalidUse, 'engine is disposed');
    }
    final status = _library.bindings.yieldHardware(
      Pointer<RoarEngineOpaque>.fromAddress(addr),
      timeoutMs,
    );
    if (status == 0) {
      return true;
    }
    if (status == ErrorKind.timeout.code) {
      return false;
    }
    throw RoarException(
      ErrorKind.fromCode(status),
      _library.lastError(),
    );
  }

  void resumeHardware() {
    final addr = _engineAddress;
    if (addr == 0) {
      throw RoarException(ErrorKind.invalidUse, 'engine is disposed');
    }
    final status = _library.bindings.resumeHardware(
      Pointer<RoarEngineOpaque>.fromAddress(addr),
    );
    if (status != 0) {
      throw RoarException(
        ErrorKind.fromCode(status),
        _library.lastError(),
      );
    }
  }

  Future<TranscribeResult> transcribe(
    Float32List samples, {
    int? job,
    String? hints,
    String? language,
    bool? strict,
    RoarCancelToken? cancelToken,
  }) {
    return _enqueue(
      samples: samples,
      jobId: job ?? _library.nextJob(),
      strict: strict,
      hints: hints,
      language: language,
      cancelToken: cancelToken,
    );
  }

  Future<TranscribeResult> transcribeFile(
    String wavPath, {
    StoredModel? storedModel,
    RoarModelInfo? model,
    String? modelId,
    bool? strict,
    bool? acceptsHints,
    String? hints,
    String? language,
    int? job,
    RoarCancelToken? cancelToken,
  }) async {
    if (_disposed) {
      throw RoarException(ErrorKind.invalidUse, 'RoarEngine has been disposed');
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
        strict ?? resolvedModel?.strict ?? effectiveStored?.strict ?? modelInfo.strict;
    final effectiveAcceptsHints =
        acceptsHints ?? resolvedModel?.hints ?? effectiveStored?.hints ?? modelInfo.hints;

    if (cancelToken != null && cancelToken.isCancelled) {
      throw RoarCancelledException('cancelled before start');
    }

    final bytes = await File(wavPath).readAsBytes();
    if (cancelToken != null && cancelToken.isCancelled) {
      throw RoarCancelledException('cancelled before start');
    }

    final samples = _library.readWav(bytes);
    final effectiveHints = (effectiveAcceptsHints && hints != null)
        ? hints
        : null;
    return transcribe(
      samples,
      job: job,
      strict: effectiveStrict,
      hints: effectiveHints,
      language: language,
      cancelToken: cancelToken,
    );
  }

  Future<TranscribeResult> _enqueue({
    required Float32List samples,
    required int jobId,
    required bool? strict,
    required String? hints,
    required String? language,
    required RoarCancelToken? cancelToken,
  }) async {
    if (_disposed) {
      throw RoarException(ErrorKind.invalidUse, 'RoarEngine has been disposed');
    }
    if (hints != null) {
      assertNoInteriorNul(hints, 'hints');
    }
    if (language != null) {
      assertNoInteriorNul(language, 'language');
    }
    if (cancelToken != null && cancelToken.isCancelled) {
      throw RoarCancelledException('cancelled before start');
    }

    final transferableAudio = samples.isEmpty
        ? null
        : TransferableTypedData.fromList([samples]);
    final completer = Completer<TranscribeResult>();
    final task = _PendingTranscribeTask(
      jobId: jobId,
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
        _onJobCancelRequested(task);
      }

      task.cancelListener = onCancel;
      cancelToken.addListener(onCancel);
    }

    if (_activeJob == null) {
      _dispatch(task);
    } else {
      _queue.addLast(task);
    }

    return completer.future;
  }

  @internal
  Future<RoarLiveStepResult> runLiveStep({
    required int liveAddress,
    RoarCancelToken? cancelToken,
  }) async {
    if (_disposed) {
      throw RoarException(ErrorKind.invalidUse, 'RoarEngine has been disposed');
    }
    if (cancelToken != null && cancelToken.isCancelled) {
      throw RoarCancelledException('cancelled before start');
    }

    final jobId = _library.nextJob();
    final completer = Completer<RoarLiveStepResult>();
    final task = _PendingLiveStepTask(
      jobId: jobId,
      liveAddress: liveAddress,
      cancelToken: cancelToken,
      completer: completer,
    );

    if (cancelToken != null) {
      void onCancel() {
        _onJobCancelRequested(task);
      }

      task.cancelListener = onCancel;
      cancelToken.addListener(onCancel);
    }

    if (_activeJob == null) {
      _dispatch(task);
    } else {
      _queue.addLast(task);
    }

    return completer.future;
  }

  @internal
  bool releaseLive(int liveAddress) {
    if (_disposeSent || _workerDead) {
      return false;
    }
    _workerPort.send(_LiveReleaseCmd(liveAddress));
    return true;
  }

  void _onJobCancelRequested(_PendingTask job) {
    if (job.isCompleted) {
      return;
    }
    if (identical(_activeJob, job)) {
      cancel(job.jobId);
      return;
    }
    if (_queue.remove(job)) {
      job.detachCancelListener();
      job.completeError(RoarCancelledException('cancelled while queued'));
    }
  }

  void _dispatch(_PendingTask job) {
    _activeJob = job;
    switch (job) {
      case _PendingTranscribeTask():
        _workerPort.send(
          _RunJobCmd(
            jobId: job.jobId,
            strict: job.strict,
            transferableAudio: job.transferableAudio,
            sampleCount: job.sampleCount,
            hints: job.hints,
            language: job.language,
          ),
        );
      case _PendingLiveStepTask():
        _workerPort.send(
          _LiveStepCmd(jobId: job.jobId, liveAddress: job.liveAddress),
        );
    }
  }

  void _onWorkerMessage(Object? message) {
    if (message is _JobReply) {
      final job = _activeJob;
      _activeJob = null;
      if (job is _PendingTranscribeTask) {
        job.detachCancelListener();
        if (!job.completer.isCompleted) {
          if (message.statusCode == 0) {
            job.completer.complete(
              TranscribeResult(
                job: message.jobId,
                route: Route.fromCode(message.routeCode),
                fellBack: message.fellBack,
                fallbackReason: message.fallbackReasonCode == 0
                    ? null
                    : HardwareReason.fromCode(message.fallbackReasonCode),
                hardwareWaitMs: message.hardwareWaitMs,
                firstOutputMs: message.firstOutputMs,
                totalMs: message.totalMs,
                stopped: message.stopped,
                text: message.text,
                language: message.language,
                routeDetail: message.routeDetail,
                audioMs: message.audioMs,
                melMs: message.melMs,
                encodeMs: message.encodeMs,
                decodeMs: message.decodeMs,
                swapMs: message.swapMs,
              ),
            );
          } else if (message.statusCode == ErrorKind.cancelled.code) {
            job.completer.completeError(RoarCancelledException(message.detail));
          } else {
            job.completer.completeError(
              RoarException(
                ErrorKind.fromCode(message.statusCode),
                message.detail,
              ),
            );
          }
        }
      }

      if (_disposed) {
        _sendDisposeToWorker();
      } else if (_queue.isNotEmpty) {
        _dispatch(_queue.removeFirst());
      }
      return;
    }

    if (message is _LiveStepReply) {
      final job = _activeJob;
      _activeJob = null;
      if (job is _PendingLiveStepTask) {
        job.detachCancelListener();
        if (!job.completer.isCompleted) {
          if (message.statusCode == 0) {
            job.completer.complete(
              RoarLiveStepResult(
                statusCode: 0,
                detail: message.detail,
                committed: message.committed,
                partial: message.partial,
                language: message.language,
                changed: message.changed,
                ran: message.ran,
                done: message.done,
                finalPhrase: message.finalPhrase,
                timings: RoarTimings(
                  melMs: message.melMs,
                  encodeMs: message.encodeMs,
                  decodeMs: message.decodeMs,
                  totalMs: message.totalMs,
                ),
              ),
            );
          } else if (message.statusCode == ErrorKind.cancelled.code) {
            job.completer.completeError(RoarCancelledException(message.detail));
          } else {
            job.completer.completeError(
              RoarException(
                ErrorKind.fromCode(message.statusCode),
                message.detail,
              ),
            );
          }
        }
      }

      if (_disposed) {
        _sendDisposeToWorker();
      } else if (_queue.isNotEmpty) {
        _dispatch(_queue.removeFirst());
      }
      return;
    }

    if (message is _DisposedAck) {
      _finishDisposal();
    }
  }

  Future<void> dispose() {
    if (_disposeCompleter != null) {
      return _disposeCompleter!.future;
    }
    _disposed = true;
    final completer = Completer<void>();
    _disposeCompleter = completer;

    while (_queue.isNotEmpty) {
      final job = _queue.removeFirst();
      job.detachCancelListener();
      if (!job.isCompleted) {
        job.completeError(RoarCancelledException('engine disposed while queued'));
      }
    }

    if (_workerDead) {
      _finishDisposal();
      return completer.future;
    }

    if (_activeJob != null) {
      cancel(currentJob);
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
    _engineAddress = 0;
    _workerPort.send(const _DisposeCmd());
  }

  void _handleWorkerDeath(String reason) {
    if (_workerDead) {
      return;
    }
    _workerDead = true;
    _disposed = true;
    _engineAddress = 0;

    final active = _activeJob;
    _activeJob = null;
    if (active != null) {
      active.detachCancelListener();
      if (!active.isCompleted) {
        active.completeError(StateError(reason));
      }
    }

    while (_queue.isNotEmpty) {
      final job = _queue.removeFirst();
      job.detachCancelListener();
      if (!job.isCompleted) {
        job.completeError(StateError(reason));
      }
    }

    _finishDisposal();
  }

  void _finishDisposal() {
    _engineAddress = 0;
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

  @visibleForTesting
  void killWorkerForTesting() {
    _isolate.kill(priority: Isolate.immediate);
  }
}

@internal
final class RoarLiveStepResult {
  const RoarLiveStepResult({
    required this.statusCode,
    required this.detail,
    required this.committed,
    required this.partial,
    required this.language,
    required this.changed,
    required this.ran,
    required this.done,
    required this.finalPhrase,
    required this.timings,
  });

  final int statusCode;
  final String detail;
  final String committed;
  final String partial;
  final String? language;
  final bool changed;
  final bool ran;
  final bool done;
  final bool finalPhrase;
  final RoarTimings timings;
}

Future<TranscribeResult> transcribeFile(
  String wavPath, {
  String? modelPath,
  StoredModel? storedModel,
  RoarLibrary? library,
  RoarModelInfo? model,
  String? modelId,
  Route route = Route.auto,
  int threads = 0,
  bool lowPriority = true,
  int npuWaitMs = 250,
  String? dspLibDir,
  String? pipelineCacheDir,
  bool disableVulkan = false,
  bool? strict,
  bool? acceptsHints,
  String? hints,
  String? language,
  int? job,
  RoarCancelToken? cancelToken,
}) async {
  final resolvedPath = storedModel?.path ?? modelPath;
  if (resolvedPath == null || resolvedPath.isEmpty) {
    throw ArgumentError('Provide either storedModel or a non-empty modelPath');
  }
  if (cancelToken != null && cancelToken.isCancelled) {
    throw RoarCancelledException('cancelled before start');
  }
  final engine = storedModel != null
      ? await RoarEngine.openModel(
          storedModel,
          library: library,
          route: route,
          threads: threads,
          lowPriority: lowPriority,
          npuWaitMs: npuWaitMs,
          dspLibDir: dspLibDir,
          pipelineCacheDir: pipelineCacheDir,
          disableVulkan: disableVulkan,
        )
      : await RoarEngine.load(
          RoarOptions(
            modelPath: resolvedPath,
            route: route,
            threads: threads,
            lowPriority: lowPriority,
            npuWaitMs: npuWaitMs,
            dspLibDir: dspLibDir,
            pipelineCacheDir: pipelineCacheDir,
            strict: strict,
            disableVulkan: disableVulkan,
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
      job: job,
      cancelToken: cancelToken,
    );
  } finally {
    await engine.dispose();
  }
}
