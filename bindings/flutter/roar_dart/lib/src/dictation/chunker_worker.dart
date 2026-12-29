part of '../dictation.dart';

final class _ChunkerInit {
  const _ChunkerInit({
    required this.libraryPath,
    required this.rate,
    required this.minMs,
    required this.maxMs,
    required this.pauseMs,
    required this.fallbackWindowMs,
    required this.fallbackOverlapMs,
    required this.voiceRms,
    required this.replyPort,
  });

  final String libraryPath;
  final int? rate;
  final int? minMs;
  final int? maxMs;
  final int? pauseMs;
  final int? fallbackWindowMs;
  final int? fallbackOverlapMs;
  final double? voiceRms;
  final SendPort replyPort;
}

final class _ChunkerReadyMsg {
  const _ChunkerReadyMsg(this.cmdPort);
  final SendPort cmdPort;
}

final class _ChunkerErrorMsg {
  const _ChunkerErrorMsg(this.statusCode, this.detail);
  final int statusCode;
  final String? detail;
}

final class _ChunkerMutedMsg {
  const _ChunkerMutedMsg();
}

final class _ChunkerBlockMsg {
  const _ChunkerBlockMsg({
    required this.level,
    required this.elapsedMs,
    this.piece,
    this.pieceAudio,
    this.pieceAudioLen = 0,
  });

  final double level;
  final int elapsedMs;
  final RoarPiece? piece;
  final TransferableTypedData? pieceAudio;
  final int pieceAudioLen;
}

final class _ChunkerFinishedMsg {
  const _ChunkerFinishedMsg({
    required this.kind,
    required this.audioMs,
    this.tail,
    this.audio,
    this.audioLen = 0,
  });

  final RoarFinishKind kind;
  final int audioMs;
  final RoarPiece? tail;
  final TransferableTypedData? audio;
  final int audioLen;
}

final class _ChunkerFeedCmd {
  const _ChunkerFeedCmd({
    required this.transferable,
    required this.sampleCount,
  });

  final TransferableTypedData transferable;
  final int sampleCount;
}

final class _ChunkerFinishCmd {
  const _ChunkerFinishCmd({required this.strict});
  final bool strict;
}

final class _ChunkerCancelCmd {
  const _ChunkerCancelCmd();
}

void _chunkerWorkerMain(_ChunkerInit init) {
  final RoarLibrary library;
  final RoarChunker chunker;
  final sampleRate = init.rate ?? roarSampleRate;
  try {
    library = RoarLibrary.open(path: init.libraryPath);
    chunker = library.createChunker(
      params: RoarChunkerParams(
        rate: init.rate,
        minMs: init.minMs,
        maxMs: init.maxMs,
        pauseMs: init.pauseMs,
        fallbackWindowMs: init.fallbackWindowMs,
        fallbackOverlapMs: init.fallbackOverlapMs,
        voiceRms: init.voiceRms,
      ),
    );
  } on RoarException catch (e) {
    init.replyPort.send(_ChunkerErrorMsg(e.status.code, e.detail));
    return;
  }

  final cmdPort = ReceivePort();
  init.replyPort.send(_ChunkerReadyMsg(cmdPort.sendPort));

  final pending = Int16List(_blockSamples);
  var pendingLen = 0;
  var totalCapturedSamples = 0;
  var closed = false;

  void shutdown() {
    if (closed) {
      return;
    }
    closed = true;
    chunker.dispose();
    cmdPort.close();
  }

  bool captureBlock(Int16List block) {
    final res = chunker.capture(block);
    if (res.muted) {
      init.replyPort.send(const _ChunkerMutedMsg());
      shutdown();
      return false;
    }
    totalCapturedSamples += block.length;
    final elapsedMs = (totalCapturedSamples * 1000) ~/ sampleRate;
    final piece = res.piece;
    if (piece != null) {
      final audio = chunker.pieceAudio(piece.start, piece.end);
      init.replyPort.send(
        _ChunkerBlockMsg(
          level: res.level,
          elapsedMs: elapsedMs,
          piece: piece,
          pieceAudio: TransferableTypedData.fromList([audio]),
          pieceAudioLen: audio.length,
        ),
      );
    } else {
      init.replyPort.send(
        _ChunkerBlockMsg(level: res.level, elapsedMs: elapsedMs),
      );
    }
    return true;
  }

  cmdPort.listen((message) {
    if (closed) {
      return;
    }
    try {
      if (message is _ChunkerCancelCmd) {
        shutdown();
        return;
      }

      if (message is _ChunkerFeedCmd) {
        final samples = message.transferable.materialize().asInt16List(
          0,
          message.sampleCount,
        );
        var offset = 0;
        final len = samples.length;

        if (pendingLen > 0) {
          final need = _blockSamples - pendingLen;
          final take = (len - offset) < need ? (len - offset) : need;
          pending.setRange(pendingLen, pendingLen + take, samples, offset);
          pendingLen += take;
          offset += take;
          if (pendingLen == _blockSamples) {
            pendingLen = 0;
            if (!captureBlock(pending)) {
              return;
            }
          }
        }

        while (len - offset >= _blockSamples) {
          final view = Int16List.sublistView(
            samples,
            offset,
            offset + _blockSamples,
          );
          offset += _blockSamples;
          if (!captureBlock(view)) {
            return;
          }
        }

        if (offset < len) {
          final rem = len - offset;
          pending.setRange(0, rem, samples, offset);
          pendingLen = rem;
        }
        return;
      }

      if (message is _ChunkerFinishCmd) {
        if (pendingLen > 0) {
          final tailBlock = Int16List.sublistView(pending, 0, pendingLen);
          pendingLen = 0;
          if (!captureBlock(tailBlock)) {
            return;
          }
        }

        final fin = chunker.finish(strict: message.strict);
        switch (fin.kind) {
          case RoarFinishKind.silent:
            init.replyPort.send(
              _ChunkerFinishedMsg(
                kind: RoarFinishKind.silent,
                audioMs: fin.audioMs,
              ),
            );
            break;
          case RoarFinishKind.single:
            final audio = chunker.pieceAudio(fin.start, fin.end);
            init.replyPort.send(
              _ChunkerFinishedMsg(
                kind: RoarFinishKind.single,
                audioMs: fin.audioMs,
                audio: TransferableTypedData.fromList([audio]),
                audioLen: audio.length,
              ),
            );
            break;
          case RoarFinishKind.streamed:
            final tail = fin.tail;
            if (tail != null) {
              final audio = chunker.pieceAudio(tail.start, tail.end);
              init.replyPort.send(
                _ChunkerFinishedMsg(
                  kind: RoarFinishKind.streamed,
                  audioMs: fin.audioMs,
                  tail: tail,
                  audio: TransferableTypedData.fromList([audio]),
                  audioLen: audio.length,
                ),
              );
            } else {
              init.replyPort.send(
                _ChunkerFinishedMsg(
                  kind: RoarFinishKind.streamed,
                  audioMs: fin.audioMs,
                ),
              );
            }
            break;
        }
        shutdown();
      }
    } on RoarException catch (e) {
      init.replyPort.send(_ChunkerErrorMsg(e.status.code, e.detail));
      shutdown();
    } catch (e) {
      init.replyPort.send(_ChunkerErrorMsg(RoarStatus.failed.code, '$e'));
      shutdown();
    }
  });
}
