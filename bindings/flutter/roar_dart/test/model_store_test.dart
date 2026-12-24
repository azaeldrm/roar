import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

typedef _Handler = Future<void> Function(HttpRequest request);

final class _LocalTlsServer {
  _LocalTlsServer._(this._server, this.clientContext);

  final HttpServer _server;
  final SecurityContext clientContext;
  _Handler handler = (req) async {
    req.response.statusCode = HttpStatus.notFound;
    await req.response.close();
  };

  int get port => _server.port;

  HttpClient createClient() {
    final client = HttpClient(context: clientContext);
    client.connectionFactory = (Uri uri, String? proxyHost, int? proxyPort) {
      return SecureSocket.startConnect(
        InternetAddress.loopbackIPv4,
        port,
        context: clientContext,
      );
    };
    return client;
  }

  Future<void> close() => _server.close(force: true);

  static Future<_LocalTlsServer> start(Directory certDir) async {
    final keyPath = '${certDir.path}/test.key';
    final certPath = '${certDir.path}/test.crt';
    final res = await Process.run('openssl', [
      'req',
      '-x509',
      '-newkey',
      'rsa:2048',
      '-keyout',
      keyPath,
      '-out',
      certPath,
      '-days',
      '1',
      '-nodes',
      '-subj',
      '/CN=localhost',
      '-addext',
      'subjectAltName=DNS:huggingface.co,DNS:x.cdn.hf.co,'
          'DNS:cas-bridge.xethub.hf.co,DNS:mirror.example.test,'
          'DNS:evil.example.test,IP:127.0.0.1',
    ]);
    if (res.exitCode != 0) {
      throw StateError('openssl failed: ${res.stderr}');
    }

    final serverContext = SecurityContext()
      ..useCertificateChain(certPath)
      ..usePrivateKey(keyPath);
    final clientContext = SecurityContext(withTrustedRoots: false)
      ..setTrustedCertificates(certPath);

    final server = await HttpServer.bindSecure(
      InternetAddress.loopbackIPv4,
      0,
      serverContext,
    );
    final wrapper = _LocalTlsServer._(server, clientContext);
    server.listen((req) async {
      try {
        await wrapper.handler(req);
      } catch (_) {
        try {
          req.response.statusCode = HttpStatus.internalServerError;
          await req.response.close();
        } catch (_) {}
      }
    });
    return wrapper;
  }
}

Uint8List _makePayload(int length, {int seed = 17}) {
  final out = Uint8List(length);
  for (var i = 0; i < length; i++) {
    out[i] = (i * 31 + seed) & 0xff;
  }
  return out;
}

String _sha256Hex(Uint8List bytes) => sha256.convert(bytes).toString();

void main() {
  late RoarLibrary lib;
  late Directory tempRoot;
  late _LocalTlsServer tls;
  late Uint8List payload;
  late String payloadHash;

  setUpAll(() async {
    lib = RoarLibrary.open();
    tempRoot = await Directory.systemTemp.createTemp('roar_model_store_test_');
    tls = await _LocalTlsServer.start(tempRoot);
    payload = _makePayload(256 * 1024);
    payloadHash = _sha256Hex(payload);
  });

  tearDownAll(() async {
    await tls.close();
    if (await tempRoot.exists()) {
      await tempRoot.delete(recursive: true);
    }
  });

  Future<Directory> makeStoreDir(String name) async {
    final dir = Directory('${tempRoot.path}/$name');
    await dir.create(recursive: true);
    return dir;
  }

  ModelStore createStore(
    Directory dir, {
    Duration connectTimeout = const Duration(seconds: 5),
    Duration stallTimeout = const Duration(seconds: 5),
    Future<int?> Function(Directory)? freeSpaceProvider,
  }) {
    return ModelStore(
      directory: dir,
      library: lib,
      httpClientFactory: tls.createClient,
      connectTimeout: connectTimeout,
      stallTimeout: stallTimeout,
      freeSpaceProvider: freeSpaceProvider,
    );
  }

  group('recommendedModel', () {
    test('recommends whisper with an NPU or desktop GPU, else nano', () {
      expect(recommendedModel(), equals('nano'));
      expect(recommendedModel(npu: true), equals('whisper'));
      expect(recommendedModel(gpu: true), equals('whisper'));
      expect(recommendedModel(npu: true, gpu: true), equals('whisper'));
      expect(ModelStore.recommendedModel(), equals('nano'));
      expect(ModelStore.recommendedModel(npu: true), equals('whisper'));
      expect(ModelStore.recommendedModel(gpu: true), equals('whisper'));
    });
  });

  group('ModelStore downloads over local TLS', () {
    test(
      'fresh download verifies headers, progress, SHA-256, and off-isolate verify',
      () async {
        final dir = await makeStoreDir('fresh');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-fresh',
            url: 'https://mirror.example.test/models/fresh.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        String? seenUa;
        String? seenAe;
        String? seenRange;
        tls.handler = (req) async {
          seenUa = req.headers.value(HttpHeaders.userAgentHeader);
          seenAe = req.headers.value(HttpHeaders.acceptEncodingHeader);
          seenRange = req.headers.value(HttpHeaders.rangeHeader);
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload.sublist(0, 65536));
          await req.response.flush();
          req.response.add(payload.sublist(65536));
          await req.response.close();
        };

        final progressEvents = <ModelDownloadProgress>[];
        final file = await store.ensure(
          'custom-fresh',
          onProgress: progressEvents.add,
        );

        expect(seenUa, equals('roar-model-download/1'));
        expect(seenAe, equals('identity'));
        expect(seenRange, isNull);
        expect(await file.exists(), isTrue);
        expect(await file.length(), equals(payload.length));
        expect(await File('${file.path}.part').exists(), isFalse);
        expect(progressEvents, isNotEmpty);
        expect(progressEvents.last.bytes, equals(payload.length));
        expect(progressEvents.last.totalBytes, equals(payload.length));
        expect(progressEvents.last.fraction, equals(1.0));

        expect(await store.verify('custom-fresh'), isTrue);

        // Re-calling ensure hits fast verified path without touching the server.
        var serverHitAgain = false;
        tls.handler = (req) async {
          serverHitAgain = true;
          req.response.statusCode = HttpStatus.internalServerError;
          await req.response.close();
        };
        final cached = await store.ensure('custom-fresh');
        expect(cached.path, equals(file.path));
        expect(serverHitAgain, isFalse);

        // Delete removes installed file and verify returns false.
        await store.delete('custom-fresh');
        expect(await file.exists(), isFalse);
        expect(await store.verify('custom-fresh'), isFalse);
      },
    );

    test('resume with Range 206 and valid Content-Range succeeds', () async {
      final dir = await makeStoreDir('resume');
      final store = createStore(dir);
      store.register(
        RoarCustomModel(
          id: 'custom-resume',
          url: 'https://mirror.example.test/models/resume.gguf',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      final target = store.fileFor('custom-resume');
      const partialLen = 70000;
      await File(
        '${target.path}.part',
      ).writeAsBytes(payload.sublist(0, partialLen));

      String? seenRange;
      tls.handler = (req) async {
        seenRange = req.headers.value(HttpHeaders.rangeHeader);
        req.response.statusCode = HttpStatus.partialContent;
        req.response.headers.set(
          HttpHeaders.contentRangeHeader,
          'bytes $partialLen-${payload.length - 1}/${payload.length}',
        );
        req.response.contentLength = payload.length - partialLen;
        req.response.add(payload.sublist(partialLen));
        await req.response.close();
      };

      final file = await store.ensure('custom-resume');
      expect(seenRange, equals('bytes=$partialLen-'));
      expect(await file.readAsBytes(), equals(payload));
      expect(await store.verify('custom-resume'), isTrue);
    });

    test('200 on resume restarts cleanly from byte 0', () async {
      final dir = await makeStoreDir('resume_200');
      final store = createStore(dir);
      store.register(
        RoarCustomModel(
          id: 'custom-200',
          url: 'https://mirror.example.test/models/200.gguf',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      final target = store.fileFor('custom-200');
      await File(
        '${target.path}.part',
      ).writeAsBytes(_makePayload(40000, seed: 99));

      String? seenRange;
      tls.handler = (req) async {
        seenRange = req.headers.value(HttpHeaders.rangeHeader);
        req.response.statusCode = HttpStatus.ok;
        req.response.contentLength = payload.length;
        req.response.add(payload);
        await req.response.close();
      };

      final file = await store.ensure('custom-200');
      expect(seenRange, equals('bytes=40000-'));
      expect(await file.readAsBytes(), equals(payload));
    });

    test(
      'wrong or missing Content-Range on 206 drops .part and restarts once from zero',
      () async {
        final dir = await makeStoreDir('bad_range');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-bad-range-recover',
            url: 'https://mirror.example.test/models/bad-range-recover.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );
        store.register(
          RoarCustomModel(
            id: 'custom-bad-range-fail',
            url: 'https://mirror.example.test/models/bad-range-fail.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        // Case A: bad 206 on Range request, then clean 200 on restart from 0.
        final targetA = store.fileFor('custom-bad-range-recover');
        final partA = File('${targetA.path}.part');
        await partA.writeAsBytes(payload.sublist(0, 10000));

        final seenRangesA = <String?>[];
        tls.handler = (req) async {
          final range = req.headers.value(HttpHeaders.rangeHeader);
          seenRangesA.add(range);
          if (range != null) {
            req.response.statusCode = HttpStatus.partialContent;
            // Wrong start offset (0 instead of 10000).
            req.response.headers.set(
              HttpHeaders.contentRangeHeader,
              'bytes 0-${payload.length - 1}/${payload.length}',
            );
            req.response.add(payload);
          } else {
            req.response.statusCode = HttpStatus.ok;
            req.response.contentLength = payload.length;
            req.response.add(payload);
          }
          await req.response.close();
        };

        final recovered = await store.ensure('custom-bad-range-recover');
        expect(seenRangesA, equals(['bytes=10000-', null]));
        expect(await recovered.readAsBytes(), equals(payload));

        // Case B: missing Content-Range even on restart from 0 -> fails with
        // serverStatus AND .part was removed so later calls are not poisoned.
        final targetB = store.fileFor('custom-bad-range-fail');
        final partB = File('${targetB.path}.part');
        await partB.writeAsBytes(payload.sublist(0, 10000));

        final seenRangesB = <String?>[];
        tls.handler = (req) async {
          seenRangesB.add(req.headers.value(HttpHeaders.rangeHeader));
          req.response.statusCode = HttpStatus.partialContent;
          // Intentionally omit Content-Range.
          req.response.add(payload);
          await req.response.close();
        };

        await expectLater(
          store.ensure('custom-bad-range-fail'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.serverStatus,
            ),
          ),
        );
        expect(seenRangesB, equals(['bytes=10000-', null]));
        expect(await partB.exists(), isFalse);
      },
    );

    test(
      '416 on incomplete .part drops .part and restarts from zero; 416 on complete .part installs',
      () async {
        final dir = await makeStoreDir('http_416');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-416-recover',
            url: 'https://mirror.example.test/models/416-recover.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );
        store.register(
          RoarCustomModel(
            id: 'custom-416-fail',
            url: 'https://mirror.example.test/models/416-fail.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );
        store.register(
          RoarCustomModel(
            id: 'custom-416-complete',
            url: 'https://mirror.example.test/models/416-complete.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        // Incomplete .part + 416 -> drops .part and restarts from 0 -> recovers.
        final targetRecover = store.fileFor('custom-416-recover');
        await File(
          '${targetRecover.path}.part',
        ).writeAsBytes(payload.sublist(0, 1024));
        final rangesRecover = <String?>[];
        tls.handler = (req) async {
          final range = req.headers.value(HttpHeaders.rangeHeader);
          rangesRecover.add(range);
          if (range != null) {
            req.response.statusCode = HttpStatus.requestedRangeNotSatisfiable;
          } else {
            req.response.statusCode = HttpStatus.ok;
            req.response.contentLength = payload.length;
            req.response.add(payload);
          }
          await req.response.close();
        };
        final recovered = await store.ensure('custom-416-recover');
        expect(rangesRecover, equals(['bytes=1024-', null]));
        expect(await recovered.readAsBytes(), equals(payload));

        // Incomplete .part + persistent 416 even from 0 -> serverStatus and .part removed.
        final targetFail = store.fileFor('custom-416-fail');
        final partFail = File('${targetFail.path}.part');
        await partFail.writeAsBytes(payload.sublist(0, 1024));
        tls.handler = (req) async {
          req.response.statusCode = HttpStatus.requestedRangeNotSatisfiable;
          await req.response.close();
        };
        await expectLater(
          store.ensure('custom-416-fail'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.serverStatus,
            ),
          ),
        );
        expect(await partFail.exists(), isFalse);

        // Complete .part + 416 -> verified and renamed into place.
        final targetComplete = store.fileFor('custom-416-complete');
        await File('${targetComplete.path}.part').writeAsBytes(payload);
        final file = await store.ensure('custom-416-complete');
        expect(await file.readAsBytes(), equals(payload));
      },
    );

    test(
      'corrupt resumed .part deletes and recovers on single retry from zero',
      () async {
        final dir = await makeStoreDir('corrupt_recover');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-recover',
            url: 'https://mirror.example.test/models/recover.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        final target = store.fileFor('custom-recover');
        const partialLen = 50000;
        // Write corrupted first half on disk.
        await File(
          '${target.path}.part',
        ).writeAsBytes(_makePayload(partialLen, seed: 123));

        var requests = 0;
        final ranges = <String?>[];
        tls.handler = (req) async {
          requests++;
          final range = req.headers.value(HttpHeaders.rangeHeader);
          ranges.add(range);
          if (range != null) {
            req.response.statusCode = HttpStatus.partialContent;
            req.response.headers.set(
              HttpHeaders.contentRangeHeader,
              'bytes $partialLen-${payload.length - 1}/${payload.length}',
            );
            req.response.add(payload.sublist(partialLen));
          } else {
            req.response.statusCode = HttpStatus.ok;
            req.response.contentLength = payload.length;
            req.response.add(payload);
          }
          await req.response.close();
        };

        final file = await store.ensure('custom-recover');
        expect(requests, equals(2));
        expect(ranges, equals(['bytes=$partialLen-', null]));
        expect(await file.readAsBytes(), equals(payload));
      },
    );

    test(
      'corrupt fresh download or corrupt twice fails with checksum and removes .part',
      () async {
        final dir = await makeStoreDir('corrupt_twice');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-corrupt-fresh',
            url: 'https://mirror.example.test/models/corrupt1.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );
        store.register(
          RoarCustomModel(
            id: 'custom-corrupt-twice',
            url: 'https://mirror.example.test/models/corrupt2.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        final badBytes = _makePayload(payload.length, seed: 222);
        var freshHits = 0;
        tls.handler = (req) async {
          freshHits++;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = badBytes.length;
          req.response.add(badBytes);
          await req.response.close();
        };

        // Fresh corrupt download fails without retrying and deletes .part.
        await expectLater(
          store.ensure('custom-corrupt-fresh'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.checksum,
            ),
          ),
        );
        expect(freshHits, equals(1));
        expect(
          await File(
            '${store.fileFor('custom-corrupt-fresh').path}.part',
          ).exists(),
          isFalse,
        );

        // Resumed corrupt + corrupt retry fails after 2 attempts and deletes .part.
        final part2 = File(
          '${store.fileFor('custom-corrupt-twice').path}.part',
        );
        await part2.writeAsBytes(badBytes.sublist(0, 30000));
        var twiceHits = 0;
        tls.handler = (req) async {
          twiceHits++;
          final range = req.headers.value(HttpHeaders.rangeHeader);
          if (range != null) {
            req.response.statusCode = HttpStatus.partialContent;
            req.response.headers.set(
              HttpHeaders.contentRangeHeader,
              'bytes 30000-${badBytes.length - 1}/${badBytes.length}',
            );
            req.response.add(badBytes.sublist(30000));
          } else {
            req.response.statusCode = HttpStatus.ok;
            req.response.contentLength = badBytes.length;
            req.response.add(badBytes);
          }
          await req.response.close();
        };

        await expectLater(
          store.ensure('custom-corrupt-twice'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.checksum,
            ),
          ),
        );
        expect(twiceHits, equals(2));
        expect(await part2.exists(), isFalse);
      },
    );

    test(
      'truncated body fails with connection, keeps .part, and resumes cleanly',
      () async {
        final dir = await makeStoreDir('truncated');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-trunc',
            url: 'https://mirror.example.test/models/trunc.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        const cutAt = 60000;
        tls.handler = (req) async {
          // Send only cutAt bytes using chunked transfer (no Content-Length mismatch
          // exception on server side) then close early.
          req.response.statusCode = HttpStatus.ok;
          req.response.add(payload.sublist(0, cutAt));
          await req.response.close();
        };

        await expectLater(
          store.ensure('custom-trunc'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.connection,
            ),
          ),
        );

        final part = File('${store.fileFor('custom-trunc').path}.part');
        expect(await part.exists(), isTrue);
        expect(await part.length(), equals(cutAt));

        // Now serve the remainder via 206 resume.
        tls.handler = (req) async {
          expect(
            req.headers.value(HttpHeaders.rangeHeader),
            equals('bytes=$cutAt-'),
          );
          req.response.statusCode = HttpStatus.partialContent;
          req.response.headers.set(
            HttpHeaders.contentRangeHeader,
            'bytes $cutAt-${payload.length - 1}/${payload.length}',
          );
          req.response.add(payload.sublist(cutAt));
          await req.response.close();
        };

        final file = await store.ensure('custom-trunc');
        expect(await file.readAsBytes(), equals(payload));
      },
    );

    test('redirect to http is refused', () async {
      final dir = await makeStoreDir('redir_http');
      final store = createStore(dir);
      store.register(
        RoarCustomModel(
          id: 'custom-redir-http',
          url: 'https://mirror.example.test/start',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      tls.handler = (req) async {
        req.response.statusCode = HttpStatus.found;
        req.response.headers.set(
          HttpHeaders.locationHeader,
          'http://mirror.example.test/insecure.gguf',
        );
        await req.response.close();
      };

      await expectLater(
        store.ensure('custom-redir-http'),
        throwsA(
          isA<ModelStoreException>().having(
            (e) => e.kind,
            'kind',
            ModelStoreErrorKind.serverStatus,
          ),
        ),
      );
    });

    test(
      'foreign redirect is refused for built-in catalog models, allowed CDN hops work',
      () async {
        final dir = await makeStoreDir('builtin_redirect');
        final store = createStore(dir);
        final builtinId = lib.models.first.id;

        // Built-in redirecting to a foreign HTTPS host MUST be refused.
        tls.handler = (req) async {
          req.response.statusCode = HttpStatus.found;
          req.response.headers.set(
            HttpHeaders.locationHeader,
            'https://evil.example.test/hijacked.gguf',
          );
          await req.response.close();
        };

        await expectLater(
          store.ensure(builtinId),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.serverStatus,
            ),
          ),
        );

        // Built-in redirecting to allowed HF CDN host (*.cdn.hf.co) is followed.
        final seenHosts = <String>[];
        tls.handler = (req) async {
          seenHosts.add(req.headers.host ?? '');
          if (seenHosts.length == 1) {
            req.response.statusCode = HttpStatus.found;
            req.response.headers.set(
              HttpHeaders.locationHeader,
              'https://x.cdn.hf.co/blob/file',
            );
            await req.response.close();
          } else {
            // Stop cleanly with 404 after proving the CDN hop was followed.
            req.response.statusCode = HttpStatus.notFound;
            await req.response.close();
          }
        };

        await expectLater(
          store.ensure(builtinId),
          throwsA(
            isA<ModelStoreException>()
                .having((e) => e.kind, 'kind', ModelStoreErrorKind.serverStatus)
                .having((e) => e.statusCode, 'statusCode', HttpStatus.notFound),
          ),
        );
        expect(seenHosts.length, equals(2));
        expect(seenHosts[1], equals('x.cdn.hf.co'));
      },
    );

    test('redirects follow up to 6 hops and reject 7', () async {
      final dir = await makeStoreDir('max_redirects');
      final store = createStore(dir);
      store.register(
        RoarCustomModel(
          id: 'custom-redir6',
          url: 'https://mirror.example.test/hop/0',
          sha256: payloadHash,
          size: payload.length,
        ),
      );
      store.register(
        RoarCustomModel(
          id: 'custom-redir7',
          url: 'https://mirror.example.test/hop/0',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      // 6 redirects -> 7th request serves payload -> succeeds.
      tls.handler = (req) async {
        final step = int.parse(req.uri.pathSegments.last);
        if (step < 6) {
          req.response.statusCode = HttpStatus.temporaryRedirect;
          req.response.headers.set(
            HttpHeaders.locationHeader,
            '/hop/${step + 1}',
          );
          await req.response.close();
          return;
        }
        req.response.statusCode = HttpStatus.ok;
        req.response.contentLength = payload.length;
        req.response.add(payload);
        await req.response.close();
      };
      final file = await store.ensure('custom-redir6');
      expect(await file.readAsBytes(), equals(payload));

      // 7 redirects -> refused.
      tls.handler = (req) async {
        final step = int.parse(req.uri.pathSegments.last);
        req.response.statusCode = HttpStatus.temporaryRedirect;
        req.response.headers.set(
          HttpHeaders.locationHeader,
          '/hop/${step + 1}',
        );
        await req.response.close();
      };
      await expectLater(
        store.ensure('custom-redir7'),
        throwsA(
          isA<ModelStoreException>().having(
            (e) => e.kind,
            'kind',
            ModelStoreErrorKind.serverStatus,
          ),
        ),
      );
    });

    test(
      'cancel keeps .part on disk and subsequent ensure resumes cleanly',
      () async {
        final dir = await makeStoreDir('cancel_resume');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-cancel',
            url: 'https://mirror.example.test/models/cancel.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );

        final firstChunkSent = Completer<void>();
        final token = RoarCancelToken();

        tls.handler = (req) async {
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload.sublist(0, 65536));
          await req.response.flush();
          if (!firstChunkSent.isCompleted) {
            firstChunkSent.complete();
          }
          // Hold connection open until cancelled.
          await Future<void>.delayed(const Duration(seconds: 3));
          try {
            req.response.add(payload.sublist(65536));
            await req.response.close();
          } catch (_) {}
        };

        final firstAttempt = store.ensure(
          'custom-cancel',
          onProgress: (p) {
            if (p.bytes >= 65536 && !token.isCancelled) {
              token.cancel();
            }
          },
          cancelToken: token,
        );

        await expectLater(
          firstAttempt,
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.cancelled,
            ),
          ),
        );

        final part = File('${store.fileFor('custom-cancel').path}.part');
        expect(await part.exists(), isTrue);
        final savedLen = await part.length();
        expect(savedLen, greaterThan(0));
        expect(savedLen, lessThan(payload.length));

        // Resume from savedLen.
        String? resumedRange;
        tls.handler = (req) async {
          resumedRange = req.headers.value(HttpHeaders.rangeHeader);
          req.response.statusCode = HttpStatus.partialContent;
          req.response.headers.set(
            HttpHeaders.contentRangeHeader,
            'bytes $savedLen-${payload.length - 1}/${payload.length}',
          );
          req.response.add(payload.sublist(savedLen));
          await req.response.close();
        };

        final file = await store.ensure('custom-cancel');
        expect(resumedRange, equals('bytes=$savedLen-'));
        expect(await file.readAsBytes(), equals(payload));
      },
    );

    test(
      'mirror redirects to safe HTTPS host and preserves built-in size/hash pin',
      () async {
        final dir = await makeStoreDir('mirror');
        final store = createStore(dir);
        final builtin = lib.models.first;

        // Unsafe mirror URLs rejected.
        expect(
          () =>
              store.setMirror(builtin.id, 'http://mirror.example.test/m.gguf'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.invalidArgument,
            ),
          ),
        );
        expect(
          () => store.setMirror(
            builtin.id,
            'https://mirror.example.test:8443/m.gguf',
          ),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.invalidArgument,
            ),
          ),
        );
        expect(
          () => store.setMirror(
            builtin.id,
            'https://user:pass'
            '@'
            'mirror.example.test/m.gguf',
          ),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.invalidArgument,
            ),
          ),
        );

        // Valid mirror on built-in routes to mirror host, still enforces pinned size!
        store.setMirror(builtin.id, 'https://mirror.example.test/builtin.gguf');
        String? seenHost;
        tls.handler = (req) async {
          seenHost = req.headers.host;
          req.response.statusCode = HttpStatus.ok;
          req.response.add(payload); // far smaller than built-in pinned size
          await req.response.close();
        };

        await expectLater(
          store.ensure(builtin.id),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.connection,
            ),
          ),
        );
        expect(seenHost, equals('mirror.example.test'));

        // Custom model with mirror downloads cleanly from mirror.
        store.register(
          RoarCustomModel(
            id: 'custom-mirror',
            url: 'https://evil.example.test/broken.gguf',
            sha256: payloadHash,
            size: payload.length,
          ),
        );
        store.setMirror(
          'custom-mirror',
          'https://mirror.example.test/custom.gguf',
        );
        tls.handler = (req) async {
          seenHost = req.headers.host;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload);
          await req.response.close();
        };

        final file = await store.ensure('custom-mirror');
        expect(seenHost, equals('mirror.example.test'));
        expect(await file.readAsBytes(), equals(payload));

        // Clearing mirror works.
        store.setMirror('custom-mirror', null);
      },
    );

    test(
      'custom models: unknown-size URL, local path, validation rules',
      () async {
        final dir = await makeStoreDir('custom_models');
        final store = createStore(dir);

        // Validation errors.
        expect(
          () =>
              store.register(RoarCustomModel(id: '1bad', path: '/tmp/a.gguf')),
          throwsA(isA<ModelStoreException>()),
        );
        expect(
          () => store.register(
            RoarCustomModel(id: lib.models.first.id, path: '/tmp/a.gguf'),
          ),
          throwsA(isA<ModelStoreException>()),
        );
        expect(
          () => store.register(const RoarCustomModel(id: 'neither')),
          throwsA(isA<ModelStoreException>()),
        );
        expect(
          () => store.register(
            RoarCustomModel(
              id: 'both',
              url: 'https://mirror.example.test/a.gguf',
              path: '/tmp/a.gguf',
              sha256: payloadHash,
            ),
          ),
          throwsA(isA<ModelStoreException>()),
        );
        expect(
          () => store.register(
            const RoarCustomModel(
              id: 'no-hash',
              url: 'https://mirror.example.test/a.gguf',
            ),
          ),
          throwsA(isA<ModelStoreException>()),
        );

        // Custom URL without size learns size from Content-Length.
        store.register(
          RoarCustomModel(
            id: 'custom-nosize',
            url: 'https://mirror.example.test/nosize.gguf',
            sha256: payloadHash,
          ),
        );
        // Idempotent re-register succeeds.
        store.register(
          RoarCustomModel(
            id: 'custom-nosize',
            url: 'https://mirror.example.test/nosize.gguf',
            sha256: payloadHash,
          ),
        );
        // Conflicting re-register fails.
        expect(
          () => store.register(
            RoarCustomModel(
              id: 'custom-nosize',
              url: 'https://mirror.example.test/other.gguf',
              sha256: payloadHash,
            ),
          ),
          throwsA(isA<ModelStoreException>()),
        );

        tls.handler = (req) async {
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload);
          await req.response.close();
        };
        final dl = await store.ensure('custom-nosize');
        expect(await dl.readAsBytes(), equals(payload));

        // Local path model without sha256.
        final localFile = File('${dir.path}/caller-owned.gguf');
        await localFile.writeAsBytes(payload);
        store.register(
          RoarCustomModel(id: 'local-nohash', path: localFile.path),
        );
        expect(await store.verify('local-nohash'), isTrue);
        expect(
          (await store.ensure('local-nohash')).path,
          equals(localFile.path),
        );
        await expectLater(
          store.delete('local-nohash'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.invalidArgument,
            ),
          ),
        );
        expect(
          () => store.setMirror(
            'local-nohash',
            'https://mirror.example.test/m.gguf',
          ),
          throwsA(isA<ModelStoreException>()),
        );

        // Local path model with matching sha256 and with wrong sha256.
        store.register(
          RoarCustomModel(
            id: 'local-goodhash',
            path: localFile.path,
            sha256: payloadHash,
          ),
        );
        expect(await store.verify('local-goodhash'), isTrue);
        expect(
          (await store.ensure('local-goodhash')).path,
          equals(localFile.path),
        );

        store.register(
          RoarCustomModel(
            id: 'local-badhash',
            path: localFile.path,
            sha256: '0' * 64,
          ),
        );
        expect(await store.verify('local-badhash'), isFalse);
        await expectLater(
          store.ensure('local-badhash'),
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.checksum,
            ),
          ),
        );
        // Caller-owned local file MUST NOT be deleted on checksum mismatch.
        expect(await localFile.exists(), isTrue);
      },
    );

    test(
      'parallel ensure calls share one transfer and isolate per-caller cancel',
      () async {
        final dir = await makeStoreDir('parallel');
        final store1 = createStore(dir);
        final store2 = createStore(dir);
        final spec = RoarCustomModel(
          id: 'custom-parallel',
          url: 'https://mirror.example.test/models/parallel.gguf',
          sha256: payloadHash,
          size: payload.length,
        );
        store1.register(spec);
        store2.register(spec);

        var serverRequests = 0;
        final gate = Completer<void>();
        tls.handler = (req) async {
          serverRequests++;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload.sublist(0, 65536));
          await req.response.flush();
          await gate.future;
          req.response.add(payload.sublist(65536));
          await req.response.close();
        };

        final progress1 = <int>[];
        final progress2 = <int>[];
        final cancel2 = RoarCancelToken();

        final f1 = store1.ensure(
          'custom-parallel',
          onProgress: (p) => progress1.add(p.bytes),
        );
        final f2 = store2.ensure(
          'custom-parallel',
          onProgress: (p) => progress2.add(p.bytes),
          cancelToken: cancel2,
        );
        final f3 = store2.ensure('custom-parallel');

        // Wait briefly so the shared transfer is active, then cancel caller 2 only.
        await Future<void>.delayed(const Duration(milliseconds: 50));
        cancel2.cancel();
        await expectLater(
          f2,
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.cancelled,
            ),
          ),
        );

        // Release server; callers 1 and 3 must both succeed from the single HTTP GET.
        gate.complete();
        final results = await Future.wait([f1, f3]);
        expect(serverRequests, equals(1));
        expect(results[0].path, equals(results[1].path));
        expect(await results[0].readAsBytes(), equals(payload));
        expect(progress1, isNotEmpty);
      },
    );

    test('insufficient space and stall timeout report typed errors', () async {
      final dir = await makeStoreDir('space_and_stall');
      final lowSpaceStore = createStore(
        dir,
        freeSpaceProvider: (_) async => 1024,
      );
      lowSpaceStore.register(
        RoarCustomModel(
          id: 'custom-space',
          url: 'https://mirror.example.test/models/space.gguf',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      await expectLater(
        lowSpaceStore.ensure('custom-space'),
        throwsA(
          isA<ModelStoreException>().having(
            (e) => e.kind,
            'kind',
            ModelStoreErrorKind.insufficientSpace,
          ),
        ),
      );

      // Stall timeout test.
      final stallStore = createStore(
        dir,
        stallTimeout: const Duration(milliseconds: 150),
      );
      stallStore.register(
        RoarCustomModel(
          id: 'custom-stall',
          url: 'https://mirror.example.test/models/stall.gguf',
          sha256: payloadHash,
          size: payload.length,
        ),
      );

      tls.handler = (req) async {
        req.response.statusCode = HttpStatus.ok;
        req.response.contentLength = payload.length;
        req.response.add(payload.sublist(0, 4096));
        await req.response.flush();
        await Future<void>.delayed(const Duration(seconds: 2));
        try {
          await req.response.close();
        } catch (_) {}
      };

      await expectLater(
        stallStore.ensure('custom-stall'),
        throwsA(
          isA<ModelStoreException>().having(
            (e) => e.kind,
            'kind',
            ModelStoreErrorKind.connection,
          ),
        ),
      );
    });

    test(
      'immediate re-ensure right after cancel waits and resumes cleanly across 10 rounds without delays',
      () async {
        final dir = await makeStoreDir('cancel_immediate_loop');
        final store = createStore(dir);

        for (var round = 0; round < 10; round++) {
          final id = 'custom-reensure-$round';
          store.register(
            RoarCustomModel(
              id: id,
              url: 'https://mirror.example.test/models/$id.gguf',
              sha256: payloadHash,
              size: payload.length,
            ),
          );

          final firstChunkSeen = Completer<void>();
          final token = RoarCancelToken();

          tls.handler = (req) async {
            final range = req.headers.value(HttpHeaders.rangeHeader);
            if (range == null) {
              req.response.statusCode = HttpStatus.ok;
              req.response.contentLength = payload.length;
              req.response.add(payload.sublist(0, 32768));
              await req.response.flush();
              // Hold the first request open so cancel interrupts it in flight.
              await Future<void>.delayed(const Duration(seconds: 2));
              try {
                req.response.add(payload.sublist(32768));
                await req.response.close();
              } catch (_) {}
            } else {
              final start = int.parse(
                RegExp(r'bytes=(\d+)-').firstMatch(range)!.group(1)!,
              );
              req.response.statusCode = HttpStatus.partialContent;
              req.response.headers.set(
                HttpHeaders.contentRangeHeader,
                'bytes $start-${payload.length - 1}/${payload.length}',
              );
              req.response.contentLength = payload.length - start;
              req.response.add(payload.sublist(start));
              await req.response.close();
            }
          };

          final cancelledFuture = store.ensure(
            id,
            onProgress: (p) {
              if (p.bytes >= 32768 && !firstChunkSeen.isCompleted) {
                firstChunkSeen.complete();
              }
            },
            cancelToken: token,
          );
          await firstChunkSeen.future;

          // Cancel and IMMEDIATELY call ensure with zero delay!
          token.cancel();
          final resumedFuture = store.ensure(id);

          await expectLater(
            cancelledFuture,
            throwsA(
              isA<ModelStoreException>().having(
                (e) => e.kind,
                'kind',
                ModelStoreErrorKind.cancelled,
              ),
            ),
          );
          final file = await resumedFuture;
          expect(await file.readAsBytes(), equals(payload));
        }
      },
    );

    test(
      'parallel ensure calls on a corrupt installed file serialize check, delete, and download without clobbering',
      () async {
        final dir = await makeStoreDir('corrupt_parallel');
        final store1 = createStore(dir);
        final store2 = createStore(dir);

        // 1. Unknown-size custom model with same-size tampered installed file.
        final specNoSize = RoarCustomModel(
          id: 'custom-corrupt-nosize',
          url: 'https://mirror.example.test/models/corrupt-nosize.gguf',
          sha256: payloadHash,
        );
        store1.register(specNoSize);
        store2.register(specNoSize);

        final target1 = store1.fileFor('custom-corrupt-nosize');
        await target1.writeAsBytes(_makePayload(payload.length, seed: 251));

        var getsNoSize = 0;
        tls.handler = (req) async {
          getsNoSize++;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload);
          await req.response.close();
        };

        final res1 = await Future.wait([
          store1.ensure('custom-corrupt-nosize'),
          store2.ensure('custom-corrupt-nosize'),
          store1.ensure('custom-corrupt-nosize'),
        ]);
        expect(getsNoSize, equals(1));
        expect(await res1[0].readAsBytes(), equals(payload));
        expect(await store1.verify('custom-corrupt-nosize'), isTrue);

        // 2. Known-size custom model with wrong-size truncated installed file.
        final specSized = RoarCustomModel(
          id: 'custom-corrupt-sized',
          url: 'https://mirror.example.test/models/corrupt-sized.gguf',
          sha256: payloadHash,
          size: payload.length,
        );
        store1.register(specSized);
        store2.register(specSized);

        final target2 = store1.fileFor('custom-corrupt-sized');
        await target2.writeAsBytes(payload.sublist(0, 1234));

        var getsSized = 0;
        tls.handler = (req) async {
          getsSized++;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload);
          await req.response.close();
        };

        final res2 = await Future.wait([
          store1.ensure('custom-corrupt-sized'),
          store2.ensure('custom-corrupt-sized'),
        ]);
        expect(getsSized, equals(1));
        expect(await res2[0].readAsBytes(), equals(payload));
        expect(await store1.verify('custom-corrupt-sized'), isTrue);

        // 3. delete() racing with ensure() serializes cleanly.
        await store1.delete('custom-corrupt-sized');
        final started = Completer<void>();
        tls.handler = (req) async {
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload.sublist(0, 16384));
          await req.response.flush();
          if (!started.isCompleted) started.complete();
          await Future<void>.delayed(const Duration(seconds: 2));
          try {
            await req.response.close();
          } catch (_) {}
        };

        final dl = store1.ensure('custom-corrupt-sized');
        await started.future;
        final del = store1.delete('custom-corrupt-sized');
        await expectLater(
          dl,
          throwsA(
            isA<ModelStoreException>().having(
              (e) => e.kind,
              'kind',
              ModelStoreErrorKind.cancelled,
            ),
          ),
        );
        await del;
        expect(await target2.exists(), isFalse);
        expect(await File('${target2.path}.part').exists(), isFalse);
      },
    );

    test(
      'ensureModel returns StoredModel flags; known-size ensure uses size check while verify runs full SHA-256',
      () async {
        final dir = await makeStoreDir('ensure_model_and_fast_check');
        final store = createStore(dir);
        store.register(
          RoarCustomModel(
            id: 'custom-flags',
            url: 'https://mirror.example.test/models/flags.gguf',
            sha256: payloadHash,
            size: payload.length,
            strict: true,
            hints: false,
          ),
        );

        var hits = 0;
        tls.handler = (req) async {
          hits++;
          req.response.statusCode = HttpStatus.ok;
          req.response.contentLength = payload.length;
          req.response.add(payload);
          await req.response.close();
        };

        final stored = await store.ensureModel('custom-flags');
        expect(stored.id, equals('custom-flags'));
        expect(stored.strict, isTrue);
        expect(stored.hints, isFalse);
        expect(stored.path, equals(store.fileFor('custom-flags').path));
        expect(hits, equals(1));
        expect(await store.verify('custom-flags'), isTrue);

        // Overwrite installed file with same size but different bytes:
        // - Known-size ensure uses fast size check (does not re-hash or hit server).
        // - verify() runs full off-isolate SHA-256 and detects the tampering.
        await stored.file.writeAsBytes(_makePayload(payload.length, seed: 77));
        final fast = await store.ensure('custom-flags');
        expect(fast.path, equals(stored.path));
        expect(hits, equals(1));
        expect(await store.verify('custom-flags'), isFalse);
      },
    );
  });
}
