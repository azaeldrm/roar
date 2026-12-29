/* Roar's platform-neutral C ABI: on-device speech to text for any host that can call C.
 *
 * Rules that hold for every function:
 *  - Strings are UTF-8 and NUL-terminated. Audio is 16 kHz mono.
 *  - Nothing throws across this boundary. Functions that can fail return a roar_status or a documented sentinel.
 *  - Structs the caller fills or receives start with struct_size; set them up with their *_init function, so fields can be
 *    added at the end without breaking callers built against an older header.
 *  - Objects are not thread-safe unless a function says so. A roar_canceller may be used from any thread.
 *  - No spoken words are ever passed to the log callback.
 */
#ifndef ROAR_H
#define ROAR_H

#include <stddef.h>
#include <stdint.h>

#if defined(ROAR_SHARED) && defined(_WIN32)
#  if defined(ROAR_BUILD)
#    define ROAR_API __declspec(dllexport)
#  else
#    define ROAR_API __declspec(dllimport)
#  endif
#elif defined(ROAR_SHARED)
#  define ROAR_API __attribute__((visibility("default")))
#else
#  define ROAR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Breaking ABI revision count. Backward-compatible additions (new enum values, appended struct fields behind
 * struct_size, and new functions) do not increment ROAR_ABI_VERSION. */
#define ROAR_ABI_VERSION 2
#define ROAR_SAMPLE_RATE 16000
/* Shortest piece (1.1 s): roar_split and roar_piece_samples pad shorter ones with zeros after the speech. */
#define ROAR_MIN_PIECE_SAMPLES 17600
/* Longest single piece (30 s): longer recordings are split, or Whisper drops sentences. */
#define ROAR_MAX_PIECE_SAMPLES 480000

typedef enum roar_status {
    ROAR_OK = 0,
    ROAR_ERR_INVALID_ARG = 1,
    ROAR_ERR_OOM = 2,
    ROAR_ERR_LOAD = 3,      /* the model file can't be used */
    ROAR_ERR_BACKEND = 4,   /* the asked-for processor isn't there */
    ROAR_ERR_CANCELLED = 5,
    ROAR_ERR_FAILED = 6,    /* transcription failed; see roar_result_detail */
    ROAR_ERR_FORMAT = 7     /* not a WAV roar reads */
} roar_status;

ROAR_API int32_t roar_abi_version(void);
ROAR_API const char *roar_status_name(roar_status status);
/* Frees a string returned as char * by this library. NULL is fine. */
ROAR_API void roar_string_free(char *s);

/* ---- Log ---- */
typedef enum roar_log_level { ROAR_LOG_INFO = 0, ROAR_LOG_WARN = 1 } roar_log_level;
typedef void (*roar_log_fn)(roar_log_level level, const char *line, void *user);
/* Where roar's own lines (statuses and timings) go; NULL drops them, which is the default. Set it once, before use. */
ROAR_API void roar_log_set(roar_log_fn fn, void *user);

/* ---- Models ---- */
/* One entry of core/models.json. Strings live as long as the library. */
typedef struct roar_model_info {
    size_t struct_size;
    const char *id;         /* "whisper", "nano", ... */
    const char *name;       /* human-readable */
    const char *file_name;  /* the installed GGUF's name, after its SHA-256 */
    uint64_t size;
    const char *sha256;
    const char *url;        /* download URL; never NULL */
    int32_t gpu;            /* runs on the GPU where there is one */
    int32_t hints;          /* takes hints (Whisper's prompt, or Cohere's and Parakeet's phrase boost) */
    int32_t strict;         /* needs a stretch of speech: it makes words up on silence */
    int32_t npu;            /* encoder runs on Hexagon where there is one */
    int32_t npu_decoder;    /* roar_backend of the decoder when running on Hexagon */
    int32_t gpu_backend;    /* roar_backend used on GPU without NPU (ROAR_BACKEND_VULKAN) */
} roar_model_info;
/* The catalog's GGUF files, in models.json order. */
ROAR_API int32_t roar_model_count(void);
ROAR_API roar_status roar_model_at(int32_t index, roar_model_info *out);
ROAR_API roar_status roar_model_find(const char *id, roar_model_info *out);
/* The unsized roar_model_info_init symbol initializes only the v0.1.0 struct prefix so binaries compiled against
 * v0.1.0 never overflow. C/C++ callers get the full struct through the macro below; FFI callers targeting v0.2+
 * should call roar_model_info_init_sized(info, sizeof(roar_model_info)) directly. */
ROAR_API void roar_model_info_init(roar_model_info *info);
ROAR_API void roar_model_info_init_sized(roar_model_info *info, size_t struct_size);
#define roar_model_info_init(p) roar_model_info_init_sized((p), sizeof(roar_model_info))

/* ---- WAV ---- */
/* Samples in a 16 kHz mono WAV (16-bit PCM or 32-bit float), or -1 with the reason in error (may be NULL). */
ROAR_API int64_t roar_wav_samples(const uint8_t *bytes, size_t size, char *error, size_t error_size);
/* Reads them into out, which must hold capacity >= roar_wav_samples(...). */
ROAR_API roar_status roar_wav_read(const uint8_t *bytes, size_t size, float *out, size_t capacity, char *error, size_t error_size);
/* Bytes a 16-bit PCM WAV of count samples takes; 0 when it would pass the format's 4 GB. */
ROAR_API size_t roar_wav_size_pcm16(size_t count);
ROAR_API roar_status roar_wav_write_pcm16(const float *samples, size_t count, uint8_t *out, size_t capacity);

/* ---- Live chunking ---- */
typedef enum roar_cut_reason { ROAR_CUT_PAUSE = 0, ROAR_CUT_EDGE = 1, ROAR_CUT_STOP = 2 } roar_cut_reason;

/* One stretch of the recording to transcribe: samples [start, end). With has_overlap it starts 1 s before the previous
 * piece's end. Indexes only: read the audio with roar_pcm16_to_float, so nothing is copied twice. */
typedef struct roar_piece {
    int32_t index;
    int32_t start;
    int32_t end;
    int32_t has_overlap;
    int32_t reason; /* roar_cut_reason */
} roar_piece;

typedef struct roar_chunker_params {
    size_t struct_size;
    int32_t rate;                /* 16000 */
    int32_t min_ms;              /* 12000; use 30000 when the model encodes on the CPU */
    int32_t max_ms;              /* 30000 */
    int32_t pause_ms;            /* 350 */
    int32_t fallback_window_ms;  /* 5000 */
    int32_t fallback_overlap_ms; /* 1000 */
    double voice_rms;            /* 0.004 */
} roar_chunker_params;
ROAR_API void roar_chunker_params_init(roar_chunker_params *params);

typedef struct roar_chunker roar_chunker;
/* params NULL means the defaults. NULL when out of memory or a value makes no sense. */
ROAR_API roar_chunker *roar_chunker_create(const roar_chunker_params *params);
ROAR_API void roar_chunker_free(roar_chunker *chunker);

/* The caller owns one buffer for the whole recording and passes its start every time; offset is where the new block is.
 * Feeds pcm[offset, offset + count) whose RMS (0..1) the caller knows. Returns 1 and fills piece when a cut fires. */
ROAR_API int32_t roar_chunker_feed(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count, double rms, roar_piece *piece);

/* What one microphone block was. */
typedef struct roar_block {
    size_t struct_size;
    double rms;
    float level;       /* for a waveform, 0 (-60 dBFS) to 1 */
    int32_t muted;     /* a full second of exact zeros from the start: the phone muted the microphone. The block isn't fed. */
    int32_t has_piece;
    roar_piece piece;
} roar_block;
ROAR_API void roar_block_init(roar_block *block);
/* The same for a live recording, also measuring the block. */
ROAR_API roar_status roar_chunker_capture(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count, roar_block *out);

typedef enum roar_finish_kind {
    ROAR_FINISH_SILENT = 0,  /* nothing was said */
    ROAR_FINISH_SINGLE = 1,  /* no piece was cut: transcribe [start, end) whole */
    ROAR_FINISH_STREAMED = 2 /* pieces were cut: transcribe tail too when has_tail */
} roar_finish_kind;
typedef struct roar_finish {
    size_t struct_size;
    int32_t kind;
    int32_t start, end;
    int32_t has_tail;
    roar_piece tail;
    int64_t audio_ms; /* speech and its margins */
} roar_finish;
ROAR_API void roar_finish_init(roar_finish *finish);
ROAR_API roar_status roar_chunker_finish(roar_chunker *chunker, const int16_t *pcm, int32_t strict, roar_finish *out);
/* The whole recording's speech as [start, end), or everything recorded when no speech was found; 0 when nothing was recorded. */
ROAR_API int32_t roar_chunker_speech_span(const roar_chunker *chunker, int32_t strict, int32_t *start, int32_t *end);
/* One line for a log about its cuts. Free with roar_string_free. */
ROAR_API char *roar_chunker_describe(const roar_chunker *chunker);

/* Samples a piece takes as float: end - start, at least ROAR_MIN_PIECE_SAMPLES. */
ROAR_API size_t roar_piece_samples(int32_t start, int32_t end);
/* Converts pcm[start, end) to float (/32768) and pads with zeros up to capacity. */
ROAR_API roar_status roar_pcm16_to_float(const int16_t *pcm, int32_t start, int32_t end, float *out, size_t capacity);

/* ---- Splitting a finished recording ---- */
typedef struct roar_pieces roar_pieces;
/* Pieces of at most 30 s: none for an empty recording, one when it is that short, else cut as live audio is. A piece under
 * ROAR_MIN_PIECE_SAMPLES is padded with zeros, so its audio can be longer than end - start. A piece's audio may point into
 * samples, so keep samples until roar_pieces_free. */
ROAR_API roar_status roar_split(const float *samples, size_t count, int32_t strict, roar_pieces **out);
ROAR_API int32_t roar_pieces_count(const roar_pieces *pieces);
ROAR_API roar_status roar_pieces_get(const roar_pieces *pieces, int32_t index, roar_piece *piece, const float **pcm, size_t *count);
ROAR_API void roar_pieces_free(roar_pieces *pieces);

/* Joins the texts of two consecutive pieces: aligns the words repeated across an overlap, and doesn't make a sentence
 * break of a pause for thought. hints (", "-separated, may be NULL) keep their capitals. NULL when out of memory. */
ROAR_API char *roar_merge_texts(const char *prev, const char *next, int32_t has_overlap, const char *hints);

/* Threads for a model: the cores outside the slowest cluster, from each core's top frequency (0 when unknown), 2 to 6. */
ROAR_API int32_t roar_threads_for(const int64_t *max_freqs, int32_t count, int32_t cores);

/* ---- Cancelling ---- */
/* Stops one numbered job and no other. Any thread may call roar_cancel, also while a transcription runs or an engine is
 * being freed. Job numbers are the caller's, never 0. Only the last cancelled number is remembered. */
typedef struct roar_canceller roar_canceller;
ROAR_API roar_canceller *roar_canceller_create(void);
ROAR_API void roar_cancel(roar_canceller *canceller, int64_t job);
ROAR_API void roar_canceller_free(roar_canceller *canceller);

/* ---- Engine ---- */
typedef enum roar_backend {
    ROAR_BACKEND_CPU = 0,
    ROAR_BACKEND_GPU = 1,     /* first hardware GPU found */
    ROAR_BACKEND_HEXAGON = 2,
    ROAR_BACKEND_OPENCL = 3,  /* deprecated: OpenCL was removed, loading fails with ROAR_ERR_BACKEND; use VULKAN */
    ROAR_BACKEND_VULKAN = 4,
    ROAR_BACKEND_AUTO = 5     /* tries Hexagon+GPU decoder, Hexagon+CPU decoder, GPU, then CPU */
} roar_backend;

typedef struct roar_engine_params {
    size_t struct_size;
    const char *model_path;
    int32_t backend;                /* ROAR_BACKEND_GPU/HEXAGON/VULKAN fail with ROAR_ERR_BACKEND if absent */
    int32_t threads;                /* 1 to 8 */
    int32_t decoder_backend;        /* CPU, GPU, VULKAN, or AUTO (GPU if present, else CPU) for HEXAGON */
    const char *dsp_lib_dir;        /* directory holding libroar_dsp_skel_v*.so; NULL falls back to env */
    const char *pipeline_cache_dir; /* directory for Vulkan pipeline cache; NULL uses env; first Vulkan load in process only */
    int32_t low_priority;           /* non-zero requests low Vulkan GPU queue priority; first Vulkan load in process only */
} roar_engine_params;
/* The unsized roar_engine_params_init symbol initializes only the v0.1.0 struct prefix so binaries compiled against
 * v0.1.0 never overflow. C/C++ callers get the full struct through the macro below; FFI callers targeting v0.2+
 * should call roar_engine_params_init_sized(params, sizeof(roar_engine_params)) directly. */
ROAR_API void roar_engine_params_init(roar_engine_params *params);
ROAR_API void roar_engine_params_init_sized(roar_engine_params *params, size_t struct_size);
#define roar_engine_params_init(p) roar_engine_params_init_sized((p), sizeof(roar_engine_params))

typedef struct roar_engine roar_engine;
/* detail (may be NULL) receives the engine's own name for what happened; it lives as long as the library. */
ROAR_API roar_status roar_engine_load(const roar_engine_params *params, roar_engine **out, const char **detail);
ROAR_API void roar_engine_free(roar_engine *engine);
/* Backend actually loaded for the engine's encoder and decoder (ROAR_BACKEND_CPU when engine is NULL). */
ROAR_API roar_backend roar_engine_backend(const roar_engine *engine);
ROAR_API roar_backend roar_engine_decoder_backend(const roar_engine *engine);

typedef struct roar_run_params {
    size_t struct_size;
    const char *hints;         /* ", "-separated, what matters most last; NULL for none */
    const char *language;      /* short code carried from an earlier piece; NULL detects it */
    roar_canceller *canceller; /* may be NULL */
    int64_t job;
} roar_run_params;
ROAR_API void roar_run_params_init(roar_run_params *params);

typedef struct roar_timings { double mel_ms, encode_ms, decode_ms, total_ms; } roar_timings;
typedef struct roar_result roar_result;

/* Transcribes one piece (at most 30 s for Whisper). Hints the model refuses, or a language it doesn't have, never cost the
 * words: it runs again without them. *out is set whenever the engine ran, also on failure, and must be freed. */
ROAR_API roar_status roar_transcribe(roar_engine *engine, const float *samples, size_t count, const roar_run_params *params, roar_result **out);
/* The same for a recording of any length: roar_split, each piece with the language heard in the first, roar_merge_texts. */
ROAR_API roar_status roar_transcribe_long(roar_engine *engine, const float *samples, size_t count, int32_t strict, const roar_run_params *params, roar_result **out);

/* These live as long as the result. */
ROAR_API const char *roar_result_text(const roar_result *result);     /* NULL when it failed or was cancelled */
/* The language detected, or the one passed in roar_run_params when the model used it; NULL when neither. */
ROAR_API const char *roar_result_language(const roar_result *result);
ROAR_API const char *roar_result_detail(const roar_result *result);   /* how it ended, by the engine's name for it */
ROAR_API roar_timings roar_result_timings(const roar_result *result);
ROAR_API void roar_result_free(roar_result *result);

/* ---- Live text ---- */
/* Text while someone is still speaking, from any model: the phrase being spoken is transcribed again and again, and locked
 * at a pause. Before that, words lock when two guesses in a row agree on them, except the last two. committed + partial,
 * joined exactly as they are, is the text so far. committed only ever grows, and not always by whole words: "pin" may go on
 * as "pin.kt". partial is a guess: it may change or shrink, and starts with a space when one belongs between the two.
 *
 * One thread may call roar_live_feed and roar_live_finish while another, the worker, calls everything else: feeding never
 * waits for a transcription, so it is safe on an audio thread. Free it when neither is using it.
 *
 *   audio thread:  roar_live_feed(live, pcm, count, &fed); if (fed.ready) wake the worker
 *   worker:        do roar_live_step(live, engine, canceller, job, &update); while (update.ran);
 *   at the end:    roar_live_finish(live, NULL, NULL), then steps until update.done: committed is the final text */
typedef struct roar_live roar_live;

typedef struct roar_live_params {
    size_t struct_size;
    int32_t first_ms;    /* 800: speech needed before a phrase's first guess */
    /* 0: by the processor that ran last. NPU 600; GPU 800; CPU 1200, and guesses take at most half of the time. A guess never
     * starts sooner after the previous one started than that one took. While a run takes over 2.5 s there are no guesses at
     * all, only locked phrases. */
    int32_t interval_ms;
    int32_t min_ms;      /* 2000: shortest phrase locked at a pause */
    int32_t max_ms;      /* 20000: longest phrase; at most 30000 */
    int32_t pause_ms;    /* 700 */
    int32_t strict;      /* roar_model_info.strict */
    const char *hints;   /* as in roar_run_params; copied */
    const char *language; /* as in roar_run_params; copied. NULL: the one heard in the first phrase */
} roar_live_params;
ROAR_API void roar_live_params_init_sized(roar_live_params *params, size_t struct_size);
#define roar_live_params_init(p) roar_live_params_init_sized((p), sizeof(roar_live_params))

/* params NULL means the defaults. NULL when out of memory or a value makes no sense. */
ROAR_API roar_live *roar_live_create(const roar_live_params *params);
ROAR_API void roar_live_free(roar_live *live);

typedef struct roar_live_fed {
    size_t struct_size;
    float level;   /* for a waveform, 0 (-60 dBFS) to 1 */
    int32_t muted; /* a full second of exact zeros from the start: the microphone is muted */
    int32_t ready; /* there is something for the worker to do */
} roar_live_fed;
ROAR_API void roar_live_fed_init(roar_live_fed *fed);
/* Adds audio of any length; it is copied. out may be NULL. ROAR_ERR_INVALID_ARG after roar_live_finish. */
ROAR_API roar_status roar_live_feed(roar_live *live, const int16_t *pcm, size_t count, roar_live_fed *out);
ROAR_API roar_status roar_live_feed_float(roar_live *live, const float *samples, size_t count, roar_live_fed *out);
/* No more audio. hints replace the earlier ones for what is left; NULL keeps them. out (may be NULL) says whether anything
 * was said and for how long; its samples and tail are of no use here. Step on until done, also when nothing was said. */
ROAR_API roar_status roar_live_finish(roar_live *live, const char *hints, roar_finish *out);

typedef struct roar_live_update {
    size_t struct_size;
    const char *committed; /* never NULL; both live until the worker's next call on this roar_live */
    const char *partial;
    const char *language;  /* carried language, or NULL */
    int32_t changed;       /* committed or partial differs from the last update given */
    int32_t ran;           /* roar_live_step transcribed something: call it again */
    int32_t done;          /* finished: committed is the whole text and partial is empty */
} roar_live_update;
ROAR_API void roar_live_update_init(roar_live_update *update);
/* Transcribes the next thing due, if any, and gives the text so far. A failed guess is only skipped. When a phrase fails or is
 * cancelled this returns why, and the phrase stays due, so stepping again tries it again. canceller may be NULL. */
ROAR_API roar_status roar_live_step(roar_live *live, roar_engine *engine, roar_canceller *canceller, int64_t job, roar_live_update *out);

/* The two halves of roar_live_step, for hosts that run the engine themselves. */
typedef struct roar_live_job {
    size_t struct_size;
    int32_t final_phrase; /* 0 for a guess, whose failure can be ignored */
    int32_t start, end;   /* samples since the beginning */
    size_t samples;       /* what roar_live_audio writes, padding included */
    const char *hints;    /* or NULL; both live until the worker's next call */
    const char *language;
} roar_live_job;
ROAR_API void roar_live_job_init(roar_live_job *job);
/* Returns 1 and fills job when something is due. A job not accepted is dropped if a guess, and given again if a phrase. */
ROAR_API int32_t roar_live_next(roar_live *live, roar_live_job *job);
/* The current job's audio, padded as roar_piece_samples says. */
ROAR_API roar_status roar_live_audio(roar_live *live, float *out, size_t capacity);
/* The current job's outcome. text NULL: it failed. ms is how long it took, and backend is what ran the encoder. */
ROAR_API roar_status roar_live_accept(roar_live *live, const char *text, const char *language, double ms, roar_backend backend);
/* The text so far. */
ROAR_API roar_status roar_live_text(roar_live *live, roar_live_update *out);

#ifdef __cplusplus
}
#endif
#endif
