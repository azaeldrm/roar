/* Roar's platform-neutral C ABI: on-device speech to text for any host that can call C.
 *
 * Implements the shared Draft 6 engine contract (ROAR_ABI_VERSION = 1).
 * Rules that hold for every function:
 *  - Strings are UTF-8 and NUL-terminated. Audio is 16 kHz mono f32 PCM.
 *  - Nothing throws or unwinds across this boundary. Functions return a roar_status or documented sentinel.
 *  - Every public option/result/event struct starts with struct_size; initialize with its *_init(p, sizeof(*p)).
 *  - One job at a time per roar_engine (a second concurrent job fails immediately with ROAR_ERR_ENGINE_BUSY).
 *  - roar_cancel, roar_yield, roar_resume, and roar_hardware_listener_set are safe from any thread.
 *  - roar_last_error() returns UTF-8 detail for this thread's last failed roar_* call, never NULL.
 *  - No spoken words are ever passed to the log or hardware event callbacks.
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

#define ROAR_ABI_VERSION 1
#define ROAR_SAMPLE_RATE 16000
/* Shortest piece (1.1 s): roar_split and roar_piece_samples pad shorter ones with zeros after the speech. */
#define ROAR_MIN_PIECE_SAMPLES 17600
/* Longest single piece (30 s): longer recordings are split, or Whisper drops sentences. */
#define ROAR_MAX_PIECE_SAMPLES 480000

/* ---- Status, route, log, and hardware events (Sections 3, 4, 5a) ---- */
typedef enum roar_status {
    ROAR_OK = 0,
    ROAR_ERR_INVALID_USE = 1,
    ROAR_ERR_OUT_OF_MEMORY = 2,
    ROAR_ERR_MODEL_INVALID = 3,
    ROAR_ERR_HARDWARE_FAILED = 4,
    ROAR_ERR_NPU_BUSY = 5,
    ROAR_ERR_ENGINE_BUSY = 6,
    ROAR_ERR_CANCELLED = 7,
    ROAR_ERR_TIMEOUT = 8,
    ROAR_ERR_INPUT = 9,
    ROAR_ERR_INPUT_TOO_LONG = 10,
    ROAR_ERR_PERMISSION = 11,
    ROAR_ERR_INTERNAL = 12
} roar_status;

typedef enum roar_route {
    ROAR_ROUTE_AUTO = 0,
    ROAR_ROUTE_NPU = 1,
    ROAR_ROUTE_GPU = 2,
    ROAR_ROUTE_CPU = 3
} roar_route;

typedef enum roar_log_level {
    ROAR_LOG_INFO = 0,
    ROAR_LOG_WARN = 1
} roar_log_level;

typedef void (*roar_log_fn)(int32_t level, const char *line, void *user);

typedef enum roar_hardware_event_type {
    ROAR_EVENT_YIELDED = 0,
    ROAR_EVENT_RESUMED = 1,
    ROAR_EVENT_WAITING = 2,
    ROAR_EVENT_FELL_BACK = 3,
    ROAR_EVENT_RETURNED = 4,
    ROAR_EVENT_NPU_DROPPED = 5
} roar_hardware_event_type;

typedef enum roar_hardware_reason {
    ROAR_REASON_NONE = 0,
    ROAR_REASON_NPU_BUSY = 1,
    ROAR_REASON_NPU_FAILED = 2,
    ROAR_REASON_NOT_SUPPORTED = 3,
    ROAR_REASON_APP_REQUEST = 4
} roar_hardware_reason;

typedef struct roar_hardware_event {
    size_t  struct_size;
    int32_t type;        /* roar_hardware_event_type */
    int32_t route;       /* roar_route */
    int32_t reason;      /* roar_hardware_reason */
    int64_t job;         /* 0: no job */
    double  waited_ms;
} roar_hardware_event;

typedef void (*roar_hardware_fn)(const roar_hardware_event *event, void *user);

/* Returns 1 to continue, 0 to stop (normal return with out->stopped = 1). */
typedef int32_t (*roar_transcribe_fn)(const char *committed, const char *partial, void *user);

ROAR_API int32_t roar_abi_version(void);
ROAR_API const char *roar_status_name(roar_status status);
/* Frees a string returned as char * by this library. NULL is fine. */
ROAR_API void roar_string_free(char *s);
/* Monotonic job counter starting at 1, staying below 2^53. Thread-safe. */
ROAR_API int64_t roar_next_job(void);
/* UTF-8 detail for this thread's last failed roar_* call. Never NULL; never freed; valid until next roar_* call on this thread. */
ROAR_API const char *roar_last_error(void);
/* Where Roar's own log lines (statuses and timings) go; NULL drops them. Thread-safe. */
ROAR_API void roar_log_set(roar_log_fn fn, void *user);

/* ---- Models ---- */
typedef struct roar_model_info {
    size_t struct_size;
    const char *id;
    const char *name;
    const char *family;
    const char *license;
    int64_t memory_bytes;
    const char *file_name;
    uint64_t size;
    const char *sha256;
    const char *url;
    int32_t gpu;
    int32_t hints;
    int32_t strict;
    int32_t npu;
} roar_model_info;

ROAR_API void roar_model_info_init(roar_model_info *p, size_t struct_size);
ROAR_API int32_t roar_model_count(void);
ROAR_API roar_status roar_model_at(int32_t index, roar_model_info *out);
ROAR_API roar_status roar_model_find(const char *id, roar_model_info *out);

/* ---- Engine (Sections 1, 2, 4, 5) ---- */
typedef struct roar_engine roar_engine;

typedef struct roar_options {
    size_t struct_size;
    const char *model_path;
    int32_t route;                  /* roar_route, default ROAR_ROUTE_AUTO (0) */
    int32_t threads;                /* 0: engine picks */
    int32_t low_priority;           /* default 1 (true) */
    int32_t npu_wait_ms;            /* default 250 */
    const char *dsp_lib_dir;        /* optional, NULL uses env */
    const char *pipeline_cache_dir; /* optional, NULL uses env */
    int32_t strict;                 /* -1: auto from model/catalog, 0: false, 1: true */
    int32_t disable_vulkan;         /* 0: allow Vulkan, 1: disable Vulkan (crash guard) */
    int32_t skip_routes;            /* bitmask of (1 << roar_route) for AUTO to skip (NPU=2, GPU=4, CPU=8); 0 default */
} roar_options;

typedef struct roar_transcribe_params {
    size_t struct_size;
    const float *samples;
    size_t sample_count;
    int64_t job;                 /* 0: engine allocates via roar_next_job() */
    roar_transcribe_fn listener; /* may be NULL */
    void *listener_user;
    const char *hints;           /* ", "-separated, may be NULL */
    const char *language;        /* short code, may be NULL */
    int32_t strict;              /* -1: use engine default, 0: false, 1: true */
} roar_transcribe_params;

typedef struct roar_result {
    size_t struct_size;
    int64_t job;
    int32_t route;               /* roar_route actually used */
    int32_t fell_back;           /* 0/1 */
    int32_t fallback_reason;     /* roar_hardware_reason */
    double hardware_wait_ms;
    double first_output_ms;
    double total_ms;
    int32_t stopped;             /* 0/1: listener returned 0 */
    char *text;                  /* owned UTF-8; freed by roar_result_free */
    char *language;              /* owned UTF-8 or NULL; freed by roar_result_free */
    char *route_detail;          /* owned UTF-8 e.g. "NPU", "Vulkan", "CPU"; freed by roar_result_free */
    int64_t audio_ms;
    double mel_ms;
    double encode_ms;
    double decode_ms;
    double swap_ms;              /* model swap/reload time during this job (ms) */
} roar_result;

ROAR_API void roar_options_init(roar_options *p, size_t struct_size);
ROAR_API void roar_transcribe_params_init(roar_transcribe_params *p, size_t struct_size);
ROAR_API void roar_result_init(roar_result *p, size_t struct_size);
ROAR_API void roar_result_free(roar_result *p);

ROAR_API roar_status roar_load(const roar_options *p, roar_engine **out);
ROAR_API void roar_unload(roar_engine *engine);
ROAR_API roar_status roar_verify_model(const char *model);
ROAR_API roar_status roar_get_model_info(const roar_engine *engine, roar_model_info *out);
ROAR_API roar_status roar_transcribe(roar_engine *engine, const roar_transcribe_params *p, roar_result *out);
ROAR_API void roar_cancel(roar_engine *engine, int64_t job);
ROAR_API roar_status roar_yield(roar_engine *engine, int32_t timeout_ms);
ROAR_API roar_status roar_resume(roar_engine *engine);
ROAR_API void roar_hardware_listener_set(roar_engine *engine, roar_hardware_fn fn, void *user);

ROAR_API roar_route roar_active_route(const roar_engine *engine);
ROAR_API int32_t roar_is_hardware_yielded(const roar_engine *engine);
ROAR_API int32_t roar_is_supported(roar_route route, const char *dsp_lib_dir);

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
ROAR_API void roar_chunker_params_init(roar_chunker_params *p, size_t struct_size);

typedef struct roar_chunker roar_chunker;
ROAR_API roar_chunker *roar_chunker_create(const roar_chunker_params *params);
ROAR_API void roar_chunker_free(roar_chunker *chunker);

ROAR_API int32_t roar_chunker_feed(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count, double rms, roar_piece *piece);

typedef struct roar_block {
    size_t struct_size;
    double rms;
    float level;
    int32_t muted;
    int32_t has_piece;
    roar_piece piece;
} roar_block;
ROAR_API void roar_block_init(roar_block *p, size_t struct_size);
ROAR_API roar_status roar_chunker_capture(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count, roar_block *out);

typedef enum roar_finish_kind {
    ROAR_FINISH_SILENT = 0,
    ROAR_FINISH_SINGLE = 1,
    ROAR_FINISH_STREAMED = 2
} roar_finish_kind;

typedef struct roar_finish {
    size_t struct_size;
    int32_t kind;
    int32_t start;
    int32_t end;
    int32_t has_tail;
    roar_piece tail;
    int64_t audio_ms;
} roar_finish;
ROAR_API void roar_finish_init(roar_finish *p, size_t struct_size);
ROAR_API roar_status roar_chunker_finish(roar_chunker *chunker, const int16_t *pcm, int32_t strict, roar_finish *out);
ROAR_API int32_t roar_chunker_speech_span(const roar_chunker *chunker, int32_t strict, int32_t *start, int32_t *end);
ROAR_API char *roar_chunker_describe(const roar_chunker *chunker);

ROAR_API size_t roar_piece_samples(int32_t start, int32_t end);
ROAR_API roar_status roar_pcm16_to_float(const int16_t *pcm, int32_t start, int32_t end, float *out, size_t capacity);

/* ---- Splitting a finished recording ---- */
typedef struct roar_pieces roar_pieces;
ROAR_API roar_status roar_split(const float *samples, size_t count, int32_t strict, roar_pieces **out);
ROAR_API int32_t roar_pieces_count(const roar_pieces *pieces);
ROAR_API roar_status roar_pieces_get(const roar_pieces *pieces, int32_t index, roar_piece *piece, const float **pcm, size_t *count);
ROAR_API void roar_pieces_free(roar_pieces *pieces);

ROAR_API char *roar_merge_texts(const char *prev, const char *next, int32_t has_overlap, const char *hints);
ROAR_API int32_t roar_threads_for(const int64_t *max_freqs, int32_t count, int32_t cores);

/* ---- Live text ---- */
typedef struct roar_live roar_live;

typedef struct roar_live_params {
    size_t struct_size;
    int32_t first_ms;
    int32_t interval_ms;
    int32_t min_ms;
    int32_t max_ms;
    int32_t pause_ms;
    int32_t strict;
    const char *hints;
    const char *language;
} roar_live_params;
ROAR_API void roar_live_params_init(roar_live_params *p, size_t struct_size);

ROAR_API roar_live *roar_live_create(const roar_live_params *params);
ROAR_API void roar_live_free(roar_live *live);

typedef struct roar_live_fed {
    size_t struct_size;
    float level;
    int32_t muted;
    int32_t ready;
} roar_live_fed;
ROAR_API void roar_live_fed_init(roar_live_fed *p, size_t struct_size);
ROAR_API roar_status roar_live_feed(roar_live *live, const int16_t *pcm, size_t count, roar_live_fed *out);
ROAR_API roar_status roar_live_feed_float(roar_live *live, const float *samples, size_t count, roar_live_fed *out);
ROAR_API roar_status roar_live_finish(roar_live *live, const char *hints, roar_finish *out);

typedef struct roar_live_update {
    size_t struct_size;
    const char *committed;
    const char *partial;
    const char *language;
    int32_t changed;
    int32_t ran;
    int32_t done;
} roar_live_update;
ROAR_API void roar_live_update_init(roar_live_update *p, size_t struct_size);
ROAR_API roar_status roar_live_step(roar_live *live, roar_engine *engine, int64_t job, roar_live_update *out);

typedef struct roar_live_job {
    size_t struct_size;
    int32_t final_phrase;
    int32_t start;
    int32_t end;
    size_t samples;
    const char *hints;
    const char *language;
} roar_live_job;
ROAR_API void roar_live_job_init(roar_live_job *p, size_t struct_size);
ROAR_API int32_t roar_live_next(roar_live *live, roar_live_job *job);
ROAR_API roar_status roar_live_audio(roar_live *live, float *out, size_t capacity);
ROAR_API roar_status roar_live_accept(roar_live *live, const char *text, const char *language, double ms, roar_route route);
ROAR_API roar_status roar_live_text(roar_live *live, roar_live_update *out);

#ifdef __cplusplus
}
#endif
#endif
