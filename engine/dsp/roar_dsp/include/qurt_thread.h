// SPDX-License-Identifier: MIT
// Open QuRT thread declarations.
// Source: oxstack/oxe npu/oxn/dsp/open_abi/threads.h @ fd0f0088 (MIT).
#ifndef ROAR_DSP_QURT_THREAD_H
#define ROAR_DSP_QURT_THREAD_H

#include <stddef.h>
#include <stdint.h>

typedef uint32_t qurt_thread_t;

typedef struct {
    uint32_t max_hthreads;
} qurt_sysenv_max_hthreads_t;

extern int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t *mh);

enum {
    QURT_ENOTHREAD = 30,
};

// Thread attribute struct layout from oxe open_abi/threads.h (MIT), 36 bytes.
typedef struct {
    char     name[16];
    uint16_t reserved;
    uint16_t priority;
    uint8_t  flags;
    uint8_t  affinity;
    uint16_t timetest;
    uint32_t stack_size;
    void    *stack;
    uint32_t extra;
} qurt_thread_attr_t;

#ifdef __hexagon__
_Static_assert(sizeof(qurt_thread_attr_t) == 36, "qurt_thread_attr_t size");
#endif

static inline void qurt_thread_attr_init(qurt_thread_attr_t *a) {
    *a = (qurt_thread_attr_t){ .affinity = 255, .timetest = 0xfffe };
}

static inline void qurt_thread_attr_set_stack_addr(qurt_thread_attr_t *a, void *p) {
    a->stack = p;
}

static inline void qurt_thread_attr_set_stack_size(qurt_thread_attr_t *a, unsigned n) {
    a->stack_size = n;
}

static inline void qurt_thread_attr_set_priority(qurt_thread_attr_t *a, int p) {
    a->priority = (uint16_t)p;
}

static inline void qurt_thread_attr_set_name(qurt_thread_attr_t *a, const char *name) {
    size_t i = 0;
    if (name) {
        while (i < sizeof(a->name) - 1 && name[i] != '\0') {
            a->name[i] = name[i];
            i++;
        }
    }
    while (i < sizeof(a->name)) {
        a->name[i++] = '\0';
    }
}

extern int           qurt_thread_create(qurt_thread_t *tid, const qurt_thread_attr_t *attr, void (*entry)(void *), void *arg);
extern int           qurt_thread_join(qurt_thread_t tid, int *status);
extern _Noreturn void qurt_thread_exit(int status);
extern qurt_thread_t qurt_thread_get_id(void);
extern int           qurt_thread_get_priority(qurt_thread_t tid);

#endif /* ROAR_DSP_QURT_THREAD_H */
