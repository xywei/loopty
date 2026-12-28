# SPDX-License-Identifier: MIT
"""Optional CPython C-API fast-dispatch accelerator for :class:`CallPlan`.

Compiles a tiny (~350-line) CPython extension module on first use and caches
the resulting shared library persistently in Loopty's C cache directory.
Provides:

- ``FastPlan``: bounded (LRU), thread-safe (``pthread_mutex_t``) C-level layout
  table holding **zero** references to user NumPy arrays. On a layout hit,
  extracts ``Py_buffer`` descriptors (pointer, shape, strides, format/byteorder,
  itemsize, readonly, C-contiguity) directly in C, runs byte-range overlap
  checks on every written buffer, invokes the compiled C99 entry-check function
  when value checks are active, and calls the uniform-ABI kernel trampoline
  with the GIL released.
- ``FastBound``: bound callable holding fixed arrays, verifying unchanged
  address + layout via ``PyObject_GetBuffer`` in C, running value checks when
  active, supporting zero-copy same-layout buffer swaps, and invoking the
  kernel trampoline directly.

Gracefully degrades to ``None`` if ``Python.h`` or a C99 compiler is
unavailable; :class:`~loopty.backends.call_plan.CallPlan` then executes the
exact same contract semantics in pure Python.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module.
- **Zero eager ``islpy``, ``numpy``, or ``loopty.schedule`` imports**.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Any

__all__ = [
    "FAST_DISPATCH_EC_BASE",
    "FAST_DISPATCH_MISS",
    "FAST_DISPATCH_OK",
    "FAST_DISPATCH_POSSIBLE_OVERLAP",
    "load_fast_dispatch_module",
]

FAST_DISPATCH_OK = 0
FAST_DISPATCH_MISS = -1
FAST_DISPATCH_POSSIBLE_OVERLAP = -2
FAST_DISPATCH_EC_BASE = -100

_LOCK = threading.RLock()
_CACHED_MOD: Any = None
_TRIED_LOAD: bool = False

_EXT_VERSION = "v4"

_C_SOURCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(Py_GIL_DISABLED)
#if defined(_WIN32)
#include <windows.h>
typedef CRITICAL_SECTION loopty_mutex_t;
static inline void loopty_mutex_init(loopty_mutex_t *m) {
    InitializeCriticalSection(m);
}
static inline void loopty_mutex_destroy(loopty_mutex_t *m) { DeleteCriticalSection(m); }
static inline void loopty_mutex_lock(loopty_mutex_t *m) { EnterCriticalSection(m); }
static inline void loopty_mutex_unlock(loopty_mutex_t *m) { LeaveCriticalSection(m); }
#else
#include <pthread.h>
typedef pthread_mutex_t loopty_mutex_t;
static inline void loopty_mutex_init(loopty_mutex_t *m) { pthread_mutex_init(m, NULL); }
static inline void loopty_mutex_destroy(loopty_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void loopty_mutex_lock(loopty_mutex_t *m) { pthread_mutex_lock(m); }
static inline void loopty_mutex_unlock(loopty_mutex_t *m) { pthread_mutex_unlock(m); }
#endif
#else
typedef int loopty_mutex_t;
static inline void loopty_mutex_init(loopty_mutex_t *m) { *m = 0; }
static inline void loopty_mutex_destroy(loopty_mutex_t *m) { (void)m; }
static inline void loopty_mutex_lock(loopty_mutex_t *m) { (void)m; }
static inline void loopty_mutex_unlock(loopty_mutex_t *m) { (void)m; }
#endif

#define LOOPTY_MAX_BUFS 64
#define LOOPTY_MAX_NDIM 8
#define LOOPTY_MAX_FMT 16
#define LOOPTY_MAX_SCALARS 64
#define LOOPTY_MAX_SLOTS 64

typedef void (*loopty_trampoline_fn)(void *const *, const int64_t *, const double *);
typedef int32_t (*loopty_entry_check_fn)(
    const uintptr_t *, const int64_t *, const int64_t *, const int64_t *);

typedef struct {
    int ndim;
    int readonly;
    int c_contig;
    Py_ssize_t itemsize;
    int64_t numel;
    int64_t low_rel;
    int64_t high_rel;
    uintptr_t dummy_ptr;
    Py_ssize_t shape[LOOPTY_MAX_NDIM];
    Py_ssize_t strides[LOOPTY_MAX_NDIM];
    char fmt[LOOPTY_MAX_FMT];
} BufLayout;

typedef struct {
    int in_use;
    uint64_t lru_tick;
    int n_bufs;
    BufLayout bufs[LOOPTY_MAX_BUFS];
    int n_key_scalars;
    int64_t key_scalars[LOOPTY_MAX_SCALARS];
    int n_i64;
    int64_t i64_base[LOOPTY_MAX_SCALARS];
    int n_f64;
    double f64_base[LOOPTY_MAX_SCALARS];
    int n_extents;
    int64_t extents_flat[LOOPTY_MAX_BUFS * LOOPTY_MAX_NDIM];
    int64_t strides_flat[LOOPTY_MAX_BUFS * LOOPTY_MAX_NDIM];
    int n_ec_sizes;
    int64_t ec_sizes[LOOPTY_MAX_SCALARS];
} LayoutSlot;

/* Parameter binding kind for user args */
#define PKIND_BUF 0
#define PKIND_I64_KEY 1   /* size/int scalar included in layout key */
#define PKIND_F64_VAL 2   /* Real scalar: type-checked, value NOT in layout key */
#define PKIND_CPX_VAL 3   /* Complex scalar: (re, im) into f64_args */
#define PKIND_I64_VAL 4   /* non-size int scalar (value bounds checked separately) */
#define PKIND_SLOW    5   /* always fall back to Python slow path */

typedef struct {
    PyObject_HEAD
    loopty_mutex_t lock;
    uint64_t tick;
    int max_slots;
    int n_slots;
    LayoutSlot *slots;

    loopty_trampoline_fn trampoline;
    loopty_entry_check_fn entry_check;
    int has_value_checks;
    int has_slow_only;
    PyObject *ndarray_type;

    int n_user_params;
    PyObject **param_names;      /* owned refs to interned unicode strings */
    int *param_kinds;            /* PKIND_* */
    int *param_target_idx;       /* buf_idx or i64_idx or f64_idx */
    int *param_key_idx;          /* index into key_scalars if PKIND_I64_KEY, else -1 */

    int n_bufs;
    uint64_t written_mask;
    int n_key_scalars;
    int n_i64;
    int n_f64;
} FastPlanObject;

static inline int check_buf_matches(const Py_buffer *v, const BufLayout *bl) {
    if (v->ndim != bl->ndim || v->itemsize != bl->itemsize ||
        v->readonly != bl->readonly) {
        return 0;
    }
    const char *fmt = v->format ? v->format : "B";
    if (strcmp(fmt, bl->fmt) != 0) {
        return 0;
    }
    for (int d = 0; d < bl->ndim; ++d) {
        if (v->shape[d] != bl->shape[d] || v->strides[d] != bl->strides[d]) {
            return 0;
        }
    }
    int cc = PyBuffer_IsContiguous(v, 'C') ? 1 : 0;
    if (cc != bl->c_contig) {
        return 0;
    }
    return 1;
}

static inline int check_bound_buf_matches(
    const Py_buffer *v, const BufLayout *bl, uintptr_t exp_ptr
) {
    if (v->ndim != bl->ndim || v->itemsize != bl->itemsize ||
        v->readonly != bl->readonly) {
        return 0;
    }
    if (bl->numel > 0 && (uintptr_t)v->buf != exp_ptr) {
        return 0;
    }
    for (int d = 0; d < bl->ndim; ++d) {
        if (v->shape[d] != bl->shape[d] || v->strides[d] != bl->strides[d]) {
            return 0;
        }
    }
    const char *fmt = v->format ? v->format : "B";
    if (fmt[0] != bl->fmt[0] || strcmp(fmt, bl->fmt) != 0) {
        return 0;
    }
    return 1;
}

static inline int check_overlap_ranges(
    int n_bufs,
    uint64_t written_mask,
    const uintptr_t *ptrs,
    const BufLayout *bufs
) {
    uintptr_t lo[LOOPTY_MAX_BUFS];
    uintptr_t hi[LOOPTY_MAX_BUFS];
    for (int i = 0; i < n_bufs; ++i) {
        if (bufs[i].numel > 0) {
            lo[i] = (uintptr_t)((int64_t)ptrs[i] + bufs[i].low_rel);
            hi[i] = (uintptr_t)((int64_t)ptrs[i] + bufs[i].high_rel);
        } else {
            lo[i] = 0;
            hi[i] = 0;
        }
    }
    for (int i = 0; i < n_bufs; ++i) {
        if (bufs[i].numel <= 0) continue;
        int i_written = (written_mask & (1ULL << i)) != 0;
        for (int j = i + 1; j < n_bufs; ++j) {
            if (bufs[j].numel <= 0) continue;
            if (!i_written && ((written_mask & (1ULL << j)) == 0)) continue;
            if (lo[i] < hi[j] && lo[j] < hi[i]) {
                return 1;
            }
        }
    }
    return 0;
}

static void FastPlan_dealloc(FastPlanObject *self) {
    loopty_mutex_destroy(&self->lock);
    if (self->slots) free(self->slots);
    if (self->param_names) {
        for (int i = 0; i < self->n_user_params; ++i) {
            Py_XDECREF(self->param_names[i]);
        }
        free(self->param_names);
    }
    if (self->param_kinds) free(self->param_kinds);
    if (self->param_target_idx) free(self->param_target_idx);
    if (self->param_key_idx) free(self->param_key_idx);
    Py_XDECREF(self->ndarray_type);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *FastPlan_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    FastPlanObject *self = (FastPlanObject *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    loopty_mutex_init(&self->lock);
    self->tick = 0;
    self->max_slots = LOOPTY_MAX_SLOTS;
    self->n_slots = 0;
    self->slots = NULL;
    self->trampoline = NULL;
    self->entry_check = NULL;
    self->ndarray_type = NULL;
    self->param_names = NULL;
    self->param_kinds = NULL;
    self->param_target_idx = NULL;
    self->param_key_idx = NULL;
    return (PyObject *)self;
}

static int FastPlan_init(FastPlanObject *self, PyObject *args, PyObject *kwds) {
    unsigned long long tramp_addr = 0, ec_addr = 0, written_mask = 0;
    int has_val_checks = 0, has_slow_only = 0, max_slots = LOOPTY_MAX_SLOTS;
    int n_bufs = 0, n_key_scalars = 0, n_i64 = 0, n_f64 = 0;
    PyObject *ndarray_type = NULL;
    PyObject *param_specs = NULL;

    if (!PyArg_ParseTuple(
            args, "KKKiiOiiiiOi",
            &tramp_addr, &ec_addr, &written_mask,
            &has_val_checks, &has_slow_only,
            &ndarray_type,
            &n_bufs, &n_key_scalars, &n_i64, &n_f64,
            &param_specs, &max_slots)) {
        return -1;
    }
    if (n_bufs < 0 || n_bufs > LOOPTY_MAX_BUFS ||
        n_key_scalars < 0 || n_key_scalars > LOOPTY_MAX_SCALARS ||
        n_i64 < 0 || n_i64 > LOOPTY_MAX_SCALARS ||
        n_f64 < 0 || n_f64 > LOOPTY_MAX_SCALARS) {
        PyErr_SetString(
            PyExc_ValueError, "FastPlan argument count exceeds C fast limit");
        return -1;
    }
    if (max_slots < 1) max_slots = 1;
    if (max_slots > LOOPTY_MAX_SLOTS) max_slots = LOOPTY_MAX_SLOTS;

    Py_ssize_t n_params = PySequence_Length(param_specs);
    if (n_params < 0) return -1;

    size_t np = (size_t)(n_params > 0 ? n_params : 1);
    self->slots = (LayoutSlot *)calloc((size_t)max_slots, sizeof(LayoutSlot));
    self->param_names = (PyObject **)calloc(np, sizeof(PyObject *));
    self->param_kinds = (int *)calloc(np, sizeof(int));
    self->param_target_idx = (int *)calloc(np, sizeof(int));
    self->param_key_idx = (int *)calloc(np, sizeof(int));
    if (!self->slots || !self->param_names || !self->param_kinds ||
        !self->param_target_idx || !self->param_key_idx) {
        PyErr_NoMemory();
        return -1;
    }

    self->max_slots = max_slots;
    self->n_slots = 0;
    self->trampoline = (loopty_trampoline_fn)(uintptr_t)tramp_addr;
    self->entry_check = (loopty_entry_check_fn)(uintptr_t)ec_addr;
    self->has_value_checks = has_val_checks;
    self->has_slow_only = has_slow_only;
    Py_INCREF(ndarray_type);
    self->ndarray_type = ndarray_type;
    self->n_user_params = (int)n_params;
    self->n_bufs = n_bufs;
    self->written_mask = (uint64_t)written_mask;
    self->n_key_scalars = n_key_scalars;
    self->n_i64 = n_i64;
    self->n_f64 = n_f64;

    for (Py_ssize_t i = 0; i < n_params; ++i) {
        PyObject *item = PySequence_GetItem(param_specs, i);
        if (!item) return -1;
        PyObject *nm = NULL;
        int kind = 0, tidx = 0, kidx = -1;
        if (!PyArg_ParseTuple(item, "Uiii", &nm, &kind, &tidx, &kidx)) {
            Py_DECREF(item);
            return -1;
        }
        Py_INCREF(nm);
        PyUnicode_InternInPlace(&nm);
        self->param_names[i] = nm;
        self->param_kinds[i] = kind;
        self->param_target_idx[i] = tidx;
        self->param_key_idx[i] = kidx;
        Py_DECREF(item);
    }
    return 0;
}

static PyObject *FastPlan_register_layout(FastPlanObject *self, PyObject *args) {
    PyObject *buf_objs = NULL;
    PyObject *key_scalars_obj = NULL;
    PyObject *i64_obj = NULL;
    PyObject *f64_obj = NULL;
    PyObject *dummy_ptrs_obj = NULL;
    PyObject *ec_sizes_obj = NULL;

    if (!PyArg_ParseTuple(
            args, "OOOOOO",
            &buf_objs, &key_scalars_obj, &i64_obj, &f64_obj,
            &dummy_ptrs_obj, &ec_sizes_obj)) {
        return NULL;
    }
    if (PySequence_Length(buf_objs) != self->n_bufs) {
        PyErr_SetString(PyExc_ValueError, "register_layout buffer count mismatch");
        return NULL;
    }

    LayoutSlot slot;
    memset(&slot, 0, sizeof(slot));
    slot.in_use = 1;
    slot.n_bufs = self->n_bufs;
    slot.n_key_scalars = self->n_key_scalars;
    slot.n_i64 = self->n_i64;
    slot.n_f64 = self->n_f64;

    int ext_off = 0;
    for (int i = 0; i < self->n_bufs; ++i) {
        PyObject *arr = PySequence_GetItem(buf_objs, i);
        if (!arr) return NULL;
        if ((PyObject *)Py_TYPE(arr) != self->ndarray_type) {
            Py_DECREF(arr);
            return PyLong_FromLong(-1);
        }
        Py_buffer view;
        if (PyObject_GetBuffer(arr, &view, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            PyErr_Clear();
            Py_DECREF(arr);
            return PyLong_FromLong(-1);
        }
        if (view.ndim < 0 || view.ndim > LOOPTY_MAX_NDIM) {
            PyBuffer_Release(&view);
            Py_DECREF(arr);
            return PyLong_FromLong(-1);
        }
        const char *fmt = view.format ? view.format : "B";
        size_t flen = strlen(fmt);
        if (flen >= LOOPTY_MAX_FMT) {
            PyBuffer_Release(&view);
            Py_DECREF(arr);
            return PyLong_FromLong(-1);
        }
        BufLayout *bl = &slot.bufs[i];
        bl->ndim = view.ndim;
        bl->readonly = view.readonly ? 1 : 0;
        bl->c_contig = PyBuffer_IsContiguous(&view, 'C') ? 1 : 0;
        bl->itemsize = view.itemsize;
        memcpy(bl->fmt, fmt, flen + 1);
        int64_t numel = 1;
        int64_t min_rel = 0, max_rel = 0;
        for (int d = 0; d < view.ndim; ++d) {
            bl->shape[d] = view.shape[d];
            bl->strides[d] = view.strides[d];
            numel *= (int64_t)view.shape[d];
            slot.extents_flat[ext_off] = (int64_t)view.shape[d];
            slot.strides_flat[ext_off] = (int64_t)view.strides[d];
            ext_off++;
        }
        bl->numel = numel;
        if (numel > 0) {
            for (int d = 0; d < view.ndim; ++d) {
                int64_t sp = (int64_t)view.strides[d] * ((int64_t)view.shape[d] - 1);
                if (sp < 0) min_rel += sp; else max_rel += sp;
            }
            bl->low_rel = min_rel;
            bl->high_rel = max_rel + (int64_t)view.itemsize;
        } else {
            bl->low_rel = 0;
            bl->high_rel = 0;
        }
        PyBuffer_Release(&view);
        Py_DECREF(arr);

        PyObject *dp = PySequence_GetItem(dummy_ptrs_obj, i);
        if (!dp) return NULL;
        bl->dummy_ptr = (uintptr_t)PyLong_AsUnsignedLongLong(dp);
        Py_DECREF(dp);
        if (PyErr_Occurred()) return NULL;
    }
    slot.n_extents = ext_off;

    for (int i = 0; i < self->n_key_scalars; ++i) {
        PyObject *v = PySequence_GetItem(key_scalars_obj, i);
        if (!v) return NULL;
        slot.key_scalars[i] = PyLong_AsLongLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return NULL;
    }
    for (int i = 0; i < self->n_i64; ++i) {
        PyObject *v = PySequence_GetItem(i64_obj, i);
        if (!v) return NULL;
        slot.i64_base[i] = PyLong_AsLongLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return NULL;
    }
    for (int i = 0; i < self->n_f64; ++i) {
        PyObject *v = PySequence_GetItem(f64_obj, i);
        if (!v) return NULL;
        slot.f64_base[i] = PyFloat_AsDouble(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return NULL;
    }
    Py_ssize_t n_ec = PySequence_Length(ec_sizes_obj);
    if (n_ec < 0 || n_ec > LOOPTY_MAX_SCALARS) {
        PyErr_SetString(PyExc_ValueError, "ec_sizes too long");
        return NULL;
    }
    slot.n_ec_sizes = (int)n_ec;
    for (Py_ssize_t i = 0; i < n_ec; ++i) {
        PyObject *v = PySequence_GetItem(ec_sizes_obj, i);
        if (!v) return NULL;
        slot.ec_sizes[i] = PyLong_AsLongLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return NULL;
    }

    loopty_mutex_lock(&self->lock);
    self->tick++;
    slot.lru_tick = self->tick;

    /* Update existing matching slot if present, else pick free or LRU slot */
    int target = -1;
    uint64_t oldest_tick = UINT64_MAX;
    int oldest_idx = 0;
    for (int s = 0; s < self->max_slots; ++s) {
        if (!self->slots[s].in_use) {
            if (target < 0) target = s;
            continue;
        }
        LayoutSlot *cur = &self->slots[s];
        if (cur->lru_tick < oldest_tick) {
            oldest_tick = cur->lru_tick;
            oldest_idx = s;
        }
        int same = (cur->n_key_scalars == slot.n_key_scalars);
        if (same && slot.n_key_scalars > 0) {
            same = (memcmp(cur->key_scalars, slot.key_scalars,
                           (size_t)slot.n_key_scalars * sizeof(int64_t)) == 0);
        }
        for (int b = 0; same && b < slot.n_bufs; ++b) {
            const BufLayout *a = &cur->bufs[b];
            const BufLayout *c = &slot.bufs[b];
            if (a->ndim != c->ndim || a->itemsize != c->itemsize ||
                a->readonly != c->readonly || a->c_contig != c->c_contig ||
                strcmp(a->fmt, c->fmt) != 0) {
                same = 0;
            } else {
                for (int d = 0; d < a->ndim; ++d) {
                    if (a->shape[d] != c->shape[d] || a->strides[d] != c->strides[d]) {
                        same = 0;
                        break;
                    }
                }
            }
        }
        if (same) {
            target = s;
            break;
        }
    }
    if (target < 0) {
        target = oldest_idx;
    } else if (!self->slots[target].in_use) {
        self->n_slots++;
    }
    self->slots[target] = slot;
    loopty_mutex_unlock(&self->lock);
    return PyLong_FromLong(target);
}

static PyObject *FastPlan_try_call(
    PyObject *self_obj,
    PyObject *const *args,
    Py_ssize_t nargs,
    PyObject *kwnames
) {
    FastPlanObject *self = (FastPlanObject *)self_obj;
    if (self->has_slow_only || self->trampoline == NULL) {
        return PyLong_FromLong(-1); /* MISS -> Python slow path */
    }

    Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    if (nargs + nkw != self->n_user_params) {
        return PyLong_FromLong(-1);
    }

    PyObject *bound[LOOPTY_MAX_BUFS + LOOPTY_MAX_SCALARS];
    if (self->n_user_params > (int)(sizeof(bound) / sizeof(bound[0]))) {
        return PyLong_FromLong(-1);
    }
    for (int i = 0; i < self->n_user_params; ++i) {
        bound[i] = NULL;
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        bound[i] = args[i];
    }
    for (Py_ssize_t j = 0; j < nkw; ++j) {
        PyObject *kw = PyTuple_GET_ITEM(kwnames, j);
        int found = -1;
        for (int p = 0; p < self->n_user_params; ++p) {
            if (kw == self->param_names[p] ||
                PyUnicode_Compare(kw, self->param_names[p]) == 0) {
                found = p;
                break;
            }
        }
        if (found < 0 || bound[found] != NULL) {
            return PyLong_FromLong(-1);
        }
        bound[found] = args[nargs + j];
    }

    Py_buffer views[LOOPTY_MAX_BUFS];
    int acquired = 0;
    int buf_acquired[LOOPTY_MAX_BUFS];
    memset(buf_acquired, 0, sizeof(buf_acquired));

    int64_t key_scalars[LOOPTY_MAX_SCALARS];
    int64_t i64_overrides[LOOPTY_MAX_SCALARS];
    int i64_has_ov[LOOPTY_MAX_SCALARS];
    double f64_overrides[LOOPTY_MAX_SCALARS];
    int f64_has_ov[LOOPTY_MAX_SCALARS];
    memset(i64_has_ov, 0, sizeof(i64_has_ov));
    memset(f64_has_ov, 0, sizeof(f64_has_ov));

    for (int p = 0; p < self->n_user_params; ++p) {
        PyObject *val = bound[p];
        if (!val) goto miss_cleanup;
        int kind = self->param_kinds[p];
        int tidx = self->param_target_idx[p];
        if (kind == PKIND_BUF) {
            if ((PyObject *)Py_TYPE(val) != self->ndarray_type) {
                goto miss_cleanup;
            }
            if (PyObject_GetBuffer(
                    val, &views[tidx], PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
                PyErr_Clear();
                goto miss_cleanup;
            }
            buf_acquired[tidx] = 1;
            acquired++;
        } else if (kind == PKIND_I64_KEY) {
            if (!PyLong_CheckExact(val)) {
                goto miss_cleanup;
            }
            int overflow = 0;
            long long iv = PyLong_AsLongLongAndOverflow(val, &overflow);
            if (overflow || (iv == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                goto miss_cleanup;
            }
            int kidx = self->param_key_idx[p];
            if (kidx >= 0) key_scalars[kidx] = (int64_t)iv;
            if (tidx >= 0) {
                i64_overrides[tidx] = (int64_t)iv;
                i64_has_ov[tidx] = 1;
            }
        } else if (kind == PKIND_F64_VAL) {
            double fv;
            if (PyFloat_CheckExact(val)) {
                fv = PyFloat_AS_DOUBLE(val);
            } else if (PyLong_CheckExact(val)) {
                fv = PyLong_AsDouble(val);
                if (fv == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    goto miss_cleanup;
                }
            } else {
                goto miss_cleanup;
            }
            if (tidx >= 0) {
                f64_overrides[tidx] = fv;
                f64_has_ov[tidx] = 1;
            }
        } else if (kind == PKIND_CPX_VAL) {
            double re = 0.0, im = 0.0;
            if (PyComplex_CheckExact(val)) {
                re = PyComplex_RealAsDouble(val);
                im = PyComplex_ImagAsDouble(val);
            } else if (PyFloat_CheckExact(val)) {
                re = PyFloat_AS_DOUBLE(val);
            } else if (PyLong_CheckExact(val)) {
                re = PyLong_AsDouble(val);
                if (re == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    goto miss_cleanup;
                }
            } else {
                goto miss_cleanup;
            }
            if (tidx >= 0) {
                f64_overrides[tidx] = re;
                f64_has_ov[tidx] = 1;
                f64_overrides[tidx + 1] = im;
                f64_has_ov[tidx + 1] = 1;
            }
        } else {
            goto miss_cleanup;
        }
    }

    if (acquired != self->n_bufs) {
        goto miss_cleanup;
    }

    /* Lookup layout slot under mutex and snapshot matched slot to stack */
    LayoutSlot matched;
    int hit_slot = -1;
    loopty_mutex_lock(&self->lock);
    for (int s = 0; s < self->max_slots; ++s) {
        LayoutSlot *slot = &self->slots[s];
        if (!slot->in_use) continue;
        if (self->n_key_scalars > 0 &&
            memcmp(slot->key_scalars, key_scalars,
                   (size_t)self->n_key_scalars * sizeof(int64_t)) != 0) {
            continue;
        }
        int ok = 1;
        for (int b = 0; b < self->n_bufs; ++b) {
            if (!check_buf_matches(&views[b], &slot->bufs[b])) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            self->tick++;
            slot->lru_tick = self->tick;
            matched = *slot;
            hit_slot = s;
            break;
        }
    }
    loopty_mutex_unlock(&self->lock);

    if (hit_slot < 0) {
        goto miss_cleanup;
    }

    /* Extract raw pointers and compute total elements for GIL-release heuristic */
    void *c_ptrs[LOOPTY_MAX_BUFS];
    uintptr_t u_ptrs[LOOPTY_MAX_BUFS];
    int64_t total_numel = 0;
    for (int b = 0; b < self->n_bufs; ++b) {
        total_numel += matched.bufs[b].numel;
        if (matched.bufs[b].numel == 0) {
            u_ptrs[b] = matched.bufs[b].dummy_ptr;
            c_ptrs[b] = (void *)matched.bufs[b].dummy_ptr;
        } else {
            u_ptrs[b] = (uintptr_t)views[b].buf;
            c_ptrs[b] = views[b].buf;
        }
    }

    /* Address-range overlap check on EVERY call */
    if (check_overlap_ranges(self->n_bufs, self->written_mask, u_ptrs, matched.bufs)) {
        for (int b = 0; b < self->n_bufs; ++b) {
            if (buf_acquired[b]) PyBuffer_Release(&views[b]);
        }
        return PyLong_FromLong(-2); /* POSSIBLE_OVERLAP */
    }

    /* Compiled C entry-check for value-checked non-static arrays on EVERY call */
    if (self->has_value_checks && self->entry_check != NULL) {
        int32_t rc = 0;
        if (total_numel >= 4096) {
            Py_BEGIN_ALLOW_THREADS
            rc = self->entry_check(
                u_ptrs,
                matched.extents_flat,
                matched.strides_flat,
                matched.ec_sizes
            );
            Py_END_ALLOW_THREADS
        } else {
            rc = self->entry_check(
                u_ptrs,
                matched.extents_flat,
                matched.strides_flat,
                matched.ec_sizes
            );
        }
        if (rc != 0) {
            for (int b = 0; b < self->n_bufs; ++b) {
                if (buf_acquired[b]) PyBuffer_Release(&views[b]);
            }
            return PyLong_FromLong(-100 - (long)rc);
        }
    }

    /* Assemble final scalar tables */
    int64_t i64_args[LOOPTY_MAX_SCALARS];
    double f64_args[LOOPTY_MAX_SCALARS];
    for (int i = 0; i < self->n_i64; ++i) {
        i64_args[i] = i64_has_ov[i] ? i64_overrides[i] : matched.i64_base[i];
    }
    for (int i = 0; i < self->n_f64; ++i) {
        f64_args[i] = f64_has_ov[i] ? f64_overrides[i] : matched.f64_base[i];
    }

    /* Invoke C kernel (release GIL for large kernels; keep for tiny ones) */
    if (total_numel >= 4096) {
        Py_BEGIN_ALLOW_THREADS
        self->trampoline(c_ptrs, i64_args, f64_args);
        Py_END_ALLOW_THREADS
    } else {
        self->trampoline(c_ptrs, i64_args, f64_args);
    }

    for (int b = 0; b < self->n_bufs; ++b) {
        if (buf_acquired[b]) PyBuffer_Release(&views[b]);
    }
    return PyLong_FromLong(hit_slot);

miss_cleanup:
    for (int b = 0; b < self->n_bufs; ++b) {
        if (buf_acquired[b]) PyBuffer_Release(&views[b]);
    }
    return PyLong_FromLong(-1);
}

static PyObject *FastPlan_slot_count(
    FastPlanObject *self, PyObject *Py_UNUSED(ignored)
) {
    loopty_mutex_lock(&self->lock);
    int n = self->n_slots;
    loopty_mutex_unlock(&self->lock);
    return PyLong_FromLong(n);
}

static PyMethodDef FastPlan_methods[] = {
    {"register_layout", (PyCFunction)FastPlan_register_layout, METH_VARARGS,
     "Register a validated layout slot (zero user-array references)."},
    {"try_call", (PyCFunction)FastPlan_try_call, METH_FASTCALL | METH_KEYWORDS,
     "Fast-path known-layout dispatch."},
    {"slot_count", (PyCFunction)FastPlan_slot_count, METH_NOARGS,
     "Number of active layout slots."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject FastPlanType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_loopty_fast_dispatch.FastPlan",
    .tp_basicsize = sizeof(FastPlanObject),
    .tp_dealloc = (destructor)FastPlan_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = FastPlan_methods,
    .tp_init = (initproc)FastPlan_init,
    .tp_new = FastPlan_new,
};

/* ---------------- FastBoundObject ---------------- */

typedef struct {
    PyObject_HEAD
    loopty_trampoline_fn trampoline;
    loopty_entry_check_fn entry_check;
    int has_value_checks;
    PyObject *ndarray_type;

    int n_bufs;
    uint64_t written_mask;
    PyObject *arrays[LOOPTY_MAX_BUFS];
    uintptr_t expected_ptrs[LOOPTY_MAX_BUFS];
    BufLayout bufs[LOOPTY_MAX_BUFS];
    int64_t extents_flat[LOOPTY_MAX_BUFS * LOOPTY_MAX_NDIM];
    int64_t strides_flat[LOOPTY_MAX_BUFS * LOOPTY_MAX_NDIM];
    int n_ec_sizes;
    int64_t ec_sizes[LOOPTY_MAX_SCALARS];
    int n_i64;
    int64_t i64_args[LOOPTY_MAX_SCALARS];
    int n_f64;
    double f64_args[LOOPTY_MAX_SCALARS];
} FastBoundObject;

static void FastBound_dealloc(FastBoundObject *self) {
    for (int i = 0; i < self->n_bufs; ++i) {
        Py_XDECREF(self->arrays[i]);
    }
    Py_XDECREF(self->ndarray_type);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *FastBound_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    FastBoundObject *self = (FastBoundObject *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    self->n_bufs = 0;
    self->ndarray_type = NULL;
    return (PyObject *)self;
}

static int FastBound_init(FastBoundObject *self, PyObject *args, PyObject *kwds) {
    unsigned long long tramp_addr = 0, ec_addr = 0, written_mask = 0;
    int has_val_checks = 0;
    PyObject *ndarray_type = NULL;
    PyObject *buf_objs = NULL;
    PyObject *dummy_ptrs_obj = NULL;
    PyObject *i64_obj = NULL;
    PyObject *f64_obj = NULL;
    PyObject *ec_sizes_obj = NULL;

    if (!PyArg_ParseTuple(
            args, "KKKiOOOOOO",
            &tramp_addr, &ec_addr, &written_mask, &has_val_checks,
            &ndarray_type, &buf_objs, &dummy_ptrs_obj,
            &i64_obj, &f64_obj, &ec_sizes_obj)) {
        return -1;
    }
    Py_ssize_t n_bufs = PySequence_Length(buf_objs);
    if (n_bufs < 0 || n_bufs > LOOPTY_MAX_BUFS) {
        PyErr_SetString(PyExc_ValueError, "FastBound buffer count exceeds limit");
        return -1;
    }
    self->trampoline = (loopty_trampoline_fn)(uintptr_t)tramp_addr;
    self->entry_check = (loopty_entry_check_fn)(uintptr_t)ec_addr;
    self->written_mask = (uint64_t)written_mask;
    self->has_value_checks = has_val_checks;
    Py_INCREF(ndarray_type);
    self->ndarray_type = ndarray_type;
    self->n_bufs = (int)n_bufs;

    int ext_off = 0;
    for (int i = 0; i < self->n_bufs; ++i) {
        PyObject *arr = PySequence_GetItem(buf_objs, i);
        if (!arr) return -1;
        Py_buffer view;
        if (PyObject_GetBuffer(arr, &view, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            Py_DECREF(arr);
            return -1;
        }
        if (view.ndim < 0 || view.ndim > LOOPTY_MAX_NDIM) {
            PyBuffer_Release(&view);
            Py_DECREF(arr);
            PyErr_SetString(PyExc_ValueError, "FastBound ndim exceeds limit");
            return -1;
        }
        const char *fmt = view.format ? view.format : "B";
        size_t flen = strlen(fmt);
        if (flen >= LOOPTY_MAX_FMT) {
            PyBuffer_Release(&view);
            Py_DECREF(arr);
            PyErr_SetString(PyExc_ValueError, "FastBound format string too long");
            return -1;
        }
        BufLayout *bl = &self->bufs[i];
        bl->ndim = view.ndim;
        bl->readonly = view.readonly ? 1 : 0;
        bl->c_contig = PyBuffer_IsContiguous(&view, 'C') ? 1 : 0;
        bl->itemsize = view.itemsize;
        memcpy(bl->fmt, fmt, flen + 1);
        int64_t numel = 1;
        int64_t min_rel = 0, max_rel = 0;
        for (int d = 0; d < view.ndim; ++d) {
            bl->shape[d] = view.shape[d];
            bl->strides[d] = view.strides[d];
            numel *= (int64_t)view.shape[d];
            self->extents_flat[ext_off] = (int64_t)view.shape[d];
            self->strides_flat[ext_off] = (int64_t)view.strides[d];
            ext_off++;
        }
        bl->numel = numel;
        if (numel > 0) {
            for (int d = 0; d < view.ndim; ++d) {
                int64_t sp = (int64_t)view.strides[d] * ((int64_t)view.shape[d] - 1);
                if (sp < 0) min_rel += sp; else max_rel += sp;
            }
            bl->low_rel = min_rel;
            bl->high_rel = max_rel + (int64_t)view.itemsize;
            self->expected_ptrs[i] = (uintptr_t)view.buf;
        } else {
            bl->low_rel = 0;
            bl->high_rel = 0;
            self->expected_ptrs[i] = 0;
        }
        PyBuffer_Release(&view);
        self->arrays[i] = arr; /* takes ownership */

        PyObject *dp = PySequence_GetItem(dummy_ptrs_obj, i);
        if (!dp) return -1;
        bl->dummy_ptr = (uintptr_t)PyLong_AsUnsignedLongLong(dp);
        Py_DECREF(dp);
        if (PyErr_Occurred()) return -1;
    }

    Py_ssize_t n_i64 = PySequence_Length(i64_obj);
    Py_ssize_t n_f64 = PySequence_Length(f64_obj);
    Py_ssize_t n_ec = PySequence_Length(ec_sizes_obj);
    if (n_i64 < 0 || n_i64 > LOOPTY_MAX_SCALARS ||
        n_f64 < 0 || n_f64 > LOOPTY_MAX_SCALARS ||
        n_ec < 0 || n_ec > LOOPTY_MAX_SCALARS) {
        PyErr_SetString(PyExc_ValueError, "FastBound scalar count exceeds limit");
        return -1;
    }
    self->n_i64 = (int)n_i64;
    self->n_f64 = (int)n_f64;
    self->n_ec_sizes = (int)n_ec;
    for (int i = 0; i < self->n_i64; ++i) {
        PyObject *v = PySequence_GetItem(i64_obj, i);
        if (!v) return -1;
        self->i64_args[i] = PyLong_AsLongLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    for (int i = 0; i < self->n_f64; ++i) {
        PyObject *v = PySequence_GetItem(f64_obj, i);
        if (!v) return -1;
        self->f64_args[i] = PyFloat_AsDouble(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    for (int i = 0; i < self->n_ec_sizes; ++i) {
        PyObject *v = PySequence_GetItem(ec_sizes_obj, i);
        if (!v) return -1;
        self->ec_sizes[i] = PyLong_AsLongLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    return 0;
}

static PyObject *FastBound_call_bound(
    FastBoundObject *self, PyObject *Py_UNUSED(ignored)
) {
    Py_buffer views[LOOPTY_MAX_BUFS];
    void *c_ptrs[LOOPTY_MAX_BUFS];
    uintptr_t u_ptrs[LOOPTY_MAX_BUFS];
    int acquired = 0;
    int64_t total_numel = 0;

    for (int i = 0; i < self->n_bufs; ++i) {
        if (PyObject_GetBuffer(
                self->arrays[i], &views[i], PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            return NULL;
        }
        acquired++;
        if (!check_bound_buf_matches(
                &views[i], &self->bufs[i], self->expected_ptrs[i])) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            PyErr_SetString(
                PyExc_ValueError, "prepared buffer changed layout, prepare again");
            return NULL;
        }
        total_numel += self->bufs[i].numel;
        if (self->bufs[i].numel == 0) {
            u_ptrs[i] = self->bufs[i].dummy_ptr;
            c_ptrs[i] = (void *)self->bufs[i].dummy_ptr;
        } else {
            u_ptrs[i] = (uintptr_t)views[i].buf;
            c_ptrs[i] = views[i].buf;
        }
    }

    if (self->has_value_checks && self->entry_check != NULL) {
        int32_t rc = 0;
        if (total_numel >= 4096) {
            Py_BEGIN_ALLOW_THREADS
            rc = self->entry_check(
                u_ptrs, self->extents_flat, self->strides_flat, self->ec_sizes);
            Py_END_ALLOW_THREADS
        } else {
            rc = self->entry_check(
                u_ptrs, self->extents_flat, self->strides_flat, self->ec_sizes);
        }
        if (rc != 0) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            return PyLong_FromLong(-100 - (long)rc);
        }
    }

    if (total_numel >= 4096) {
        Py_BEGIN_ALLOW_THREADS
        self->trampoline(c_ptrs, self->i64_args, self->f64_args);
        Py_END_ALLOW_THREADS
    } else {
        self->trampoline(c_ptrs, self->i64_args, self->f64_args);
    }

    for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
    return PyLong_FromLong(0);
}

static PyObject *FastBound_call_swapped(FastBoundObject *self, PyObject *args) {
    PyObject *swap_pairs = NULL;
    if (!PyArg_ParseTuple(args, "O", &swap_pairs)) {
        return NULL;
    }
    PyObject *eff_arrays[LOOPTY_MAX_BUFS];
    int is_swapped[LOOPTY_MAX_BUFS];
    for (int i = 0; i < self->n_bufs; ++i) {
        eff_arrays[i] = self->arrays[i];
        is_swapped[i] = 0;
    }
    Py_ssize_t n_swaps = PySequence_Length(swap_pairs);
    if (n_swaps < 0) return NULL;
    for (Py_ssize_t k = 0; k < n_swaps; ++k) {
        PyObject *pair = PySequence_GetItem(swap_pairs, k);
        if (!pair) return NULL;
        int idx = -1;
        PyObject *arr = NULL;
        if (!PyArg_ParseTuple(pair, "iO", &idx, &arr)) {
            Py_DECREF(pair);
            return NULL;
        }
        Py_DECREF(pair);
        if (idx < 0 || idx >= self->n_bufs ||
            (PyObject *)Py_TYPE(arr) != self->ndarray_type) {
            return PyLong_FromLong(-1); /* layout mismatch */
        }
        eff_arrays[idx] = arr;
        is_swapped[idx] = 1;
    }

    Py_buffer views[LOOPTY_MAX_BUFS];
    void *c_ptrs[LOOPTY_MAX_BUFS];
    uintptr_t u_ptrs[LOOPTY_MAX_BUFS];
    int acquired = 0;

    for (int i = 0; i < self->n_bufs; ++i) {
        if (PyObject_GetBuffer(
                eff_arrays[i], &views[i], PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            PyErr_Clear();
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            return PyLong_FromLong(-1);
        }
        acquired++;
        if (!check_buf_matches(&views[i], &self->bufs[i])) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            if (is_swapped[i]) {
                return PyLong_FromLong(-1); /* swapped array layout mismatch */
            }
            PyErr_SetString(
                PyExc_ValueError, "prepared buffer changed layout, prepare again");
            return NULL;
        }
        if (!is_swapped[i] && self->bufs[i].numel > 0 &&
            (uintptr_t)views[i].buf != self->expected_ptrs[i]) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            PyErr_SetString(
                PyExc_ValueError, "prepared buffer changed layout, prepare again");
            return NULL;
        }
        if (self->bufs[i].numel == 0) {
            u_ptrs[i] = self->bufs[i].dummy_ptr;
            c_ptrs[i] = (void *)self->bufs[i].dummy_ptr;
        } else {
            u_ptrs[i] = (uintptr_t)views[i].buf;
            c_ptrs[i] = views[i].buf;
        }
    }

    /* Always re-run address-range overlap check when swapping buffers */
    if (check_overlap_ranges(self->n_bufs, self->written_mask, u_ptrs, self->bufs)) {
        for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
        return PyLong_FromLong(-2); /* POSSIBLE_OVERLAP */
    }

    /* Always re-run compiled entry check if value checks are active */
    if (self->has_value_checks && self->entry_check != NULL) {
        int32_t rc = 0;
        Py_BEGIN_ALLOW_THREADS
        rc = self->entry_check(
            u_ptrs, self->extents_flat, self->strides_flat, self->ec_sizes);
        Py_END_ALLOW_THREADS
        if (rc != 0) {
            for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
            return PyLong_FromLong(-100 - (long)rc);
        }
    }

    Py_BEGIN_ALLOW_THREADS
    self->trampoline(c_ptrs, self->i64_args, self->f64_args);
    Py_END_ALLOW_THREADS

    for (int k = 0; k < acquired; ++k) PyBuffer_Release(&views[k]);
    return PyLong_FromLong(0);
}

static PyMethodDef FastBound_methods[] = {
    {"call_bound", (PyCFunction)FastBound_call_bound, METH_NOARGS,
     "Verify bound buffers and invoke C kernel."},
    {"call_swapped", (PyCFunction)FastBound_call_swapped, METH_VARARGS,
     "Invoke bound kernel with same-layout replacement buffers."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject FastBoundType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_loopty_fast_dispatch.FastBound",
    .tp_basicsize = sizeof(FastBoundObject),
    .tp_dealloc = (destructor)FastBound_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = FastBound_methods,
    .tp_init = (initproc)FastBound_init,
    .tp_new = FastBound_new,
};

static PyModuleDef fast_dispatch_module = {
    PyModuleDef_HEAD_INIT,
    "_loopty_fast_dispatch",
    "CPython Py_buffer fast-dispatch accelerator for Loopty CallPlan.",
    -1,
    NULL
};

PyMODINIT_FUNC PyInit__loopty_fast_dispatch(void) {
    if (PyType_Ready(&FastPlanType) < 0) return NULL;
    if (PyType_Ready(&FastBoundType) < 0) return NULL;
    PyObject *m = PyModule_Create(&fast_dispatch_module);
    if (!m) return NULL;
    Py_INCREF(&FastPlanType);
    if (PyModule_AddObject(m, "FastPlan", (PyObject *)&FastPlanType) < 0) {
        Py_DECREF(&FastPlanType);
        Py_DECREF(m);
        return NULL;
    }
    Py_INCREF(&FastBoundType);
    if (PyModule_AddObject(m, "FastBound", (PyObject *)&FastBoundType) < 0) {
        Py_DECREF(&FastBoundType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
"""


def _ext_cache_dir() -> Path:
    from loopty.backends.c_cache import c_cache_dir

    base = c_cache_dir()
    if base is not None:
        return base / "fast_dispatch"
    return (
        Path(tempfile.gettempdir())
        / f"loopty_fast_dispatch_{os.getuid() if hasattr(os, 'getuid') else 'u'}"
    )


def load_fast_dispatch_module() -> Any | None:
    """Compile (once, cached) and import ``_loopty_fast_dispatch``, or ``None``."""
    global _CACHED_MOD, _TRIED_LOAD
    if _TRIED_LOAD:
        return _CACHED_MOD
    with _LOCK:
        if _TRIED_LOAD:
            return _CACHED_MOD
        _TRIED_LOAD = True
        if os.environ.get("LOOPTY_NO_FAST_DISPATCH", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return None
        try:
            inc = sysconfig.get_path("include")
            if not inc or not Path(inc, "Python.h").is_file():
                return None
            from loopty.backends.c_cache import _find_compiler

            cc = _find_compiler(None)
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            h = hashlib.sha256(
                f"{_EXT_VERSION}|{sys.version}|{cc}|{inc}|{_C_SOURCE}".encode()
            ).hexdigest()[:24]
            out_dir = _ext_cache_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(out_dir, 0o700)
            so_path = out_dir / f"_loopty_fast_dispatch_{h}{ext_suffix}"

            if not so_path.is_file():
                with tempfile.TemporaryDirectory(prefix="loopty_fd_") as tmp:
                    c_path = Path(tmp) / "_loopty_fast_dispatch.c"
                    built = Path(tmp) / f"_loopty_fast_dispatch{ext_suffix}"
                    c_path.write_text(_C_SOURCE, encoding="utf-8")
                    cmd = [
                        cc,
                        "-std=c99",
                        "-O3",
                        "-fPIC",
                        "-shared",
                        f"-I{inc}",
                        str(c_path),
                        "-o",
                        str(built),
                    ]
                    if sys.platform == "darwin":
                        cmd.extend(["-undefined", "dynamic_lookup"])
                    elif sys.platform != "win32":
                        cmd.append("-pthread")
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    if proc.returncode != 0 or not built.is_file():
                        return None
                    tmp_dest = out_dir / f".tmp_{os.getpid()}_{h}{ext_suffix}"
                    tmp_dest.write_bytes(built.read_bytes())
                    with contextlib.suppress(OSError):
                        os.chmod(tmp_dest, 0o700)
                    os.replace(tmp_dest, so_path)

            loader = importlib.machinery.ExtensionFileLoader(
                "_loopty_fast_dispatch", str(so_path)
            )
            spec = importlib.util.spec_from_loader(
                "_loopty_fast_dispatch", loader, origin=str(so_path)
            )
            if spec is None:
                return None
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            _CACHED_MOD = mod
            return mod
        except Exception:  # noqa: BLE001 - graceful pure-Python fallback
            return None
