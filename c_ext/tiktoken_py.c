#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "btik.h"

/* Thread lifecycle bridge: register each foreign Python thread with Blood's runtime once
   and release its runtime slot via pthread_key destructor when the thread exits. */
static pthread_key_t g_blood_thread_key;
static pthread_once_t g_blood_thread_once = PTHREAD_ONCE_INIT;

static void blood_thread_dtor(void *val) {
    (void)val;
    blood_thread_leave();
}

static void blood_thread_key_init(void) {
    pthread_key_create(&g_blood_thread_key, blood_thread_dtor);
}

static inline void ensure_blood_thread_entered(void) {
    pthread_once(&g_blood_thread_once, blood_thread_key_init);
    if (pthread_getspecific(g_blood_thread_key) == NULL) {
        blood_thread_enter();
        pthread_setspecific(g_blood_thread_key, (void *)1);
    }
}

static int check_blood_trap(int32_t trap_code, const char *trap_msg) {
    if (trap_code != 0) {
        PyErr_Format(
            PyExc_RuntimeError,
            "Blood runtime trap (%d): %s",
            trap_code,
            trap_msg ? trap_msg : "unknown trap"
        );
        return -1;
    }
    return 0;
}

/* ====================
   TiktokenBuffer (zero-copy read-only uint32 buffer protocol)
   ==================== */

typedef struct {
    PyObject_HEAD
    uint32_t *data;
    Py_ssize_t len;
    Py_ssize_t byte_len;
    Py_ssize_t shape[1];
    Py_ssize_t strides[1];
} TiktokenBufferObject;

static void TiktokenBuffer_dealloc(TiktokenBufferObject *self) {
    free(self->data);
    self->data = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int TiktokenBuffer_getbuffer(PyObject *exporter, Py_buffer *view, int flags) {
    if (view == NULL) {
        PyErr_SetString(PyExc_BufferError, "View is null");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError, "Object is not writable");
        return -1;
    }
    TiktokenBufferObject *self = (TiktokenBufferObject *)exporter;
    Py_INCREF(exporter);
    view->obj = exporter;
    view->buf = self->data;
    view->len = self->byte_len;
    view->readonly = 1;
    view->itemsize = (Py_ssize_t)sizeof(uint32_t);
    view->format = (flags & PyBUF_FORMAT) ? "I" : NULL;
    view->ndim = 1;
    self->shape[0] = self->len;
    self->strides[0] = (Py_ssize_t)sizeof(uint32_t);
    view->shape = (flags & PyBUF_ND) ? self->shape : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? self->strides : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static PyBufferProcs TiktokenBuffer_as_buffer = {
    .bf_getbuffer = TiktokenBuffer_getbuffer,
    .bf_releasebuffer = NULL,
};

static PyTypeObject TiktokenBufferType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tiktoken._tiktoken.TiktokenBuffer",
    .tp_basicsize = sizeof(TiktokenBufferObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)TiktokenBuffer_dealloc,
    .tp_as_buffer = &TiktokenBuffer_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

/* ====================
   Packing helpers
   ==================== */

static int pack_allowed_special(
    PyObject *allowed_obj,
    uint8_t **out_blob,
    size_t *out_blob_len,
    uint32_t **out_offs,
    size_t *out_offs_len
) {
    *out_blob = NULL;
    *out_blob_len = 0;
    *out_offs = NULL;
    *out_offs_len = 0;

    Py_ssize_t fast_len = PyObject_Length(allowed_obj);
    if (fast_len == 0) {
        PyErr_Clear();
        return 0;
    }
    if (fast_len < 0) {
        PyErr_Clear();
    }

    PyObject *iter = PyObject_GetIter(allowed_obj);
    if (iter == NULL) {
        return -1;
    }

    size_t offs_cap = fast_len > 0 ? (size_t)fast_len + 1 : 16;
    size_t blob_cap = fast_len > 0 ? (size_t)fast_len * 16 : 256;
    uint32_t *offs = (uint32_t *)malloc(offs_cap * sizeof(uint32_t));
    uint8_t *blob = (uint8_t *)malloc(blob_cap);
    if (offs == NULL || blob == NULL) {
        free(offs);
        free(blob);
        Py_DECREF(iter);
        PyErr_NoMemory();
        return -1;
    }

    size_t n = 0;
    size_t blen = 0;
    offs[0] = 0;

    PyObject *item;
    while ((item = PyIter_Next(iter)) != NULL) {
        Py_ssize_t slen = 0;
        const char *s = PyUnicode_AsUTF8AndSize(item, &slen);
        if (s == NULL) {
            Py_DECREF(item);
            Py_DECREF(iter);
            free(offs);
            free(blob);
            return -1;
        }
        if (n + 2 > offs_cap) {
            size_t next_cap = offs_cap * 2;
            uint32_t *tmp = (uint32_t *)realloc(offs, next_cap * sizeof(uint32_t));
            if (tmp == NULL) {
                Py_DECREF(item);
                Py_DECREF(iter);
                free(offs);
                free(blob);
                PyErr_NoMemory();
                return -1;
            }
            offs = tmp;
            offs_cap = next_cap;
        }
        if (blen + (size_t)slen > blob_cap) {
            size_t next_cap = blob_cap * 2;
            while (next_cap < blen + (size_t)slen) {
                next_cap *= 2;
            }
            uint8_t *tmp = (uint8_t *)realloc(blob, next_cap);
            if (tmp == NULL) {
                Py_DECREF(item);
                Py_DECREF(iter);
                free(offs);
                free(blob);
                PyErr_NoMemory();
                return -1;
            }
            blob = tmp;
            blob_cap = next_cap;
        }
        if (slen > 0) {
            memcpy(blob + blen, s, (size_t)slen);
        }
        blen += (size_t)slen;
        n += 1;
        offs[n] = (uint32_t)blen;
        Py_DECREF(item);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) {
        free(offs);
        free(blob);
        return -1;
    }

    if (n == 0) {
        free(offs);
        free(blob);
        return 0;
    }

    *out_blob = blob;
    *out_blob_len = blen;
    *out_offs = offs;
    *out_offs_len = n + 1;
    return 0;
}

static PyObject *u32_array_to_pylist(const uint32_t *arr, size_t n) {
    PyObject *list = PyList_New((Py_ssize_t)n);
    if (list == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < n; i++) {
        PyObject *val = PyLong_FromUnsignedLong((unsigned long)arr[i]);
        if (val == NULL) {
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, (Py_ssize_t)i, val);
    }
    return list;
}

static int drain_u32_spill(uint64_t spill_handle, uint32_t **out_ptr, size_t *out_len) {
    ensure_blood_thread_entered();
    size_t len = (size_t)btik_u32_buf_len(spill_handle);
    int32_t tc = blood_last_trap_code();
    const char *tm = tc ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(tc, tm) < 0) {
        btik_u32_buf_free(spill_handle);
        return -1;
    }
    uint32_t *buf = (uint32_t *)malloc((len > 0 ? len : 1) * sizeof(uint32_t));
    if (buf == NULL) {
        btik_u32_buf_free(spill_handle);
        PyErr_NoMemory();
        return -1;
    }
    int64_t rc = btik_u32_buf_drain(spill_handle, buf, len);
    tc = blood_last_trap_code();
    tm = tc ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(tc, tm) < 0) {
        free(buf);
        return -1;
    }
    if (rc < 0) {
        free(buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to drain Blood u32 buffer");
        return -1;
    }
    *out_ptr = buf;
    *out_len = (size_t)rc;
    return 0;
}

static PyObject *drain_u8_spill_to_pybytes(uint64_t spill_handle) {
    ensure_blood_thread_entered();
    size_t len = (size_t)btik_u8_buf_len(spill_handle);
    int32_t tc = blood_last_trap_code();
    const char *tm = tc ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(tc, tm) < 0) {
        btik_u8_buf_free(spill_handle);
        return NULL;
    }
    PyObject *bytes_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)len);
    if (bytes_obj == NULL) {
        btik_u8_buf_free(spill_handle);
        return NULL;
    }
    uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(bytes_obj);
    int64_t rc = btik_u8_buf_drain(spill_handle, dst, len);
    tc = blood_last_trap_code();
    tm = tc ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(tc, tm) < 0) {
        Py_DECREF(bytes_obj);
        return NULL;
    }
    if (rc < 0) {
        Py_DECREF(bytes_obj);
        PyErr_SetString(PyExc_RuntimeError, "Failed to drain Blood u8 buffer");
        return NULL;
    }
    return bytes_obj;
}

static int parse_u32_obj(PyObject *obj, uint32_t *out) {
    unsigned long v = PyLong_AsUnsignedLong(obj);
    if (v == (unsigned long)-1 && PyErr_Occurred()) {
        return -1;
    }
    if (v > UINT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Token rank out of u32 range");
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int pack_dict_vocab(
    PyObject *dict_obj,
    bool keys_are_str,
    uint8_t **out_blob,
    size_t *out_blob_len,
    uint32_t **out_offs,
    size_t *out_offs_len,
    uint32_t **out_ranks,
    size_t *out_ranks_len
) {
    if (!PyDict_Check(dict_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected dict for vocabulary");
        return -1;
    }
    Py_ssize_t n_signed = PyDict_Size(dict_obj);
    size_t n = (size_t)n_signed;
    uint32_t *offs = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    uint32_t *ranks = (uint32_t *)malloc((n > 0 ? n : 1) * sizeof(uint32_t));
    size_t blob_cap = n > 0 ? n * 8 : 16;
    uint8_t *blob = (uint8_t *)malloc(blob_cap);
    if (offs == NULL || ranks == NULL || blob == NULL) {
        free(offs);
        free(ranks);
        free(blob);
        PyErr_NoMemory();
        return -1;
    }

    size_t idx = 0;
    size_t blen = 0;
    offs[0] = 0;
    Py_ssize_t pos = 0;
    PyObject *key;
    PyObject *val;
    while (PyDict_Next(dict_obj, &pos, &key, &val)) {
        const char *kptr = NULL;
        Py_ssize_t klen = 0;
        if (keys_are_str) {
            kptr = PyUnicode_AsUTF8AndSize(key, &klen);
            if (kptr == NULL) {
                goto fail;
            }
        } else {
            if (!PyBytes_Check(key)) {
                PyErr_SetString(PyExc_TypeError, "Encoder keys must be bytes");
                goto fail;
            }
            if (PyBytes_AsStringAndSize(key, (char **)&kptr, &klen) < 0) {
                goto fail;
            }
        }
        uint32_t rank = 0;
        if (parse_u32_obj(val, &rank) < 0) {
            goto fail;
        }
        if (blen + (size_t)klen > blob_cap) {
            size_t next_cap = blob_cap * 2;
            while (next_cap < blen + (size_t)klen) {
                next_cap *= 2;
            }
            uint8_t *tmp = (uint8_t *)realloc(blob, next_cap);
            if (tmp == NULL) {
                PyErr_NoMemory();
                goto fail;
            }
            blob = tmp;
            blob_cap = next_cap;
        }
        if (klen > 0) {
            memcpy(blob + blen, kptr, (size_t)klen);
        }
        blen += (size_t)klen;
        ranks[idx] = rank;
        idx += 1;
        offs[idx] = (uint32_t)blen;
    }

    *out_blob = blob;
    *out_blob_len = blen;
    *out_offs = offs;
    *out_offs_len = n + 1;
    *out_ranks = ranks;
    *out_ranks_len = n;
    return 0;

fail:
    free(offs);
    free(ranks);
    free(blob);
    return -1;
}

/* ====================
   CoreBPE Python Type
   ==================== */

typedef struct {
    PyObject_HEAD
    uint64_t handle;
} CoreBPEObject;

static void CoreBPE_dealloc(CoreBPEObject *self) {
    if (self->handle != 0) {
        ensure_blood_thread_entered();
        btik_free(self->handle);
        self->handle = 0;
    }
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *CoreBPE_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"encoder", "special_tokens_encoder", "pattern", NULL};
    PyObject *encoder_obj = NULL;
    PyObject *special_obj = NULL;
    PyObject *pattern_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOU", kwlist, &encoder_obj, &special_obj, &pattern_obj
        )) {
        return NULL;
    }

    Py_ssize_t pat_len = 0;
    const char *pat_ptr = PyUnicode_AsUTF8AndSize(pattern_obj, &pat_len);
    if (pat_ptr == NULL) {
        return NULL;
    }

    uint8_t *v_blob = NULL;
    size_t v_blob_len = 0;
    uint32_t *v_offs = NULL;
    size_t v_offs_len = 0;
    uint32_t *v_ranks = NULL;
    size_t v_ranks_len = 0;
    if (pack_dict_vocab(
            encoder_obj, false, &v_blob, &v_blob_len, &v_offs, &v_offs_len, &v_ranks, &v_ranks_len
        ) < 0) {
        return NULL;
    }

    uint8_t *s_blob = NULL;
    size_t s_blob_len = 0;
    uint32_t *s_offs = NULL;
    size_t s_offs_len = 0;
    uint32_t *s_ranks = NULL;
    size_t s_ranks_len = 0;
    if (pack_dict_vocab(
            special_obj, true, &s_blob, &s_blob_len, &s_offs, &s_offs_len, &s_ranks, &s_ranks_len
        ) < 0) {
        free(v_blob);
        free(v_offs);
        free(v_ranks);
        return NULL;
    }

    uint8_t err_buf[512];
    err_buf[0] = 0;
    uint64_t handle = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    handle = btik_new(
        v_blob_len ? v_blob : NULL,
        v_blob_len,
        v_offs,
        v_offs_len,
        v_ranks_len ? v_ranks : NULL,
        v_ranks_len,
        s_blob_len ? s_blob : NULL,
        s_blob_len,
        s_offs,
        s_offs_len,
        s_ranks_len ? s_ranks : NULL,
        s_ranks_len,
        pat_len ? (const uint8_t *)pat_ptr : NULL,
        (size_t)pat_len,
        err_buf,
        sizeof(err_buf)
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    free(v_blob);
    free(v_offs);
    free(v_ranks);
    free(s_blob);
    free(s_offs);
    free(s_ranks);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (handle != 0) {
            btik_free(handle);
        }
        return NULL;
    }
    if (handle == 0) {
        PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "Failed to construct CoreBPE");
        return NULL;
    }

    CoreBPEObject *self = (CoreBPEObject *)type->tp_alloc(type, 0);
    if (self == NULL) {
        btik_free(handle);
        return NULL;
    }
    self->handle = handle;
    return (PyObject *)self;
}

#define STACK_TOK_CAP 4096

static PyObject *CoreBPE_encode_ordinary(CoreBPEObject *self, PyObject *arg) {
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(arg, &text_len);
    if (text_ptr == NULL) {
        return NULL;
    }
    if (text_len == 0) {
        return PyList_New(0);
    }

    uint32_t stack_buf[STACK_TOK_CAP];
    uint32_t *out_buf = stack_buf;
    size_t out_cap = STACK_TOK_CAP;
    bool heap_alloc = false;
    if ((size_t)text_len > STACK_TOK_CAP) {
        out_cap = (size_t)text_len;
        out_buf = (uint32_t *)malloc(out_cap * sizeof(uint32_t));
        if (out_buf == NULL) {
            return PyErr_NoMemory();
        }
        heap_alloc = true;
    }

    uint64_t spill_handle = 0;
    uint8_t err_buf[512];
    err_buf[0] = 0;
    int64_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_encode_ordinary(
        self->handle,
        (const uint8_t *)text_ptr,
        (size_t)text_len,
        out_buf,
        out_cap,
        &spill_handle,
        err_buf,
        sizeof(err_buf)
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (heap_alloc) free(out_buf);
        if (spill_handle) btik_u32_buf_free(spill_handle);
        return NULL;
    }

    PyObject *result = NULL;
    if (rc >= 0) {
        result = u32_array_to_pylist(out_buf, (size_t)rc);
    } else if (rc == -2 && spill_handle != 0) {
        uint32_t *spilled = NULL;
        size_t spilled_len = 0;
        if (drain_u32_spill(spill_handle, &spilled, &spilled_len) == 0) {
            result = u32_array_to_pylist(spilled, spilled_len);
            free(spilled);
        }
    } else {
        PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "Encode failed");
    }

    if (heap_alloc) free(out_buf);
    return result;
}

static int encode_with_allowed_raw(
    CoreBPEObject *self,
    const char *text_ptr,
    size_t text_len,
    PyObject *allowed_obj,
    uint32_t **out_heap,
    uint32_t *stack_buf,
    size_t stack_cap,
    uint32_t **final_ptr,
    size_t *final_len,
    bool force_heap_owner
) {
    uint8_t *a_blob = NULL;
    size_t a_blob_len = 0;
    uint32_t *a_offs = NULL;
    size_t a_offs_len = 0;
    if (pack_allowed_special(allowed_obj, &a_blob, &a_blob_len, &a_offs, &a_offs_len) < 0) {
        return -1;
    }

    uint32_t *out_buf = stack_buf;
    size_t out_cap = stack_cap;
    bool heap_alloc = false;
    if (force_heap_owner || text_len > stack_cap) {
        out_cap = text_len > 0 ? text_len : 1;
        out_buf = (uint32_t *)malloc(out_cap * sizeof(uint32_t));
        if (out_buf == NULL) {
            free(a_blob);
            free(a_offs);
            PyErr_NoMemory();
            return -1;
        }
        heap_alloc = true;
    }

    uint64_t spill_handle = 0;
    uint8_t err_buf[512];
    err_buf[0] = 0;
    int64_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_encode(
        self->handle,
        text_len ? (const uint8_t *)text_ptr : NULL,
        text_len,
        a_blob_len ? a_blob : NULL,
        a_blob_len,
        a_offs_len ? a_offs : NULL,
        a_offs_len,
        out_buf,
        out_cap,
        &spill_handle,
        err_buf,
        sizeof(err_buf)
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    free(a_blob);
    free(a_offs);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (heap_alloc) free(out_buf);
        if (spill_handle) btik_u32_buf_free(spill_handle);
        return -1;
    }

    if (rc >= 0) {
        *final_ptr = out_buf;
        *final_len = (size_t)rc;
        *out_heap = heap_alloc ? out_buf : NULL;
        return 0;
    }
    if (rc == -2 && spill_handle != 0) {
        if (heap_alloc) free(out_buf);
        uint32_t *spilled = NULL;
        size_t spilled_len = 0;
        if (drain_u32_spill(spill_handle, &spilled, &spilled_len) < 0) {
            return -1;
        }
        *final_ptr = spilled;
        *final_len = spilled_len;
        *out_heap = spilled;
        return 0;
    }

    if (heap_alloc) free(out_buf);
    PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "Encode failed");
    return -1;
}

static PyObject *CoreBPE_encode(CoreBPEObject *self, PyObject *args) {
    PyObject *text_obj = NULL;
    PyObject *allowed_obj = NULL;
    if (!PyArg_ParseTuple(args, "UO", &text_obj, &allowed_obj)) {
        return NULL;
    }
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(text_obj, &text_len);
    if (text_ptr == NULL) {
        return NULL;
    }

    uint32_t stack_buf[STACK_TOK_CAP];
    uint32_t *heap_buf = NULL;
    uint32_t *final_ptr = NULL;
    size_t final_len = 0;
    if (encode_with_allowed_raw(
            self, text_ptr, (size_t)text_len, allowed_obj,
            &heap_buf, stack_buf, STACK_TOK_CAP, &final_ptr, &final_len, false
        ) < 0) {
        return NULL;
    }
    PyObject *result = u32_array_to_pylist(final_ptr, final_len);
    free(heap_buf);
    return result;
}

static PyObject *CoreBPE_encode_to_tiktoken_buffer(CoreBPEObject *self, PyObject *args) {
    PyObject *text_obj = NULL;
    PyObject *allowed_obj = NULL;
    if (!PyArg_ParseTuple(args, "UO", &text_obj, &allowed_obj)) {
        return NULL;
    }
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(text_obj, &text_len);
    if (text_ptr == NULL) {
        return NULL;
    }

    uint32_t *heap_buf = NULL;
    uint32_t *final_ptr = NULL;
    size_t final_len = 0;
    if (encode_with_allowed_raw(
            self, text_ptr, (size_t)text_len, allowed_obj,
            &heap_buf, NULL, 0, &final_ptr, &final_len, true
        ) < 0) {
        return NULL;
    }

    TiktokenBufferObject *buf_obj = PyObject_New(TiktokenBufferObject, &TiktokenBufferType);
    if (buf_obj == NULL) {
        free(heap_buf);
        return NULL;
    }
    buf_obj->data = heap_buf;
    buf_obj->len = (Py_ssize_t)final_len;
    buf_obj->byte_len = (Py_ssize_t)(final_len * sizeof(uint32_t));
    return (PyObject *)buf_obj;
}

static PyObject *CoreBPE_encode_bytes(CoreBPEObject *self, PyObject *arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    size_t blen = (size_t)view.len;
    if (blen == 0) {
        PyBuffer_Release(&view);
        return PyList_New(0);
    }

    uint32_t stack_buf[STACK_TOK_CAP];
    uint32_t *out_buf = stack_buf;
    size_t out_cap = STACK_TOK_CAP;
    bool heap_alloc = false;
    if (blen > STACK_TOK_CAP) {
        out_cap = blen;
        out_buf = (uint32_t *)malloc(out_cap * sizeof(uint32_t));
        if (out_buf == NULL) {
            PyBuffer_Release(&view);
            return PyErr_NoMemory();
        }
        heap_alloc = true;
    }

    uint64_t spill_handle = 0;
    uint8_t err_buf[512];
    err_buf[0] = 0;
    int64_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_encode_bytes(
        self->handle,
        (const uint8_t *)view.buf,
        blen,
        out_buf,
        out_cap,
        &spill_handle,
        err_buf,
        sizeof(err_buf)
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&view);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (heap_alloc) free(out_buf);
        if (spill_handle) btik_u32_buf_free(spill_handle);
        return NULL;
    }

    PyObject *result = NULL;
    if (rc >= 0) {
        result = u32_array_to_pylist(out_buf, (size_t)rc);
    } else if (rc == -2 && spill_handle != 0) {
        uint32_t *spilled = NULL;
        size_t spilled_len = 0;
        if (drain_u32_spill(spill_handle, &spilled, &spilled_len) == 0) {
            result = u32_array_to_pylist(spilled, spilled_len);
            free(spilled);
        }
    } else {
        PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "Encode bytes failed");
    }

    if (heap_alloc) free(out_buf);
    return result;
}

static PyObject *CoreBPE_encode_with_unstable(CoreBPEObject *self, PyObject *args) {
    PyObject *text_obj = NULL;
    PyObject *allowed_obj = NULL;
    if (!PyArg_ParseTuple(args, "UO", &text_obj, &allowed_obj)) {
        return NULL;
    }
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(text_obj, &text_len);
    if (text_ptr == NULL) {
        return NULL;
    }

    uint8_t *a_blob = NULL;
    size_t a_blob_len = 0;
    uint32_t *a_offs = NULL;
    size_t a_offs_len = 0;
    if (pack_allowed_special(allowed_obj, &a_blob, &a_blob_len, &a_offs, &a_offs_len) < 0) {
        return NULL;
    }

    uint64_t tokens_buf = 0;
    uint64_t comp_flat_buf = 0;
    uint64_t comp_off_buf = 0;
    uint8_t err_buf[512];
    err_buf[0] = 0;
    int32_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_encode_with_unstable(
        self->handle,
        text_len ? (const uint8_t *)text_ptr : NULL,
        (size_t)text_len,
        a_blob_len ? a_blob : NULL,
        a_blob_len,
        a_offs_len ? a_offs : NULL,
        a_offs_len,
        &tokens_buf,
        &comp_flat_buf,
        &comp_off_buf,
        err_buf,
        sizeof(err_buf)
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    free(a_blob);
    free(a_offs);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (tokens_buf) btik_u32_buf_free(tokens_buf);
        if (comp_flat_buf) btik_u32_buf_free(comp_flat_buf);
        if (comp_off_buf) btik_u32_buf_free(comp_off_buf);
        return NULL;
    }
    if (rc != 0) {
        if (tokens_buf) btik_u32_buf_free(tokens_buf);
        if (comp_flat_buf) btik_u32_buf_free(comp_flat_buf);
        if (comp_off_buf) btik_u32_buf_free(comp_off_buf);
        PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "encode_with_unstable failed");
        return NULL;
    }

    uint32_t *toks = NULL;
    size_t toks_len = 0;
    uint32_t *flat = NULL;
    size_t flat_len = 0;
    uint32_t *offs = NULL;
    size_t offs_len = 0;

    if (drain_u32_spill(tokens_buf, &toks, &toks_len) < 0) {
        btik_u32_buf_free(comp_flat_buf);
        btik_u32_buf_free(comp_off_buf);
        return NULL;
    }
    if (drain_u32_spill(comp_flat_buf, &flat, &flat_len) < 0) {
        free(toks);
        btik_u32_buf_free(comp_off_buf);
        return NULL;
    }
    if (drain_u32_spill(comp_off_buf, &offs, &offs_len) < 0) {
        free(toks);
        free(flat);
        return NULL;
    }

    PyObject *py_toks = u32_array_to_pylist(toks, toks_len);
    free(toks);
    if (py_toks == NULL) {
        free(flat);
        free(offs);
        return NULL;
    }

    size_t n_comp = offs_len > 0 ? offs_len - 1 : 0;
    PyObject *py_comps = PyList_New((Py_ssize_t)n_comp);
    if (py_comps == NULL) {
        Py_DECREF(py_toks);
        free(flat);
        free(offs);
        return NULL;
    }
    for (size_t i = 0; i < n_comp; i++) {
        uint32_t s = offs[i];
        uint32_t e = offs[i + 1];
        PyObject *seq = u32_array_to_pylist(flat + s, (size_t)(e - s));
        if (seq == NULL) {
            Py_DECREF(py_comps);
            Py_DECREF(py_toks);
            free(flat);
            free(offs);
            return NULL;
        }
        PyList_SET_ITEM(py_comps, (Py_ssize_t)i, seq);
    }
    free(flat);
    free(offs);

    PyObject *tuple = PyTuple_New(2);
    if (tuple == NULL) {
        Py_DECREF(py_toks);
        Py_DECREF(py_comps);
        return NULL;
    }
    PyTuple_SET_ITEM(tuple, 0, py_toks);
    PyTuple_SET_ITEM(tuple, 1, py_comps);
    return tuple;
}

static PyObject *CoreBPE_encode_single_token(CoreBPEObject *self, PyObject *arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    uint32_t rank = 0;
    ensure_blood_thread_entered();
    int32_t rc = btik_encode_single_token(
        self->handle,
        view.len ? (const uint8_t *)view.buf : NULL,
        (size_t)view.len,
        &rank
    );
    int32_t trap_code = blood_last_trap_code();
    const char *trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(trap_code, trap_msg) < 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    if (rc == 1) {
        PyBuffer_Release(&view);
        return PyLong_FromUnsignedLong((unsigned long)rank);
    }
    if (rc == 0) {
        PyObject *key = PyBytes_FromStringAndSize((const char *)view.buf, view.len);
        PyBuffer_Release(&view);
        if (key != NULL) {
            PyErr_SetObject(PyExc_KeyError, key);
            Py_DECREF(key);
        }
        return NULL;
    }
    PyBuffer_Release(&view);
    PyErr_SetString(PyExc_RuntimeError, "Invalid CoreBPE handle");
    return NULL;
}

static PyObject *CoreBPE_encode_single_piece(CoreBPEObject *self, PyObject *arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    size_t plen = (size_t)view.len;
    if (plen == 0) {
        PyBuffer_Release(&view);
        return PyList_New(0);
    }

    uint32_t stack_buf[STACK_TOK_CAP];
    uint32_t *out_buf = stack_buf;
    size_t out_cap = STACK_TOK_CAP;
    bool heap_alloc = false;
    if (plen > STACK_TOK_CAP) {
        out_cap = plen;
        out_buf = (uint32_t *)malloc(out_cap * sizeof(uint32_t));
        if (out_buf == NULL) {
            PyBuffer_Release(&view);
            return PyErr_NoMemory();
        }
        heap_alloc = true;
    }

    uint64_t spill_handle = 0;
    uint8_t err_buf[512];
    err_buf[0] = 0;
    ensure_blood_thread_entered();
    int64_t rc = btik_encode_single_piece(
        self->handle,
        (const uint8_t *)view.buf,
        plen,
        out_buf,
        out_cap,
        &spill_handle,
        err_buf,
        sizeof(err_buf)
    );
    int32_t trap_code = blood_last_trap_code();
    const char *trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    PyBuffer_Release(&view);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (heap_alloc) free(out_buf);
        if (spill_handle) btik_u32_buf_free(spill_handle);
        return NULL;
    }

    PyObject *result = NULL;
    if (rc >= 0) {
        result = u32_array_to_pylist(out_buf, (size_t)rc);
    } else if (rc == -2 && spill_handle != 0) {
        uint32_t *spilled = NULL;
        size_t spilled_len = 0;
        if (drain_u32_spill(spill_handle, &spilled, &spilled_len) == 0) {
            result = u32_array_to_pylist(spilled, spilled_len);
            free(spilled);
        }
    } else {
        PyErr_SetString(PyExc_ValueError, err_buf[0] ? (const char *)err_buf : "Encode piece failed");
    }

    if (heap_alloc) free(out_buf);
    return result;
}

static PyObject *CoreBPE_decode_bytes(CoreBPEObject *self, PyObject *arg) {
    PyObject *seq = PySequence_Fast(arg, "tokens must be a sequence");
    if (seq == NULL) {
        return NULL;
    }
    Py_ssize_t n_signed = PySequence_Fast_GET_SIZE(seq);
    size_t n = (size_t)n_signed;
    if (n == 0) {
        Py_DECREF(seq);
        return PyBytes_FromStringAndSize("", 0);
    }

    uint32_t stack_toks[STACK_TOK_CAP];
    uint32_t *toks = stack_toks;
    bool toks_heap = false;
    if (n > STACK_TOK_CAP) {
        toks = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (toks == NULL) {
            Py_DECREF(seq);
            return PyErr_NoMemory();
        }
        toks_heap = true;
    }

    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (size_t i = 0; i < n; i++) {
        if (parse_u32_obj(items[i], &toks[i]) < 0) {
            if (toks_heap) free(toks);
            Py_DECREF(seq);
            return NULL;
        }
    }
    Py_DECREF(seq);

    size_t est_cap = n * 6;
    if (est_cap < 256) est_cap = 256;
    PyObject *bytes_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)est_cap);
    if (bytes_obj == NULL) {
        if (toks_heap) free(toks);
        return NULL;
    }
    uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(bytes_obj);

    uint64_t spill_handle = 0;
    uint32_t bad_token = 0;
    int64_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_decode_bytes(
        self->handle,
        toks,
        n,
        dst,
        est_cap,
        &spill_handle,
        &bad_token
    );
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    if (toks_heap) free(toks);

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        Py_DECREF(bytes_obj);
        if (spill_handle) btik_u8_buf_free(spill_handle);
        return NULL;
    }
    if (rc >= 0) {
        if ((size_t)rc != est_cap) {
            if (_PyBytes_Resize(&bytes_obj, (Py_ssize_t)rc) < 0) {
                return NULL;
            }
        }
        return bytes_obj;
    }
    Py_DECREF(bytes_obj);
    if (rc == -2 && spill_handle != 0) {
        return drain_u8_spill_to_pybytes(spill_handle);
    }
    if (rc == -3) {
        PyErr_Format(PyExc_KeyError, "Invalid token for decoding: %u", bad_token);
        return NULL;
    }
    PyErr_SetString(PyExc_RuntimeError, "Invalid CoreBPE handle");
    return NULL;
}

static PyObject *CoreBPE_decode_single_token_bytes(CoreBPEObject *self, PyObject *arg) {
    uint32_t token = 0;
    if (parse_u32_obj(arg, &token) < 0) {
        return NULL;
    }
    uint8_t stack_buf[256];
    uint64_t spill_handle = 0;
    ensure_blood_thread_entered();
    int64_t rc = btik_decode_single(self->handle, token, stack_buf, sizeof(stack_buf), &spill_handle);
    int32_t trap_code = blood_last_trap_code();
    const char *trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (spill_handle) btik_u8_buf_free(spill_handle);
        return NULL;
    }
    if (rc >= 0) {
        return PyBytes_FromStringAndSize((const char *)stack_buf, (Py_ssize_t)rc);
    }
    if (rc == -2 && spill_handle != 0) {
        return drain_u8_spill_to_pybytes(spill_handle);
    }
    if (rc == -3) {
        PyErr_Format(PyExc_KeyError, "%u", token);
        return NULL;
    }
    PyErr_SetString(PyExc_RuntimeError, "Invalid CoreBPE handle");
    return NULL;
}

static PyObject *CoreBPE_token_byte_values(CoreBPEObject *self, PyObject *Py_UNUSED(ignored)) {
    uint64_t blob_buf = 0;
    uint64_t off_buf = 0;
    int32_t rc = 0;
    int32_t trap_code = 0;
    const char *trap_msg = NULL;

    Py_BEGIN_ALLOW_THREADS
    ensure_blood_thread_entered();
    rc = btik_token_byte_values(self->handle, &blob_buf, &off_buf);
    trap_code = blood_last_trap_code();
    trap_msg = trap_code ? blood_last_trap_msg() : NULL;
    Py_END_ALLOW_THREADS

    if (check_blood_trap(trap_code, trap_msg) < 0) {
        if (blob_buf) btik_u8_buf_free(blob_buf);
        if (off_buf) btik_u32_buf_free(off_buf);
        return NULL;
    }
    if (rc != 0) {
        if (blob_buf) btik_u8_buf_free(blob_buf);
        if (off_buf) btik_u32_buf_free(off_buf);
        PyErr_SetString(PyExc_RuntimeError, "Invalid CoreBPE handle");
        return NULL;
    }

    size_t blob_len = (size_t)btik_u8_buf_len(blob_buf);
    uint8_t *blob = (uint8_t *)malloc(blob_len > 0 ? blob_len : 1);
    if (blob == NULL) {
        btik_u8_buf_free(blob_buf);
        btik_u32_buf_free(off_buf);
        return PyErr_NoMemory();
    }
    int64_t brc = btik_u8_buf_drain(blob_buf, blob, blob_len);
    if (brc < 0) {
        free(blob);
        btik_u32_buf_free(off_buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to drain token byte blob");
        return NULL;
    }

    uint32_t *offs = NULL;
    size_t offs_len = 0;
    if (drain_u32_spill(off_buf, &offs, &offs_len) < 0) {
        free(blob);
        return NULL;
    }

    size_t n = offs_len > 0 ? offs_len - 1 : 0;
    PyObject *list = PyList_New((Py_ssize_t)n);
    if (list == NULL) {
        free(blob);
        free(offs);
        return NULL;
    }
    for (size_t i = 0; i < n; i++) {
        uint32_t s = offs[i];
        uint32_t e = offs[i + 1];
        PyObject *item = PyBytes_FromStringAndSize((const char *)(blob + s), (Py_ssize_t)(e - s));
        if (item == NULL) {
            Py_DECREF(list);
            free(blob);
            free(offs);
            return NULL;
        }
        PyList_SET_ITEM(list, (Py_ssize_t)i, item);
    }
    free(blob);
    free(offs);
    return list;
}

static PyMethodDef CoreBPE_methods[] = {
    {"encode_ordinary", (PyCFunction)CoreBPE_encode_ordinary, METH_O, NULL},
    {"encode", (PyCFunction)CoreBPE_encode, METH_VARARGS, NULL},
    {"encode_to_tiktoken_buffer", (PyCFunction)CoreBPE_encode_to_tiktoken_buffer, METH_VARARGS, NULL},
    {"_encode_bytes", (PyCFunction)CoreBPE_encode_bytes, METH_O, NULL},
    {"encode_with_unstable", (PyCFunction)CoreBPE_encode_with_unstable, METH_VARARGS, NULL},
    {"encode_single_token", (PyCFunction)CoreBPE_encode_single_token, METH_O, NULL},
    {"encode_single_piece", (PyCFunction)CoreBPE_encode_single_piece, METH_O, NULL},
    {"decode_bytes", (PyCFunction)CoreBPE_decode_bytes, METH_O, NULL},
    {"decode_single_token_bytes", (PyCFunction)CoreBPE_decode_single_token_bytes, METH_O, NULL},
    {"token_byte_values", (PyCFunction)CoreBPE_token_byte_values, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CoreBPEType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tiktoken._tiktoken.CoreBPE",
    .tp_basicsize = sizeof(CoreBPEObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)CoreBPE_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = CoreBPE_methods,
    .tp_new = CoreBPE_new,
};

static int tiktoken_exec(PyObject *m) {
    if (PyType_Ready(&TiktokenBufferType) < 0) {
        return -1;
    }
    if (PyType_Ready(&CoreBPEType) < 0) {
        return -1;
    }
    Py_INCREF(&CoreBPEType);
    if (PyModule_AddObject(m, "CoreBPE", (PyObject *)&CoreBPEType) < 0) {
        Py_DECREF(&CoreBPEType);
        return -1;
    }
    return 0;
}

static PyModuleDef_Slot tiktoken_slots[] = {
    {Py_mod_exec, tiktoken_exec},
#ifdef Py_MOD_GIL_NOT_USED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef tiktoken_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_tiktoken",
    .m_doc = "Blood-backed BPE tokenizer extension",
    .m_size = 0,
    .m_slots = tiktoken_slots,
};

PyMODINIT_FUNC PyInit__tiktoken(void) {
    return PyModuleDef_Init(&tiktoken_module);
}
