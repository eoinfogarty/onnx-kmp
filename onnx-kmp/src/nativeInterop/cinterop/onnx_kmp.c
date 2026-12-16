#include "onnx_kmp.h"

#include <onnxruntime/coreml_provider_factory.h>
#include <onnxruntime/onnxruntime_c_api.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct OnnxKmpSession {
  const OrtApi *api;
  OrtSession *session;
  char *error;
};

static pthread_once_t g_env_once = PTHREAD_ONCE_INIT;
static const OrtApi *g_ort_api = NULL;
static OrtEnv *g_ort_env = NULL;
static char *g_env_error = NULL;
static uint64_t g_empty_data = 0;
static int64_t g_empty_dim = 0;

static char *dup_cstr(const char *src) {
  if (!src) return NULL;
  size_t len = strlen(src);
  char *copy = (char *)malloc(len + 1);
  if (!copy) return NULL;
  memcpy(copy, src, len + 1);
  return copy;
}

static char *take_ort_error(const OrtApi *api, OrtStatus *status) {
  if (!status) return NULL;
  const char *msg = api->GetErrorMessage(status);
  char *copy = dup_cstr(msg ? msg : "ONNX Runtime error");
  api->ReleaseStatus(status);
  return copy;
}

static size_t element_byte_size(enum ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return sizeof(float);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return sizeof(int32_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return sizeof(int64_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return 1;
    default:
      return 0;
  }
}

static void init_global_env(void) {
  const OrtApiBase *base = OrtGetApiBase();
  if (!base) {
    g_env_error = dup_cstr("OrtGetApiBase returned NULL");
    return;
  }
  g_ort_api = base->GetApi(ORT_API_VERSION);
  if (!g_ort_api) {
    g_env_error = dup_cstr("Unsupported ONNX Runtime C API version");
    return;
  }
  g_env_error = take_ort_error(
    g_ort_api,
    g_ort_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "onnx-kmp", &g_ort_env)
  );
}

int onnx_kmp_is_available(void) {
  pthread_once(&g_env_once, init_global_env);
  return (g_ort_api != NULL && g_ort_env != NULL && g_env_error == NULL) ? 1 : 0;
}

static OrtSessionOptions *build_session_options(
  const OrtApi *api,
  int32_t intra_op_threads,
  int32_t inter_op_threads,
  int32_t use_auto_ep,
  int *out_auto_ep_applied,
  char **out_error
) {
  if (out_auto_ep_applied) *out_auto_ep_applied = 0;
  OrtSessionOptions *opts = NULL;
  *out_error = take_ort_error(api, api->CreateSessionOptions(&opts));
  if (*out_error) return NULL;
  if (intra_op_threads > 0) {
    *out_error = take_ort_error(api, api->SetIntraOpNumThreads(opts, (int)intra_op_threads));
    if (*out_error) {
      api->ReleaseSessionOptions(opts);
      return NULL;
    }
  }
  if (inter_op_threads > 0) {
    *out_error = take_ort_error(api, api->SetInterOpNumThreads(opts, (int)inter_op_threads));
    if (*out_error) {
      api->ReleaseSessionOptions(opts);
      return NULL;
    }
  }
  if (use_auto_ep != 0) {
    OrtStatus *ep_status = OrtSessionOptionsAppendExecutionProvider_CoreML(opts, COREML_FLAG_USE_NONE);
    if (ep_status != NULL) {
      api->ReleaseStatus(ep_status);
    } else if (out_auto_ep_applied) {
      *out_auto_ep_applied = 1;
    }
  }
  return opts;
}

static OnnxKmpSession *alloc_session_shell(void) {
  pthread_once(&g_env_once, init_global_env);
  OnnxKmpSession *s = (OnnxKmpSession *)calloc(1, sizeof(*s));
  if (!s) return NULL;
  s->api = g_ort_api;
  if (g_env_error) {
    s->error = dup_cstr(g_env_error);
    return s;
  }
  if (!s->api || !g_ort_env) {
    s->error = dup_cstr("ONNX Runtime environment is unavailable");
    return s;
  }
  return s;
}

OnnxKmpSession *onnx_kmp_create_from_file(
  const char *path,
  int32_t intra_op_threads,
  int32_t inter_op_threads,
  int32_t use_auto_ep
) {
  OnnxKmpSession *s = alloc_session_shell();
  if (!s || s->error) return s;
  if (!path || path[0] == '\0') {
    s->error = dup_cstr("Model path must not be empty");
    return s;
  }
  int auto_applied = 0;
  OrtSessionOptions *opts = build_session_options(
    s->api, intra_op_threads, inter_op_threads, use_auto_ep, &auto_applied, &s->error
  );
  if (!opts) return s;
  s->error = take_ort_error(s->api, s->api->CreateSession(g_ort_env, path, opts, &s->session));
  s->api->ReleaseSessionOptions(opts);
  if (s->error && auto_applied) {
    free(s->error);
    s->error = NULL;
    opts = build_session_options(s->api, intra_op_threads, inter_op_threads, 0, NULL, &s->error);
    if (!opts) return s;
    s->error = take_ort_error(s->api, s->api->CreateSession(g_ort_env, path, opts, &s->session));
    s->api->ReleaseSessionOptions(opts);
  }
  return s;
}

OnnxKmpSession *onnx_kmp_create_from_bytes(
  const uint8_t *bytes,
  size_t byte_count,
  int32_t intra_op_threads,
  int32_t inter_op_threads,
  int32_t use_auto_ep
) {
  OnnxKmpSession *s = alloc_session_shell();
  if (!s || s->error) return s;
  if (!bytes || byte_count == 0) {
    s->error = dup_cstr("Model bytes must not be empty");
    return s;
  }
  int auto_applied = 0;
  OrtSessionOptions *opts = build_session_options(
    s->api, intra_op_threads, inter_op_threads, use_auto_ep, &auto_applied, &s->error
  );
  if (!opts) return s;
  s->error = take_ort_error(
    s->api,
    s->api->CreateSessionFromArray(g_ort_env, bytes, byte_count, opts, &s->session)
  );
  s->api->ReleaseSessionOptions(opts);
  if (s->error && auto_applied) {
    free(s->error);
    s->error = NULL;
    opts = build_session_options(s->api, intra_op_threads, inter_op_threads, 0, NULL, &s->error);
    if (!opts) return s;
    s->error = take_ort_error(
      s->api,
      s->api->CreateSessionFromArray(g_ort_env, bytes, byte_count, opts, &s->session)
    );
    s->api->ReleaseSessionOptions(opts);
  }
  return s;
}

const char *onnx_kmp_session_error(const OnnxKmpSession *session) {
  if (!session) return "Cannot allocate ONNX session";
  return session->error;
}

static OnnxKmpTensorInfoList *extract_io_info(OnnxKmpSession *session, int is_input) {
  OnnxKmpTensorInfoList *list = (OnnxKmpTensorInfoList *)calloc(1, sizeof(*list));
  if (!list) return NULL;
  if (!session || !session->session) {
    list->error = dup_cstr("ONNX session is not initialized");
    return list;
  }
  const OrtApi *api = session->api;
  OrtAllocator *allocator = NULL;
  OrtTypeInfo *type_info = NULL;
  char *ort_name = NULL;
  size_t count = 0;

#define CHECK_IO(call) do { \
  list->error = take_ort_error(api, (call)); \
  if (list->error) goto io_cleanup; \
} while (0)

  CHECK_IO(api->GetAllocatorWithDefaultOptions(&allocator));
  if (is_input) {
    CHECK_IO(api->SessionGetInputCount(session->session, &count));
  } else {
    CHECK_IO(api->SessionGetOutputCount(session->session, &count));
  }
  if (count > SIZE_MAX / sizeof(OnnxKmpTensorInfo)) {
    list->error = dup_cstr("Tensor metadata count overflow");
    goto io_cleanup;
  }
  if (count == 0) goto io_cleanup;

  list->items = (OnnxKmpTensorInfo *)calloc(count, sizeof(OnnxKmpTensorInfo));
  if (!list->items) {
    list->error = dup_cstr("Cannot allocate tensor metadata");
    goto io_cleanup;
  }
  list->count = count;

  for (size_t i = 0; i < count; i++) {
    OnnxKmpTensorInfo *dst = &list->items[i];
    enum ONNXType onnx_type = ONNX_TYPE_UNKNOWN;
    if (is_input) {
      CHECK_IO(api->SessionGetInputName(session->session, i, allocator, &ort_name));
      CHECK_IO(api->SessionGetInputTypeInfo(session->session, i, &type_info));
    } else {
      CHECK_IO(api->SessionGetOutputName(session->session, i, allocator, &ort_name));
      CHECK_IO(api->SessionGetOutputTypeInfo(session->session, i, &type_info));
    }
    dst->name = dup_cstr(ort_name);
    allocator->Free(allocator, ort_name);
    ort_name = NULL;
    if (!dst->name) {
      list->error = dup_cstr("Cannot allocate tensor name");
      goto io_cleanup;
    }

    CHECK_IO(api->GetOnnxTypeFromTypeInfo(type_info, &onnx_type));
    if (onnx_type == ONNX_TYPE_TENSOR) {
      const OrtTensorTypeAndShapeInfo *tensor_info = NULL;
      enum ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      size_t rank = 0;
      CHECK_IO(api->CastTypeInfoToTensorInfo(type_info, &tensor_info));
      if (tensor_info) {
        CHECK_IO(api->GetTensorElementType(tensor_info, &elem_type));
        CHECK_IO(api->GetDimensionsCount(tensor_info, &rank));
        if (rank > SIZE_MAX / sizeof(int64_t)) {
          list->error = dup_cstr("Tensor rank overflow");
          goto io_cleanup;
        }
        dst->element_type = (int32_t)elem_type;
        dst->rank = rank;
        if (rank > 0) {
          dst->shape = (int64_t *)calloc(rank, sizeof(int64_t));
          if (!dst->shape) {
            list->error = dup_cstr("Cannot allocate tensor shape");
            goto io_cleanup;
          }
          CHECK_IO(api->GetDimensions(tensor_info, dst->shape, rank));
        }
      }
    } else {
      dst->element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      dst->rank = 0;
    }
    api->ReleaseTypeInfo(type_info);
    type_info = NULL;
  }

io_cleanup:
  if (ort_name && allocator) allocator->Free(allocator, ort_name);
  if (type_info) api->ReleaseTypeInfo(type_info);
  return list;
#undef CHECK_IO
}

OnnxKmpTensorInfoList *onnx_kmp_get_inputs(OnnxKmpSession *session) {
  return extract_io_info(session, 1);
}

OnnxKmpTensorInfoList *onnx_kmp_get_outputs(OnnxKmpSession *session) {
  return extract_io_info(session, 0);
}

void onnx_kmp_tensor_info_list_free(OnnxKmpTensorInfoList *list) {
  if (!list) return;
  if (list->items) {
    for (size_t i = 0; i < list->count; i++) {
      free(list->items[i].name);
      free(list->items[i].shape);
    }
    free(list->items);
  }
  free(list->error);
  free(list);
}

// Keep ORT outputs alive until Kotlin has copied them. The public result is
// the first member so the C interop layout stays independent of ORT types.
typedef struct {
  OnnxKmpRunResult result;
  OrtValue **values;
} OwnedRunResult;

OnnxKmpRunResult *onnx_kmp_run(
  OnnxKmpSession *session,
  const OnnxKmpInputTensor *inputs,
  size_t input_count,
  const char *const *output_names,
  size_t output_count
) {
  OwnedRunResult *owned = calloc(1, sizeof(*owned));
  if (!owned) return NULL;
  OnnxKmpRunResult *result = &owned->result;
  if (!session || !session->session) {
    result->error = dup_cstr("ONNX session is closed");
    return result;
  }
  if (output_count == 0 || !output_names) {
    result->error = dup_cstr("At least one output tensor name is required");
    return result;
  }
  if (output_count > SIZE_MAX / sizeof(OrtValue *) || output_count > SIZE_MAX / sizeof(OnnxKmpOutputTensor)) {
    result->error = dup_cstr("Output count overflow");
    return result;
  }
  if (input_count > 0 && !inputs) {
    result->error = dup_cstr("Input tensor array is NULL");
    return result;
  }
  if (input_count > SIZE_MAX / sizeof(const char *) || input_count > SIZE_MAX / sizeof(OrtValue *)) {
    result->error = dup_cstr("Input count overflow");
    return result;
  }

  const OrtApi *api = session->api;
  OrtMemoryInfo *memory_info = NULL;
  const char **in_names = NULL;
  OrtValue **in_values = NULL;
  OrtTensorTypeAndShapeInfo *out_info = NULL;

#define CHECK_RUN(call) do { \
  result->error = take_ort_error(api, (call)); \
  if (result->error) goto run_cleanup; \
} while (0)

  owned->values = calloc(output_count, sizeof(OrtValue *));
  result->tensors = (OnnxKmpOutputTensor *)calloc(output_count, sizeof(OnnxKmpOutputTensor));
  if (!owned->values || !result->tensors) {
    result->error = dup_cstr("Cannot allocate ONNX output buffers");
    goto run_cleanup;
  }
  result->count = output_count;

  if (input_count > 0) {
    in_names = (const char **)calloc(input_count, sizeof(const char *));
    in_values = (OrtValue **)calloc(input_count, sizeof(OrtValue *));
    if (!in_names || !in_values) {
      result->error = dup_cstr("Cannot allocate ONNX input arrays");
      goto run_cleanup;
    }
    CHECK_RUN(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info));
    for (size_t i = 0; i < input_count; i++) {
      const OnnxKmpInputTensor *spec = &inputs[i];
      if (!spec->name || spec->name[0] == '\0') {
        result->error = dup_cstr("Input tensor name must not be empty");
        goto run_cleanup;
      }
      enum ONNXTensorElementDataType elem_type = (enum ONNXTensorElementDataType)spec->element_type;
      if (element_byte_size(elem_type) == 0) {
        result->error = dup_cstr("Unsupported input tensor element type");
        goto run_cleanup;
      }
      in_names[i] = spec->name;
      void *data_ptr = (spec->byte_length > 0 && spec->data) ? (void *)spec->data : (void *)&g_empty_data;
      const int64_t *shape_ptr = (spec->rank > 0 && spec->shape) ? spec->shape : &g_empty_dim;
      CHECK_RUN(api->CreateTensorWithDataAsOrtValue(
        memory_info,
        data_ptr,
        spec->byte_length,
        shape_ptr,
        spec->rank,
        elem_type,
        &in_values[i]
      ));
    }
  }

  CHECK_RUN(api->Run(
    session->session,
    NULL,
    in_names,
    (const OrtValue *const *)in_values,
    input_count,
    output_names,
    output_count,
    owned->values
  ));

  for (size_t i = 0; i < output_count; i++) {
    enum ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t rank = 0;
    size_t elem_count = 0;
    OnnxKmpOutputTensor *dst = &result->tensors[i];

    dst->name = dup_cstr(output_names[i]);
    if (!dst->name) {
      result->error = dup_cstr("Cannot allocate output tensor name");
      goto run_cleanup;
    }
    CHECK_RUN(api->GetTensorTypeAndShape(owned->values[i], &out_info));
    CHECK_RUN(api->GetTensorElementType(out_info, &elem_type));
    size_t elem_size = element_byte_size(elem_type);
    if (elem_size == 0) {
      result->error = dup_cstr("Unsupported output tensor element type");
      goto run_cleanup;
    }
    CHECK_RUN(api->GetDimensionsCount(out_info, &rank));
    CHECK_RUN(api->GetTensorShapeElementCount(out_info, &elem_count));
    if (elem_count > SIZE_MAX / elem_size || rank > SIZE_MAX / sizeof(int64_t)) {
      result->error = dup_cstr("Model output tensor size overflow");
      goto run_cleanup;
    }
    dst->element_type = (int32_t)elem_type;
    dst->rank = rank;
    dst->byte_length = elem_count * elem_size;
    if (rank > 0) {
      dst->shape = (int64_t *)calloc(rank, sizeof(int64_t));
      if (!dst->shape) {
        result->error = dup_cstr("Cannot allocate output tensor shape");
        goto run_cleanup;
      }
      CHECK_RUN(api->GetDimensions(out_info, dst->shape, rank));
    }
    if (elem_count > 0) {
      CHECK_RUN(api->GetTensorMutableData(owned->values[i], &dst->data));
    }
    api->ReleaseTensorTypeAndShapeInfo(out_info);
    out_info = NULL;
  }

run_cleanup:
  if (out_info) api->ReleaseTensorTypeAndShapeInfo(out_info);
  if (in_values) {
    for (size_t i = 0; i < input_count; i++) {
      if (in_values[i]) api->ReleaseValue(in_values[i]);
    }
    free(in_values);
  }
  free(in_names);
  if (memory_info) api->ReleaseMemoryInfo(memory_info);
  return result;
#undef CHECK_RUN
}

void onnx_kmp_run_result_free(OnnxKmpRunResult *result) {
  if (!result) return;
  OwnedRunResult *owned = (OwnedRunResult *)result;
  if (result->tensors) {
    for (size_t i = 0; i < result->count; i++) {
      free(result->tensors[i].name);
      if (owned->values[i]) g_ort_api->ReleaseValue(owned->values[i]);
      free(result->tensors[i].shape);
    }
    free(result->tensors);
  }
  free(owned->values);
  free(result->error);
  free(owned);
}

void onnx_kmp_close(OnnxKmpSession *session) {
  if (!session) return;
  if (session->session && session->api) {
    session->api->ReleaseSession(session->session);
    session->session = NULL;
  }
  free(session->error);
  session->error = NULL;
  free(session);
}
