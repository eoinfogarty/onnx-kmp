#ifndef ONNX_KMP_H
#define ONNX_KMP_H

#include <stddef.h>
#include <stdint.h>

typedef struct OnnxKmpSession OnnxKmpSession;

typedef struct {
    char *name;
    int32_t element_type;
    int64_t *shape;
    size_t rank;
} OnnxKmpTensorInfo;

typedef struct {
    OnnxKmpTensorInfo *items;
    size_t count;
    char *error;
} OnnxKmpTensorInfoList;

typedef struct {
    const char *name;
    const float *data;
    size_t data_count;
    const int64_t *shape;
    size_t rank;
} OnnxKmpInputTensor;

typedef struct {
    char *name;
    float *data;
    size_t data_count;
    int64_t *shape;
    size_t rank;
} OnnxKmpOutputTensor;

typedef struct {
    OnnxKmpOutputTensor *tensors;
    size_t count;
    char *error;
} OnnxKmpRunResult;

int onnx_kmp_is_available(void);

OnnxKmpSession *onnx_kmp_create_from_file(
    const char *path,
    int32_t intra_op_threads,
    int32_t inter_op_threads
);

OnnxKmpSession *onnx_kmp_create_from_bytes(
    const uint8_t *bytes,
    size_t byte_count,
    int32_t intra_op_threads,
    int32_t inter_op_threads
);

const char *onnx_kmp_session_error(const OnnxKmpSession *session);

OnnxKmpTensorInfoList *onnx_kmp_get_inputs(OnnxKmpSession *session);
OnnxKmpTensorInfoList *onnx_kmp_get_outputs(OnnxKmpSession *session);
void onnx_kmp_tensor_info_list_free(OnnxKmpTensorInfoList *list);

OnnxKmpRunResult *onnx_kmp_run(
    OnnxKmpSession *session,
    const OnnxKmpInputTensor *inputs,
    size_t input_count,
    const char *const *output_names,
    size_t output_count,
    size_t max_output_elements
);

void onnx_kmp_run_result_free(OnnxKmpRunResult *result);
void onnx_kmp_close(OnnxKmpSession *session);

#endif
