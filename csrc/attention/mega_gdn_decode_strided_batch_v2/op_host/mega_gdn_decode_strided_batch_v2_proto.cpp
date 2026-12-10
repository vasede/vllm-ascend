#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnDecodeStridedBatchV2(gert::InferShapeContext* context)
{
    const gert::Shape* qkvShape = context->GetInputShape(0);
    const gert::Shape* zShape = context->GetInputShape(1);
    const gert::Shape* convWeightShape = context->GetInputShape(4);
    const gert::Shape* convStateShape = context->GetInputShape(5);
    const gert::Shape* aLogShape = context->GetInputShape(6);
    const gert::Shape* ssmStateShape = context->GetInputShape(8);
    const gert::Shape* readIdxShape = context->GetInputShape(9);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, convWeightShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, convStateShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, aLogShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, ssmStateShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, readIdxShape);

    if (qkvShape->GetDimNum() == 2 && zShape->GetDimNum() == 3) {
        *context->GetOutputShape(0) = *qkvShape;
        *context->GetOutputShape(3) = *zShape;
    } else {
        const int64_t batch = readIdxShape->GetDim(0);
        const int64_t convDim = convWeightShape->GetDim(1);
        const int64_t numVHeads = aLogShape->GetDim(0);
        *context->GetOutputShape(0) = gert::Shape{batch, convDim};
        *context->GetOutputShape(3) = gert::Shape{batch, numVHeads, 128};
    }
    *context->GetOutputShape(1) = *convStateShape;
    *context->GetOutputShape(2) = *ssmStateShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaGdnDecodeStridedBatchV2).InferShape(InferShapeMegaGdnDecodeStridedBatchV2);

} // namespace ops
