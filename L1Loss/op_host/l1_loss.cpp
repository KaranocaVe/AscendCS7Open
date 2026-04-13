
#include "l1_loss_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstring>


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  L1LossTilingData tiling;
  // 解析 reduction
  const char* reduction = context->GetAttrs()->GetStr(0);
  int mode = 1; // mean
  if (reduction != nullptr) {
    if (std::strcmp(reduction, "none") == 0) {
      mode = 3;
    } else if (std::strcmp(reduction, "sum") == 0) {
      mode = 2;
    } else {
      mode = 1; // mean/其他非法值默认走 mean
    }
  }
  tiling.set_mode(mode);

  // 计算广播后的输出shape（右对齐补1），并得到总元素个数
  const gert::StorageShape* x_shape = context->GetInputShape(0);
  const gert::StorageShape* t_shape = context->GetInputShape(1);
  const int64_t x_dim = x_shape->GetStorageShape().GetDimNum();
  const int64_t t_dim = t_shape->GetStorageShape().GetDimNum();
  const int64_t out_dim = std::max<int64_t>(x_dim, t_dim);
  tiling.set_numDims(out_dim);

  int64_t xShapeArr[64] = {0};
  int64_t tShapeArr[64] = {0};
  int64_t outShapeArr[64] = {0};
  for (int i = 0; i < 64; i++) {
    xShapeArr[i] = 1;
    tShapeArr[i] = 1;
    outShapeArr[i] = 1;
  }
  for (int64_t i = 0; i < x_dim; i++) {
    xShapeArr[out_dim - x_dim + i] = x_shape->GetStorageShape().GetDim(i);
  }
  for (int64_t i = 0; i < t_dim; i++) {
    tShapeArr[out_dim - t_dim + i] = t_shape->GetStorageShape().GetDim(i);
  }

  uint64_t totalLength64 = 1;
  for (int64_t i = 0; i < out_dim; i++) {
    const int64_t xd = xShapeArr[i];
    const int64_t td = tShapeArr[i];
    // 非广播兼容场景：让 kernel 仍可运行，但这里给出最小可用shape（取max）
    outShapeArr[i] = std::max<int64_t>(xd, td);
    totalLength64 *= static_cast<uint64_t>(outShapeArr[i]);
  }
  const uint32_t totalLength = static_cast<uint32_t>(totalLength64);
  tiling.set_totalLength(totalLength);
  // bf16路径下避免aicore侧做bf16<->float强转：这里预先把totalLength编码成bf16(bit)
  uint16_t totalLengthBf16Bits = 0;
  {
    float f = static_cast<float>(totalLength);
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // round-to-nearest-even：bfloat16取高16位
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    totalLengthBf16Bits = static_cast<uint16_t>(u >> 16);
  }
  tiling.set_totalLengthBf16Bits(totalLengthBf16Bits);
  tiling.set_xLength(static_cast<uint32_t>(x_shape->GetStorageShape().GetShapeSize()));
  tiling.set_targetLength(static_cast<uint32_t>(t_shape->GetStorageShape().GetShapeSize()));
  tiling.set_xShape(xShapeArr);
  tiling.set_targetShape(tShapeArr);
  tiling.set_outShape(outShapeArr);

  // 基于UB大小选择tileDataNum（单核环境：blockDim=1，tile顺序处理）
  uint64_t ubSize = 0;
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

  constexpr uint32_t BLOCK_SIZE = 32; // 32B 对齐块
  const auto dataType = context->GetInputDesc(0)->GetDataType();
  uint32_t dtypeSize = GetSizeByDataType(dataType);
  if (dtypeSize == 0) {
    // 部分环境GetSizeByDataType对BF16会返回0，这里手动兜底为2字节
    dtypeSize = (dataType == ge::DT_BF16) ? 2 : GetSizeByDataType(ge::DT_FLOAT);
  }
  const uint32_t alignNum = BLOCK_SIZE / dtypeSize;

  // UB空间划分：2路输入双缓冲 +（none模式）1路输出双缓冲 + bf16额外中间buffer + 预留开销
  uint32_t ubDataNumber = 8;
  if (context->GetInputDesc(0)->GetDataType() == ge::DT_BF16 && mode == 3) {
    // bf16在kernel侧需要half中间buffer（2份tile），none模式还需要输出双缓冲
    ubDataNumber = 10;
  }
  uint32_t tileBlockNum = static_cast<uint32_t>((ubSize / BLOCK_SIZE) / ubDataNumber);
  tileBlockNum = std::max<uint32_t>(tileBlockNum, 1);
  uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / dtypeSize;
  tileDataNum = std::max<uint32_t>(tileDataNum, 1);
  tileDataNum = std::min<uint32_t>(tileDataNum, totalLength);
  // DataCopy要求32B对齐拷贝；tileDataNum尽量按alignNum对齐（tail由kernel处理）
  if (totalLength >= alignNum && tileDataNum >= alignNum) {
    tileDataNum = (tileDataNum / alignNum) * alignNum;
    tileDataNum = std::max<uint32_t>(tileDataNum, alignNum);
    tileDataNum = std::min<uint32_t>(tileDataNum, totalLength);
  }

  uint32_t tileNum = (totalLength + tileDataNum - 1) / tileDataNum;
  uint32_t tailDataNum = totalLength - (tileNum - 1) * tileDataNum;

  tiling.set_tileDataNum(tileDataNum);
  tiling.set_tileNum(tileNum);
  tiling.set_tailDataNum(tailDataNum);

  // 多核并行：按元素数动态选择参与核数，避免小shape下核启动开销过大
  // 说明：本题是纯矢量算子，优先使用 GetCoreNum() 获取可用AI Core总数（更通用，且能覆盖A2等平台）。
  uint32_t coreNum = ascendcPlatform.GetCoreNum();
  if (coreNum == 0) {
    // 少数平台 GetCoreNum 可能返回0：按官方示例退化为 aiv + vector
    coreNum = ascendcPlatform.GetCoreNumAiv() + ascendcPlatform.GetCoreNumVector();
  }
  if (coreNum == 0) {
    coreNum = ascendcPlatform.GetCoreNumAic();
  }
  if (coreNum == 0) {
    coreNum = 1;
  }
  constexpr uint32_t MIN_ELEMS_PER_CORE = 4096U;
  uint32_t usedCoreNum = 1U;
  if (totalLength > 0) {
    const uint32_t byWork = (totalLength + MIN_ELEMS_PER_CORE - 1U) / MIN_ELEMS_PER_CORE;
    usedCoreNum = std::min<uint32_t>(coreNum, std::max<uint32_t>(1U, byWork));
  }
  context->SetBlockDim(static_cast<int32_t>(usedCoreNum));
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  size_t* currentWorkspace = context->GetWorkspaceSizes(1);
  // sum/mean 需要跨核归约：用户workspace保存每个core的float partial sum
  size_t userWorkspaceSize = 0;
  if (mode != 3) {
    userWorkspaceSize = static_cast<size_t>(usedCoreNum) * sizeof(float);
    // 32B对齐，避免运行时对齐检查失败
    userWorkspaceSize = (userWorkspaceSize + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
  }
  // 部分库API可能需要系统workspace（GetUserWorkspace会基于系统workspace偏移用户workspace）
  const size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
  currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    const gert::Shape* t_shape = context->GetInputShape(1);
    gert::Shape* y_shape = context->GetOutputShape(0);

    // reduction属性：0号attr
    const char* reduction = context->GetAttrs()->GetStr(0);
    const bool is_none = (reduction != nullptr && std::strcmp(reduction, "none") == 0);

    if (!is_none) {
        // mean/sum：输出标量（0维）
        y_shape->SetDimNum(0);
        return GRAPH_SUCCESS;
    }

    // none：输出为输入广播后的shape
    const int64_t x_dim = x_shape->GetDimNum();
    const int64_t t_dim = t_shape->GetDimNum();
    const int64_t out_dim = std::max<int64_t>(x_dim, t_dim);
    y_shape->SetDimNum(out_dim);

    for (int64_t i = 0; i < out_dim; i++) {
        const int64_t xd = (i < out_dim - x_dim) ? 1 : x_shape->GetDim(i - (out_dim - x_dim));
        const int64_t td = (i < out_dim - t_dim) ? 1 : t_shape->GetDim(i - (out_dim - t_dim));
        // 仅处理可广播场景（否则按max给shape，避免直接失败）
        y_shape->SetDim(i, std::max<int64_t>(xd, td));
    }
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class L1Loss : public OpDef {
public:
    explicit L1Loss(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("reduction").AttrType(OPTIONAL).String("mean");

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");

    }
};

OP_ADD(L1Loss);
}
