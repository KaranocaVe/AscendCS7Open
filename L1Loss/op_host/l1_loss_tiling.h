
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(L1LossTilingData)
  // reduction: 1=mean, 2=sum, 3=none
  TILING_DATA_FIELD_DEF(int, mode);
  // 广播后的输出元素个数（reduction=mean/sum 时用于求平均分母）
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);
  // totalLength 的 bf16 表示（仅在DT_BF16的mean路径使用，避免aicore侧bf16<->float强转）
  TILING_DATA_FIELD_DEF(uint16_t, totalLengthBf16Bits);
  // tiling 信息（单核：按tile顺序处理）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);
  TILING_DATA_FIELD_DEF(uint32_t, tileDataNum);
  TILING_DATA_FIELD_DEF(uint32_t, tailDataNum);

  // 输入元素个数（用于快速判断是否需要广播/标量广播）
  TILING_DATA_FIELD_DEF(uint32_t, xLength);
  TILING_DATA_FIELD_DEF(uint32_t, targetLength);

  // 广播维度信息（右对齐，长度为numDims；其余填1）
  TILING_DATA_FIELD_DEF(int64_t, numDims);
  TILING_DATA_FIELD_DEF_ARR(int64_t, 64, xShape);
  TILING_DATA_FIELD_DEF_ARR(int64_t, 64, targetShape);
  TILING_DATA_FIELD_DEF_ARR(int64_t, 64, outShape);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(L1Loss, L1LossTilingData)
}
