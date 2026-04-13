
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SegmentReduceGradTilingData)
  // data 形状信息（赛题主要覆盖 1D/2D）
  TILING_DATA_FIELD_DEF(uint32_t, data_rank);
  TILING_DATA_FIELD_DEF(uint32_t, dim0);
  TILING_DATA_FIELD_DEF(uint32_t, dim1);

  // 归约相关参数
  TILING_DATA_FIELD_DEF(int32_t, axis);
  TILING_DATA_FIELD_DEF(uint32_t, reduce_type);
  TILING_DATA_FIELD_DEF(uint32_t, segment_count);
  TILING_DATA_FIELD_DEF(uint32_t, use_offsets);

  // 输出 grad_output 以 dim1 为连续维度进行分块
  TILING_DATA_FIELD_DEF(uint32_t, tile_cols);

  // data 总元素数（用于快速判空）
  TILING_DATA_FIELD_DEF(uint32_t, total_elems);

  // host 侧设置的 block_dim（用于 device 侧在 subblockdim>1 时还原真实参与计算的物理 block 数与 block_idx，
  // 避免 GetBlockNum/GetBlockIdx 在不同运行时编码方式下造成重复分工/写回冲突）。
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);

  // system workspace 大小（字节）：kernel 侧用 workspace + sys_ws_size 计算 user workspace 起始地址，
  // 避免 GetUserWorkspace 在不同版本/平台上的偏移差异导致落入 system workspace 或越界。
  // 注意：tiling 字段优先使用 32-bit（跨平台/工具链更稳）；本赛题下 sys_ws 预留量远小于 4GB。
  TILING_DATA_FIELD_DEF(uint32_t, sys_ws_size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SegmentReduceGrad, SegmentReduceGradTilingData)
}
