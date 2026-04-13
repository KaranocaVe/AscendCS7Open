
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SegmentReduceTilingData)
  // data 形状信息（当前按赛题主要覆盖 1D/2D；更高维可在后续扩展）
  TILING_DATA_FIELD_DEF(uint32_t, data_rank);
  TILING_DATA_FIELD_DEF(uint32_t, dim0);
  TILING_DATA_FIELD_DEF(uint32_t, dim1);

  // 归约相关参数
  TILING_DATA_FIELD_DEF(int32_t, axis);
  TILING_DATA_FIELD_DEF(uint32_t, reduce_type);
  // unsafe = 1 时允许采用更激进的性能策略（可能影响数值一致性）
  TILING_DATA_FIELD_DEF(uint32_t, unsafe);
  TILING_DATA_FIELD_DEF(uint32_t, segment_count);
  TILING_DATA_FIELD_DEF(uint32_t, use_offsets);
  // lengths/offsets/indices 的dtype：0=int32, 1=int64（kernel侧按该字段读取，避免错读导致WA/越界）
  TILING_DATA_FIELD_DEF(uint32_t, index_dtype);

  // 展平后的三段信息：outer/axis/inner，便于 kernel 直接使用
  TILING_DATA_FIELD_DEF(uint32_t, outer_size);
  TILING_DATA_FIELD_DEF(uint32_t, axis_size);
  TILING_DATA_FIELD_DEF(uint32_t, inner_size);

  // axis==0 时用于列方向切分的 tile（按元素数）
  TILING_DATA_FIELD_DEF(uint32_t, tile_cols);
  // axis==0 行批量搬运：每次搬入的行数（由 tiling 动态决定）
  TILING_DATA_FIELD_DEF(uint32_t, axis0_rowtile_rows);
  // axis==1 行批量搬运：每次搬入的行数（由 tiling 动态决定）
  TILING_DATA_FIELD_DEF(uint32_t, axis1_rowtile_rows);
  // sys workspace 大小（字节），用于 user workspace 偏移
  TILING_DATA_FIELD_DEF(uint32_t, sys_ws_size);
  // axis==1 轴向并行：是否启用 workspace 归约（用于非 cache line 对齐 K）
  TILING_DATA_FIELD_DEF(uint32_t, axis1_parallel_workspace);
  // axis==0 segment×cacheline 分块：是否启用 workspace 两阶段写回
  TILING_DATA_FIELD_DEF(uint32_t, axis0_seg_cacheline);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SegmentReduce, SegmentReduceTilingData)
}
