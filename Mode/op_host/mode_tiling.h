
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ModeTilingData)
  // 将输入按 dim 展开为 [outer, axis, inner]，kernel 每次处理一个 (outer, inner) slice
  TILING_DATA_FIELD_DEF(uint32_t, outer_size);
  TILING_DATA_FIELD_DEF(uint32_t, axis_size);
  TILING_DATA_FIELD_DEF(uint32_t, inner_size);
  // host 侧设置的 blockDim（部分场景下 kernel 内 GetBlockNum 可能获取异常，这里显式透传用于分核）
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  // system workspace 大小（用于 device 侧计算 user workspace 起点）
  TILING_DATA_FIELD_DEF(uint32_t, sys_ws_size);
  // user workspace 每个 core 的步长（字节）；为 0 表示不使用 workspace
  TILING_DATA_FIELD_DEF(uint32_t, user_ws_stride);
  // axis 分段多核模式开关（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, axis_split);
  // 是否启用 Sort 路径（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_sort);
  // 是否启用外部归并排序路径（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_extsort);
  // 是否启用 float16 全值域直方图（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_half_full_hist);
  // 是否启用 float16 全值域“唯一值快速路径”（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_half_unique);
  // 是否启用 int32 分桶路径（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_int32_bucket);
  // 是否启用 int32 强热点路径（1=开启）
  TILING_DATA_FIELD_DEF(uint32_t, enable_int32_heavy_hit);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Mode, ModeTilingData)
}
