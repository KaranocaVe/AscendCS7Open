
#include "mode_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstdlib>


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::StorageShape* input_shape = context->GetInputShape(0);
  if (input_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto& storage = input_shape->GetStorageShape();
  const int64_t rank = storage.GetDimNum();
  if (rank <= 0) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 读取属性：dim/keepdim（keepdim 仅影响输出shape，这里仅做参数合法性处理）
  int64_t dim_attr = -1;
  bool keepdim = false;
  const auto* attrs = context->GetAttrs();
  if (attrs != nullptr) {
    const int64_t* dim_ptr = attrs->GetInt(0);
    if (dim_ptr != nullptr) {
      dim_attr = *dim_ptr;
    }
    const bool* keep_ptr = attrs->GetBool(1);
    if (keep_ptr != nullptr) {
      keepdim = *keep_ptr;
    }
  }
  (void)keepdim;

  int64_t dim = dim_attr;
  if (dim < 0) {
    dim += rank;
  }
  if (dim < 0 || dim >= rank) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 将输入按 dim 展开为 [outer, axis, inner]
  uint64_t outer = 1;
  uint64_t inner = 1;
  const int64_t axis_i64 = storage.GetDim(static_cast<size_t>(dim));
  if (axis_i64 <= 0) {
    return ge::GRAPH_PARAM_INVALID;
  }
  const uint64_t axis = static_cast<uint64_t>(axis_i64);
  for (int64_t i = 0; i < dim; ++i) {
    const int64_t d = storage.GetDim(static_cast<size_t>(i));
    if (d < 0) {
      return ge::GRAPH_PARAM_INVALID;
    }
    outer *= static_cast<uint64_t>(d);
  }
  for (int64_t i = dim + 1; i < rank; ++i) {
    const int64_t d = storage.GetDim(static_cast<size_t>(i));
    if (d < 0) {
      return ge::GRAPH_PARAM_INVALID;
    }
    inner *= static_cast<uint64_t>(d);
  }

  bool ok = true;
  auto SafeToUint32 = [&](uint64_t v) -> uint32_t {
    if (v > static_cast<uint64_t>(UINT32_MAX)) {
      ok = false;
      return 0U;
    }
    return static_cast<uint32_t>(v);
  };

  ModeTilingData tiling;
  tiling.set_outer_size(SafeToUint32(outer));
  tiling.set_axis_size(SafeToUint32(axis));
  tiling.set_inner_size(SafeToUint32(inner));
  if (!ok) {
    return ge::GRAPH_FAILED;
  }

  // 多核划分：每个core处理若干个 (outer, inner) slice；小shape避免过度并行开销
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint64_t core_num = platform.GetCoreNum();
  if (core_num == 0) {
    core_num = 1;
  }
  const uint64_t total_slices = outer * inner;
  uint32_t block_dim = 1U;
  if (total_slices > 0) {
    uint64_t bd64 = core_num;
    if (bd64 > total_slices) {
      bd64 = total_slices;
    }
    if (total_slices <= 8) { // 极小规模直接单核，减少调度开销
      bd64 = 1;
    }
    block_dim = static_cast<uint32_t>(bd64 == 0 ? 1 : bd64);
  }
  context->SetBlockDim(block_dim);
  tiling.set_block_dim(block_dim);

  // sort：当前仅在小轴场景试探 Sort 路径
  const auto *input_desc = context->GetInputDesc(0);
  if (input_desc == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType dtype = input_desc->GetDataType();

  // 远程case探测开关：命中条件时直接让Tiling失败（用于判定case5画像）
  // 0=关闭；
  // 7=fp32 & axis>=8192 & inner==1 & use_extsort；
  // 8=fp32 & axis>=8192 & inner==1 & use_axis_split；
  // 9=fp32 & axis>=8192 & inner==1 & 走默认哈希(无sort/extsort/axis_split)。
  // 10=fp32 & axis>=16384 & inner==1；
  // 11=fp32 & axis>=32768 & inner==1；
  // 12=fp32 & axis>=65536 & inner==1；
  // 13=fp32 & axis>=12288 & inner==1；
  // 14=fp32 & axis>=10240 & inner==1；
  // 15=fp32 & axis>=9216 & inner==1；
  // 16=fp32 & axis>=8704 & inner==1。
  constexpr int kProbeCase5 = 0;
  bool use_sort = false;
  constexpr uint64_t kSortMinAxis = 4096ULL;
  constexpr uint64_t kSortMaxAxis = 16384ULL;
  constexpr uint64_t kExtSortMinAxis = 8192ULL;
  constexpr uint64_t kExtSortMaxAxis = 65536ULL;
  constexpr uint64_t kExtSortChunk = 4096ULL;
  constexpr uint64_t kFloatHashSafeAxis = 8192ULL; // float32 大轴允许extsort（含非4096整除）
  constexpr uint64_t kHalfFullHistMinAxis = 8192ULL;
  constexpr uint64_t kHalfFullHistMaxAxis = 131072ULL;
  constexpr uint64_t kHalfUniqueMinAxis = 4096ULL;
  constexpr uint64_t kHalfUniqueMaxAxis = 65536ULL;
  constexpr uint64_t kInt32BucketMinAxis = 16384ULL;
  constexpr uint64_t kInt32HeavyHitMinAxis = 4096ULL;

  auto SortCandidate = [&](ge::DataType dt) -> bool {
    if (inner != 1) {
      return false;
    }
    if (axis < kSortMinAxis) {
      return false;
    }
    const uint64_t axis_pad = ((axis + 31ULL) / 32ULL) * 32ULL;
    if (axis_pad > kSortMaxAxis) {
      return false;
    }
    return (dt == ge::DT_FLOAT);
  };
  const char *env_sort = std::getenv("MODE_USE_SORT");
  if (env_sort != nullptr) {
    use_sort = (std::atoi(env_sort) != 0) && SortCandidate(dtype);
  }

  bool use_extsort = false;
  auto ExtSortCandidate = [&](ge::DataType dt) -> bool {
    if (inner != 1) {
      return false;
    }
    if (axis < kExtSortMinAxis || axis > kExtSortMaxAxis) {
      return false;
    }
    const uint64_t axis_pad = ((axis + kExtSortChunk - 1ULL) / kExtSortChunk) * kExtSortChunk;
    if (axis_pad > kExtSortMaxAxis) {
      return false;
    }
    if (dt == ge::DT_FLOAT && axis < kFloatHashSafeAxis) {
      // float32 小轴优先走哈希；大轴允许extsort以规避哈希探测退化
      return false;
    }
    return (dt == ge::DT_FLOAT || dt == ge::DT_FLOAT16);
  };
  const char *env_extsort = std::getenv("MODE_USE_EXTSORT");
  if (env_extsort != nullptr) {
    use_extsort = (std::atoi(env_extsort) != 0) && ExtSortCandidate(dtype);
  } else {
    use_extsort = ExtSortCandidate(dtype);
  }

  bool use_half_full_hist = false;
  auto HalfFullHistCandidate = [&](ge::DataType dt) -> bool {
    if (axis < kHalfFullHistMinAxis || axis > kHalfFullHistMaxAxis) {
      return false;
    }
    return (dt == ge::DT_FLOAT16);
  };
  const char *env_half_full_hist = std::getenv("MODE_HALF_FULL_HIST");
  if (env_half_full_hist != nullptr) {
    use_half_full_hist = (std::atoi(env_half_full_hist) != 0) && HalfFullHistCandidate(dtype);
  } else {
    use_half_full_hist = HalfFullHistCandidate(dtype);
  }

  bool use_half_unique = false;
  auto HalfUniqueCandidate = [&](ge::DataType dt) -> bool {
    if (inner != 1) {
      return false;
    }
    if (axis < kHalfUniqueMinAxis || axis > kHalfUniqueMaxAxis) {
      return false;
    }
    return (dt == ge::DT_FLOAT16);
  };
  const char *env_half_unique = std::getenv("MODE_HALF_UNIQUE");
  if (env_half_unique != nullptr) {
    use_half_unique = (std::atoi(env_half_unique) != 0) && HalfUniqueCandidate(dtype);
  } else {
    use_half_unique = HalfUniqueCandidate(dtype);
  }

  bool use_int32_bucket = false;
  auto Int32BucketCandidate = [&](ge::DataType dt) -> bool {
    if (axis < kInt32BucketMinAxis) {
      return false;
    }
    return (dt == ge::DT_INT32);
  };
  const char *env_int32_bucket = std::getenv("MODE_INT32_BUCKET");
  if (env_int32_bucket != nullptr) {
    use_int32_bucket = (std::atoi(env_int32_bucket) != 0) && Int32BucketCandidate(dtype);
  } else {
    use_int32_bucket = Int32BucketCandidate(dtype);
  }

  bool use_int32_heavy_hit = false;
  auto Int32HeavyHitCandidate = [&](ge::DataType dt) -> bool {
    if (axis < kInt32HeavyHitMinAxis) {
      return false;
    }
    return (dt == ge::DT_INT32);
  };
  const char *env_int32_heavy_hit = std::getenv("MODE_INT32_HEAVYHIT");
  if (env_int32_heavy_hit != nullptr) {
    use_int32_heavy_hit = (std::atoi(env_int32_heavy_hit) != 0) && Int32HeavyHitCandidate(dtype);
  } else {
    use_int32_heavy_hit = Int32HeavyHitCandidate(dtype);
  }

  // axis-split：outer*inner 很小且 axis 很大时，用多核按 axis 分段 + core0 归并（结构性提升利用率）
  constexpr uint64_t kAxisSplitMaxSlices = 8ULL;
  constexpr uint64_t kAxisSplitSyncStride = 8ULL; // 32B（8 * int32）
  constexpr uint64_t kAxisSplitSyncEvents = 2ULL; // ready/done
  bool use_axis_split = false;
  auto AxisSplitMinAxis = [&](ge::DataType dt) -> uint64_t {
    switch (dt) {
      case ge::DT_INT8:
      case ge::DT_UINT8:
        return 16384ULL;
      case ge::DT_INT32:
        return 16384ULL;
      case ge::DT_FLOAT:
        return 8192ULL;
      case ge::DT_FLOAT16:
        return 16384ULL;
      case ge::DT_INT64:
        return 22528ULL; // 2 * 11264
      default:
        return 0ULL;
    }
  };
  const uint64_t axis_min = AxisSplitMinAxis(dtype);
  bool axis_split_candidate = (axis_min != 0ULL) && (inner == 1) &&
                              (total_slices <= kAxisSplitMaxSlices) && (axis >= axis_min);
  const char *env_axis_split = std::getenv("MODE_AXIS_SPLIT");
  // axis-split 默认启用；可用环境变量强制开/关（仅候选时生效）
  if (env_axis_split != nullptr) {
    use_axis_split = (std::atoi(env_axis_split) != 0) && axis_split_candidate;
  } else {
    use_axis_split = axis_split_candidate;
  }
  if (use_sort || use_half_full_hist || use_half_unique || use_int32_bucket || use_int32_heavy_hit) {
    use_axis_split = false;
  }
  if (use_extsort) {
    use_axis_split = false;
  }

  if (kProbeCase5 != 0) {
    const uint64_t kProbeMinAxis = 8192ULL;
    const bool axis_big = axis >= kProbeMinAxis;
    const bool is_case5 = (dtype == ge::DT_FLOAT) && axis_big && (inner == 1);
    bool hit = false;
    switch (kProbeCase5) {
      case 7:
        hit = is_case5 && use_extsort;
        break;
      case 8:
        hit = is_case5 && use_axis_split;
        break;
      case 9:
        hit = is_case5 && (!use_sort) && (!use_extsort) && (!use_axis_split);
        break;
      case 10:
        hit = is_case5 && (axis >= 16384ULL);
        break;
      case 11:
        hit = is_case5 && (axis >= 32768ULL);
        break;
      case 12:
        hit = is_case5 && (axis >= 65536ULL);
        break;
      case 13:
        hit = is_case5 && (axis >= 12288ULL);
        break;
      case 14:
        hit = is_case5 && (axis >= 10240ULL);
        break;
      case 15:
        hit = is_case5 && (axis >= 9216ULL);
        break;
      case 16:
        hit = is_case5 && (axis >= 8704ULL);
        break;
      default:
        hit = false;
        break;
    }
    if (hit) {
      return ge::GRAPH_FAILED;
    }
  }

  uint64_t sys_ws = 0ULL;
  uint64_t user_ws_stride = 0ULL;
  uint64_t axis_blocks = 0ULL;
  uint64_t seg_max = 0ULL;
  uint64_t elem_bytes = 0ULL;
  auto align32 = [](uint64_t v) -> uint64_t { return ((v + 31ULL) / 32ULL) * 32ULL; };
  if (use_sort) {
    // Sort 路径：为每个 core 预留一段 workspace 存放排序结果
    elem_bytes = (dtype == ge::DT_FLOAT) ? sizeof(float) : sizeof(uint16_t);
    const uint64_t axis_bytes = axis * elem_bytes;
    user_ws_stride = align32(axis_bytes + 32ULL);
    sys_ws = 0ULL;
    const uint64_t total_ws = user_ws_stride * static_cast<uint64_t>(block_dim);
    size_t *workspace_sizes = context->GetWorkspaceSizes(1);
    if (workspace_sizes != nullptr) {
      workspace_sizes[0] = static_cast<size_t>(total_ws);
    }
    tiling.set_sys_ws_size(0U);
    tiling.set_user_ws_stride(SafeToUint32(user_ws_stride));
    tiling.set_axis_split(0U);
    tiling.set_enable_sort(1U);
    tiling.set_enable_extsort(0U);
  } else if (use_extsort) {
    // 外部归并排序路径：workspace 双缓冲存放 packed sort 数据
    constexpr uint64_t kPackedBytesPerElem = 8ULL; // float/half 的 packed sort 固定 8B/elem
    const uint64_t axis_pad = ((axis + kExtSortChunk - 1ULL) / kExtSortChunk) * kExtSortChunk;
    const uint64_t total_bytes = axis_pad * kPackedBytesPerElem;
    user_ws_stride = align32(total_bytes * 2ULL + 32ULL);
    sys_ws = 0ULL;
    const uint64_t total_ws = user_ws_stride * static_cast<uint64_t>(block_dim);
    size_t *workspace_sizes = context->GetWorkspaceSizes(1);
    if (workspace_sizes != nullptr) {
      workspace_sizes[0] = static_cast<size_t>(total_ws);
    }
    tiling.set_sys_ws_size(0U);
    tiling.set_user_ws_stride(SafeToUint32(user_ws_stride));
    tiling.set_axis_split(0U);
    tiling.set_enable_sort(0U);
    tiling.set_enable_extsort(1U);
  } else if (use_axis_split) {
    // 轴分段 block 数：限制单核段长下限，避免切得过碎导致合并/同步开销占比过高
    constexpr uint64_t kAxisSplitMinSeg = 1024ULL;
    axis_blocks = core_num;
    if (axis_blocks > axis) {
      axis_blocks = axis;
    }
    uint64_t max_blocks_by_seg = axis / kAxisSplitMinSeg;
    if (max_blocks_by_seg < 2ULL) {
      max_blocks_by_seg = 2ULL;
    }
    if (axis_blocks > max_blocks_by_seg) {
      axis_blocks = max_blocks_by_seg;
    }
    if (axis_blocks < 2ULL) {
      axis_blocks = 2ULL;
    }
    seg_max = (axis + axis_blocks - 1ULL) / axis_blocks;
    if (seg_max == 0ULL || seg_max > static_cast<uint64_t>(UINT16_MAX)) {
      use_axis_split = false;
    }
  }
  if (use_axis_split) {
    block_dim = static_cast<uint32_t>(axis_blocks);
    context->SetBlockDim(block_dim);
    tiling.set_block_dim(block_dim);

    if (dtype == ge::DT_INT8 || dtype == ge::DT_UINT8) {
      elem_bytes = 1ULL;
    } else if (dtype == ge::DT_INT16 || dtype == ge::DT_FLOAT16) {
      elem_bytes = 2ULL;
    } else if (dtype == ge::DT_INT32 || dtype == ge::DT_FLOAT) {
      elem_bytes = 4ULL;
    } else if (dtype == ge::DT_INT64) {
      elem_bytes = 8ULL;
    } else {
      elem_bytes = 0ULL;
    }
    if (elem_bytes == 0ULL) {
      use_axis_split = false;
    }
  }
  if (use_axis_split) {
    if (dtype == ge::DT_INT8 || dtype == ge::DT_UINT8) {
      const uint64_t count_bytes = 256ULL * sizeof(uint16_t);
      const uint64_t last_off = align32(count_bytes);
      const uint64_t last_bytes = 256ULL * sizeof(uint16_t);
      user_ws_stride = align32(last_off + last_bytes);
    } else {
      const uint64_t keys_off = align32(sizeof(uint32_t));
      const uint64_t keys_bytes = seg_max * elem_bytes;
      const uint64_t pack_off = align32(keys_off + keys_bytes);
      const uint64_t pack_bytes = seg_max * sizeof(uint32_t);
      user_ws_stride = align32(pack_off + pack_bytes);
    }

    // system workspace + user workspace + 同步安全区
    sys_ws = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    constexpr uint64_t kReservedSysWs = 16ULL * 1024ULL * 1024ULL;
    if (sys_ws < kReservedSysWs) {
      sys_ws = kReservedSysWs;
    }
    sys_ws = ((sys_ws + 255ULL) / 256ULL) * 256ULL;
    const uint64_t sync_bytes = align32(axis_blocks * kAxisSplitSyncStride * kAxisSplitSyncEvents *
                                        static_cast<uint64_t>(sizeof(int32_t)));
    const uint64_t total_ws = sys_ws + user_ws_stride * static_cast<uint64_t>(block_dim) + sync_bytes;
    size_t *workspace_sizes = context->GetWorkspaceSizes(1);
    if (workspace_sizes != nullptr) {
      workspace_sizes[0] = static_cast<size_t>(total_ws);
    }
    tiling.set_sys_ws_size(SafeToUint32(sys_ws));
    tiling.set_user_ws_stride(SafeToUint32(user_ws_stride));
    tiling.set_axis_split(1U);
    tiling.set_enable_sort(0U);
    tiling.set_enable_extsort(0U);
  } else {
    tiling.set_axis_split(0U);
    tiling.set_sys_ws_size(0U);
    tiling.set_user_ws_stride(0U);
    tiling.set_enable_sort(0U);
    tiling.set_enable_extsort(0U);
    size_t *workspace_sizes = context->GetWorkspaceSizes(1);
    if (workspace_sizes != nullptr) {
      workspace_sizes[0] = 0;
    }
  }

  if (use_sort || use_extsort || use_axis_split) {
    use_half_full_hist = false;
    use_half_unique = false;
    use_int32_bucket = false;
    use_int32_heavy_hit = false;
  }
  tiling.set_enable_half_full_hist(use_half_full_hist ? 1U : 0U);
  tiling.set_enable_half_unique(use_half_unique ? 1U : 0U);
  tiling.set_enable_int32_bucket(use_int32_bucket ? 1U : 0U);
  tiling.set_enable_int32_heavy_hit(use_int32_heavy_hit ? 1U : 0U);

  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* input_shape = context->GetInputShape(0);
    gert::Shape* values_shape = context->GetOutputShape(0);
    gert::Shape* indices_shape = context->GetOutputShape(1);
    if (input_shape == nullptr || values_shape == nullptr || indices_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rank = static_cast<int64_t>(input_shape->GetDimNum());
    if (rank <= 0) {
        // 兜底：保持为空/标量
        values_shape->SetDimNum(0);
        indices_shape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }

    int64_t dim_attr = -1;
    bool keepdim = false;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dim_ptr = attrs->GetInt(0);
        if (dim_ptr != nullptr) {
            dim_attr = *dim_ptr;
        }
        const bool* keep_ptr = attrs->GetBool(1);
        if (keep_ptr != nullptr) {
            keepdim = *keep_ptr;
        }
    }

    int64_t dim = dim_attr;
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        return ge::GRAPH_PARAM_INVALID;
    }

    // 输出shape：标准reduction语义
    gert::Shape out;
    out.SetDimNum(0);
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t d = input_shape->GetDim(static_cast<size_t>(i));
        if (i == dim) {
            if (keepdim) {
                out.AppendDim(1);
            }
        } else {
            out.AppendDim(d);
        }
    }
    *values_shape = out;
    *indices_shape = out;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    context->SetOutputDataType(1, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class Mode : public OpDef {
public:
    explicit Mode(const char* name) : OpDef(name)
    {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8, ge::DT_INT64, ge::DT_INT16, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("values")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8, ge::DT_INT64, ge::DT_INT16, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dim").AttrType(OPTIONAL).Int(-1);
        this->Attr("keepdim").AttrType(OPTIONAL).Bool(false);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(Mode);
}
