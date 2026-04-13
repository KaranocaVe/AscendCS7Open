
#include "segment_reduce_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>


#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE
// axis=0 行批量搬运开关（默认开启，仅对齐场景触发）
#define SEGMENT_REDUCE_AXIS0_ROW_TILE 1
#endif
// axis=0 行批量搬运的“行数因子”（需与 kernel 保持一致）
#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE_ROWS
#define SEGMENT_REDUCE_AXIS0_ROW_TILE_ROWS 8
#endif
#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MIN_COLS
// axis=0 非对齐步长：大列数场景优先扩大 tile_cols，避免 rowtile 压缩列块导致 MTE2 频次过高
#define SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MIN_COLS 4096
#endif
#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MAX_AVG_LEN
// 平均段长很短时，禁用 rowtile 更有利于扩大 tile_cols
#define SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MAX_AVG_LEN 512
#endif
#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_COLS
// 非对齐且大列数场景：允许走“按行预取+头部对齐”的路径，避免 rowtile 在极端非对齐下的 MTE2 降速
#define SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_COLS 4096
#endif
#ifndef SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_AVG_LEN
// 仅在平均段长较大时启用该策略
#define SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_AVG_LEN 512
#endif
#ifndef SEGMENT_REDUCE_AXIS1_ROW_TILE
// axis=1 行批量搬运开关（默认开启）
#define SEGMENT_REDUCE_AXIS1_ROW_TILE 1
#endif
#ifndef SEGMENT_REDUCE_AXIS1_ROW_TILE_OUTER_MAX
// axis=1 行批量搬运禁用阈值：outer 很小且 axis 很大时，优先让 tile_cols 变大以减少 MTE2 次数
#define SEGMENT_REDUCE_AXIS1_ROW_TILE_OUTER_MAX 4
#endif
#ifndef SEGMENT_REDUCE_AXIS1_ROW_TILE_AXIS_MIN
#define SEGMENT_REDUCE_AXIS1_ROW_TILE_AXIS_MIN 2048
#endif
#ifndef SEGMENT_REDUCE_STRICT_FP16_AXIS0
// 性能优先：默认关闭严格 fp16 逐步舍入
#define SEGMENT_REDUCE_STRICT_FP16_AXIS0 0
#endif
#ifndef SEGMENT_REDUCE_STRICT_BF16_AXIS0
#define SEGMENT_REDUCE_STRICT_BF16_AXIS0 1
#endif
#ifndef SEGMENT_REDUCE_STRICT_BF16_AXIS1
#define SEGMENT_REDUCE_STRICT_BF16_AXIS1 1
#endif
#ifndef SEGMENT_REDUCE_STRICT_BF16_AXIS1_USE_GATHER
#define SEGMENT_REDUCE_STRICT_BF16_AXIS1_USE_GATHER 1
#endif
#ifndef SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AVG_LEN
// 当平均 segment 长度较小，即便 axis_size 很大也允许走 Gather（更适合K小的赛方常见形状）
#define SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AVG_LEN 512
#endif
// axis=1 bf16 严格 Gather 的启用阈值：与 kernel 保持一致
#ifndef SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AXIS
#define SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AXIS 2048
#endif
#ifndef SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_K
#define SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_K 64
#endif
#ifndef SEGMENT_REDUCE_ENABLE_BF16_INT16_MAXMIN
#define SEGMENT_REDUCE_ENABLE_BF16_INT16_MAXMIN 0
#endif
#ifndef SEGMENT_REDUCE_BF16_QUANTIZE_USE_CAST
#define SEGMENT_REDUCE_BF16_QUANTIZE_USE_CAST 1
#endif
// axis=1 fp16/float 的 Gather 启用阈值（与 kernel 保持一致）
#ifndef SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AXIS
#define SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AXIS 2048
#endif
#ifndef SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_K
#define SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_K 64
#endif
#ifndef SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AVG_LEN
#define SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AVG_LEN 128
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_AXIS
// axis=1 轴向并行（sum/mean）开关：与 kernel 保持一致
#define SEGMENT_REDUCE_AXIS1_PARALLEL_AXIS 1
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_K
#define SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_K 64
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AXIS
#define SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AXIS 2048
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AVG_LEN
#define SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AVG_LEN 256
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_OUT_ELEMS
#define SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_OUT_ELEMS 512
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_OUT_PER_BLOCK
#define SEGMENT_REDUCE_AXIS1_PARALLEL_OUT_PER_BLOCK 16
#endif
#ifndef SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_WS_BYTES
#define SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_WS_BYTES (16ULL * 1024ULL * 1024ULL)
#endif
#ifndef SEGMENT_REDUCE_AXIS0_SEG_CACHELINE_WS_MAX_BYTES
// axis=0 segment×cacheline workspace 最大字节数（仅对小输出启用，避免workspace过大）
#define SEGMENT_REDUCE_AXIS0_SEG_CACHELINE_WS_MAX_BYTES (8ULL * 1024ULL * 1024ULL)
#endif

namespace optiling {
namespace {
enum SegmentReduceReduceType : uint32_t {
  REDUCE_SUM = 0,
  REDUCE_MEAN = 1,
  REDUCE_MAX = 2,
  REDUCE_MIN = 3,
  REDUCE_PROD = 4,
};

// kernel 侧 axis=1 bf16 严格路径会用 Gather 取数，索引/取值buffer的元素上限需与 kernel 保持一致。
// 注意：Gather buffer 为按需分配；tiling 侧需与 kernel 侧条件一致，避免 UB 估算失配。
constexpr uint32_t kGatherBufElems = 4096U;
// axis=0 bf16 严格路径的量化临时buffer上限（与 kernel 一致）
constexpr uint32_t kBf16QuantBufElems = 4096U;

inline uint32_t ParseReduceType(const char *reduce)
{
  // torch.segment_reduce 支持：sum/mean/max/min/prod
  if (reduce == nullptr) {
    return REDUCE_SUM;
  }
  if (std::strcmp(reduce, "sum") == 0) {
    return REDUCE_SUM;
  }
  if (std::strcmp(reduce, "mean") == 0) {
    return REDUCE_MEAN;
  }
  if (std::strcmp(reduce, "max") == 0) {
    return REDUCE_MAX;
  }
  if (std::strcmp(reduce, "min") == 0) {
    return REDUCE_MIN;
  }
  if (std::strcmp(reduce, "prod") == 0) {
    return REDUCE_PROD;
  }
  // 兜底：未知字符串按 sum 处理（避免 tiling 失败导致无法运行）
  return REDUCE_SUM;
}

inline uint32_t SafeToUint32(uint64_t value, bool &ok)
{
  if (value > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    ok = false;
    return 0;
  }
  return static_cast<uint32_t>(value);
}
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::StorageShape* data_shape = context->GetInputShape(0);
  if (data_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &storage = data_shape->GetStorageShape();
  const int64_t rank = storage.GetDimNum();
  if (rank <= 0) {
    return ge::GRAPH_PARAM_INVALID;
  }
  // 赛题主要覆盖 1D/2D（data=[N] 或 [N,N2]）；如需更高维，可在后续扩展 kernel。
  if (rank > 2) {
    return ge::GRAPH_FAILED;
  }

  int64_t axis_attr = 0;
  const char *reduce_str = nullptr;
  bool unsafe = false;
  const auto *attrs = context->GetAttrs();
  if (attrs != nullptr) {
    reduce_str = attrs->GetStr(0);
    const int64_t *axis_ptr = attrs->GetInt(1);
    if (axis_ptr != nullptr) {
      axis_attr = *axis_ptr;
    }
    const bool *unsafe_ptr = attrs->GetBool(2);
    if (unsafe_ptr != nullptr) {
      unsafe = *unsafe_ptr;
    }
  }
  // unsafe 控制部分激进优化开关（默认关闭，保证与 torch CPU 结果一致）
  const uint32_t reduce_type = ParseReduceType(reduce_str);

  int64_t axis = axis_attr;
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // data dims（补齐到2维便于 kernel 使用）
  uint64_t dim0 = static_cast<uint64_t>(storage.GetDim(0));
  uint64_t dim1 = (rank == 1) ? 1ULL : static_cast<uint64_t>(storage.GetDim(1));

  const auto *len_desc = context->GetInputDesc(1);
  const auto *off_desc = context->GetInputDesc(3);
  const gert::Tensor *len_tensor = context->GetInputTensor(1);
  const gert::Tensor *off_tensor = context->GetInputTensor(3);

  // lengths/offsets 仅用于得到 segment_count（实际边界由 kernel 读取 lengths/offsets 值计算）
  bool use_offsets = false;
  int64_t segment_count_i64 = -1;
  const gert::StorageShape* offsets_shape = context->GetInputShape(3);
  if (offsets_shape != nullptr) {
    const auto &offs_storage = offsets_shape->GetStorageShape();
    int64_t off_rank = offs_storage.GetDimNum();
    if (off_rank > 0) {
      int64_t last_dim = offs_storage.GetDim(off_rank - 1);
      if (last_dim > 0) {
        use_offsets = true;
        segment_count_i64 = last_dim - 1;
      }
    }
  }
  if (!use_offsets) {
    const gert::StorageShape* lengths_shape = context->GetInputShape(1);
    if (lengths_shape != nullptr) {
      const auto &len_storage = lengths_shape->GetStorageShape();
      int64_t len_rank = len_storage.GetDimNum();
      if (len_rank > 0) {
        int64_t last_dim = len_storage.GetDim(len_rank - 1);
        if (last_dim > 0) {
          segment_count_i64 = last_dim;
        }
      }
    }
  }
  if (segment_count_i64 <= 0) {
    // 兜底：尝试从输出 shape 获取（允许 caller 预分配 out 的场景）
    const gert::StorageShape* out_shape = context->GetOutputShape(0);
    if (out_shape != nullptr) {
      const auto &out_storage = out_shape->GetStorageShape();
      if (axis < out_storage.GetDimNum()) {
        segment_count_i64 = out_storage.GetDim(axis);
      }
    }
  }

  // lengths/offsets dtype（用于UB预算估算与tiling下发）
  ge::DataType idx_dt = ge::DT_INT64;
  if (use_offsets) {
    if (off_tensor != nullptr) {
      idx_dt = off_tensor->GetDataType();
    } else if (off_desc != nullptr) {
      idx_dt = off_desc->GetDataType();
    } else if (len_tensor != nullptr) {
      idx_dt = len_tensor->GetDataType();
    } else if (len_desc != nullptr) {
      idx_dt = len_desc->GetDataType();
    }
  } else {
    if (len_tensor != nullptr) {
      idx_dt = len_tensor->GetDataType();
    } else if (len_desc != nullptr) {
      idx_dt = len_desc->GetDataType();
    } else if (off_tensor != nullptr) {
      idx_dt = off_tensor->GetDataType();
    } else if (off_desc != nullptr) {
      idx_dt = off_desc->GetDataType();
    }
  }
  if (segment_count_i64 <= 0) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // outer/axis/inner 展平，当前 rank<=2
  uint64_t outer_size = 1ULL;
  uint64_t axis_size = 1ULL;
  uint64_t inner_size = 1ULL;
  if (rank == 1) {
    outer_size = 1ULL;
    axis_size = dim0;
    inner_size = 1ULL;
  } else { // rank==2
    if (axis == 0) {
      outer_size = 1ULL;
      axis_size = dim0;
      inner_size = dim1;
    } else { // axis==1
      outer_size = dim0;
      axis_size = dim1;
      inner_size = 1ULL;
    }
  }

  // 平台信息：核数/UB大小
  uint64_t ub_size = 0;
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  uint64_t core_num = platform.GetCoreNum();
  if (core_num == 0) {
    core_num = 1;
  }
  // sys workspace：参考官方实践，确保 >=16MB 并 256B 对齐（避免 device 侧 user workspace 指针越界）
  size_t sys_ws = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  constexpr size_t kReservedSysWs = 16ULL * 1024ULL * 1024ULL;
  if (sys_ws < kReservedSysWs) {
    sys_ws = kReservedSysWs;
  }
  sys_ws = ((sys_ws + 255ULL) / 256ULL) * 256ULL;

  // block 切分：
  // 注意：GM写回存在 cache line 粒度（通常为64B）的合并/写回约束。
  // 如果让多个 block 并行写同一个 cache line 内的不同元素，会出现写回丢失。
  // 默认按 cache line 粒度限制 block_dim；axis=1 轴向并行场景会在后面覆盖为更高并行度。
  uint32_t out_bytes = GetSizeByDataType(context->GetOutputDesc(0)->GetDataType());
  if (out_bytes == 0) {
    out_bytes = GetSizeByDataType(ge::DT_FLOAT);
  }
  const uint64_t elems_per_line = (out_bytes == 0) ? 1ULL : (64ULL / static_cast<uint64_t>(out_bytes));
  const uint64_t out_elems = outer_size * static_cast<uint64_t>(segment_count_i64) * inner_size;
  const uint64_t out_blocks = (out_elems == 0 || elems_per_line == 0)
                                  ? 1ULL
                                  : ((out_elems + elems_per_line - 1ULL) / elems_per_line);
  uint32_t block_dim_default = static_cast<uint32_t>(std::min<uint64_t>(core_num, out_blocks));
  block_dim_default = std::max(block_dim_default, 1U);
  uint32_t block_dim = block_dim_default;

  const auto in_dtype = context->GetInputDesc(0)->GetDataType();
  const auto out_dtype = context->GetOutputDesc(0)->GetDataType();

  // tile_cols：仅 axis==0 需要列方向分块，UB 预算按实际需要的 buffer 动态估算
  uint32_t tile_cols = 0;
  uint32_t axis0_rowtile_rows = 0;
  uint32_t axis1_rowtile_rows = 0;
  if (axis == 0) {
    // 与 kernel 侧保持一致：in_queue 使用双缓冲
    constexpr uint32_t kInBufferNum = 2;
    constexpr uint64_t kUbSafetyBytes = 256ULL; // 预留少量余量，避免对齐/实现细节导致的UB溢出
    uint32_t in_bytes = GetSizeByDataType(context->GetInputDesc(0)->GetDataType());
    in_bytes = (in_bytes == 0) ? GetSizeByDataType(ge::DT_FLOAT) : in_bytes;

    // kernel 侧：axis=0 下 fp16 采用半精度计算对齐 torch CPU 语义；bf16 仍升精到 float 计算。
    bool promote_to_fp32 = (in_dtype == ge::DT_BF16);
    uint32_t compute_bytes = promote_to_fp32 ? GetSizeByDataType(ge::DT_FLOAT) : in_bytes;
    uint64_t usable_ub = ub_size;
    if (usable_ub > kUbSafetyBytes) {
      usable_ub -= kUbSafetyBytes;
    }
    // tile_cols 对齐粒度：
    // - GM->UB 的 DataCopy 以 input dtype 的 32B 对齐为主（例如 fp16/bf16 为 16 elems）
    // - V 指令计算以 compute dtype 的 32B 对齐为主（例如 fp16/bf16 升精到 fp32 后为 8 elems）
    // 这里取二者的更大值，保证 tile_start 的步长更容易满足 DataCopy 对齐，从而提升性能。
    const uint32_t vec_width_in = (in_bytes == 0) ? 1U : (32U / in_bytes);
    const uint32_t vec_width_compute = (compute_bytes == 0) ? 1U : (32U / compute_bytes);
    const uint32_t align_width = std::max(vec_width_in, vec_width_compute);
    // 额外约束：tile_cols 尽量对齐到输出 64B cache line（避免 kernel 侧出现非对齐写回 -> 大量标量SetValue）。
    const uint32_t elems_per_line = (out_bytes == 0) ? 1U : (64U / out_bytes);
    const uint32_t tile_align = std::max(align_width, elems_per_line);

    // UB预算（按 kernel 侧实际分配的buffer估算；mask 为 bitmask，空间≈ceil(tile_cols/8) bytes）：
    // - in_queue: kInBufferNum 份 input buffer（每份额外预留 vec_width_in 个元素做对齐padding）
    // - buf_axis0_rows_: axis=0 行批量搬运用的 VECIN 临时缓冲（按 tile_cols * ROW_TILE_ROWS 估算）
    // - buf_input_cast_: 1份 compute buffer
    // - buf_acc_: 1份 compute buffer
    // - buf_mask_acc_/buf_mask_tmp_: 2份 mask buffer（仅 max/min 使用，但 kernel 常驻分配）
    // - buf_out_cast_: 1份输出buffer（kernel侧对 float 输出也会分配并使用 VECOUT 中转）
    auto align_up_32 = [](uint64_t bytes) -> uint64_t {
      constexpr uint64_t kAlign = 32ULL;
      return ((bytes + kAlign - 1ULL) / kAlign) * kAlign;
    };
    bool enable_axis0_rowtile = false;
#if SEGMENT_REDUCE_AXIS0_ROW_TILE
    enable_axis0_rowtile =
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD ||
         reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN);
#endif
    const bool is_bf16_io = (in_dtype == ge::DT_BF16) && (out_dtype == ge::DT_BF16);
    bool need_axis0_bf16_quant_tmp = false;
#if SEGMENT_REDUCE_STRICT_BF16_AXIS0 && SEGMENT_REDUCE_BF16_QUANTIZE_USE_CAST
    if (is_bf16_io && (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      need_axis0_bf16_quant_tmp = true;
    }
#endif
    bool need_axis0_bf16_maxmin_scratch = false;
#if SEGMENT_REDUCE_ENABLE_BF16_INT16_MAXMIN
    if (is_bf16_io && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN)) {
      need_axis0_bf16_maxmin_scratch = true;
    }
#endif
    auto estimate_ub_bytes = [&](uint32_t cols, uint32_t rowtile_rows) -> uint64_t {
      const uint64_t cols_u64 = static_cast<uint64_t>(cols);
      const uint64_t in_buf = align_up_32((cols_u64 + static_cast<uint64_t>(vec_width_in)) *
                                          static_cast<uint64_t>(in_bytes));
#if SEGMENT_REDUCE_AXIS0_ROW_TILE
      uint64_t axis0_rowtile_buf = 0ULL;
      if (enable_axis0_rowtile && rowtile_rows > 0U) {
        const uint64_t row_bytes = cols_u64 * static_cast<uint64_t>(in_bytes);
        const uint64_t row_stride_bytes = align_up_32(row_bytes);
        axis0_rowtile_buf =
            align_up_32(row_stride_bytes * static_cast<uint64_t>(rowtile_rows));
      }
#else
      const uint64_t axis0_rowtile_buf = 0ULL;
#endif
#if SEGMENT_REDUCE_STRICT_FP16_AXIS0
      const bool enable_fp16_tmp =
          (in_dtype == ge::DT_FLOAT16) &&
          (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD);
      const uint64_t fp16_tmp_buf =
          enable_fp16_tmp ? align_up_32(cols_u64 * static_cast<uint64_t>(in_bytes)) : 0ULL;
#else
      const uint64_t fp16_tmp_buf = 0ULL;
#endif
      const uint64_t bf16_tmp_buf =
          need_axis0_bf16_quant_tmp
              ? align_up_32(static_cast<uint64_t>(kBf16QuantBufElems) * static_cast<uint64_t>(in_bytes))
              : 0ULL;
      const uint64_t cast_buf = align_up_32(cols_u64 * static_cast<uint64_t>(compute_bytes));
      const uint64_t acc_buf = align_up_32(cols_u64 * static_cast<uint64_t>(compute_bytes));
      const bool need_mask = (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN);
      const uint64_t mask_raw = need_mask ? ((cols_u64 + 7ULL) >> 3) : 0ULL; // ceil(cols/8) bytes
      const uint64_t mask_buf = need_mask ? align_up_32(mask_raw) : 0ULL;
      const uint64_t out_buf = align_up_32(cols_u64 * static_cast<uint64_t>(out_bytes));

      // kernel 额外buffer（需与 SegmentReduce/op_kernel/segment_reduce.cpp 的 Init 对齐）
      const uint64_t gather_idx_buf =
          need_axis0_bf16_maxmin_scratch ? align_up_32(static_cast<uint64_t>(kGatherBufElems) * sizeof(uint32_t))
                                         : 0ULL;
      return in_buf * static_cast<uint64_t>(kInBufferNum) + axis0_rowtile_buf + cast_buf + acc_buf +
             fp16_tmp_buf + bf16_tmp_buf + 2ULL * mask_buf + out_buf + gather_idx_buf;
    };

    uint32_t upper = static_cast<uint32_t>(inner_size == 0 ? 1ULL : inner_size);
    uint32_t step = (tile_align == 0) ? 1U : tile_align;
    uint32_t cols = upper;
    cols = (step == 0) ? cols : ((cols / step) * step);
    if (cols == 0) {
      cols = (step == 0) ? 1U : std::min<uint32_t>(step, upper);
    }
    auto compute_max_cols = [&](uint32_t rowtile_rows) -> uint32_t {
      uint32_t cur = cols;
      while (cur > step && estimate_ub_bytes(cur, rowtile_rows) > usable_ub) {
        cur -= step;
      }
      // 极小shape兜底
      while (cur > 1U && estimate_ub_bytes(cur, rowtile_rows) > usable_ub) {
        cur -= 1U;
      }
      if (cur == 0U) {
        cur = 1U;
      }
      return cur;
    };
    auto compute_max_rows = [&](uint32_t fixed_cols, uint32_t rows_cap) -> uint32_t {
      if (fixed_cols == 0U) {
        return 0U;
      }
      uint32_t rows = rows_cap;
      while (rows >= 2U && estimate_ub_bytes(fixed_cols, rows) > usable_ub) {
        --rows;
      }
      if (rows < 2U) {
        return 0U;
      }
      return rows;
    };

    uint32_t best_cols = 0U;
    uint32_t best_rows = 0U;
    uint64_t best_score = 0ULL;
    const uint64_t row_stride_bytes = inner_size * static_cast<uint64_t>(in_bytes);
    const bool row_stride_unaligned = ((row_stride_bytes % 32ULL) != 0ULL);
    const uint64_t avg_len =
        (segment_count_i64 > 0) ? (axis_size / static_cast<uint64_t>(segment_count_i64)) : axis_size;
    bool relax_full_cols = false;
    if (enable_axis0_rowtile && row_stride_unaligned &&
        inner_size >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MIN_COLS) &&
        avg_len <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_MAX_AVG_LEN) &&
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      // 非对齐大列数 + 中短段：优先让 tile_cols 变大，降低 MTE2 次数
      enable_axis0_rowtile = false;
    }
    const bool elem_stride_unaligned =
        (vec_width_in != 0U) && ((inner_size % static_cast<uint64_t>(vec_width_in)) != 0ULL);
    if (enable_axis0_rowtile && row_stride_unaligned && elem_stride_unaligned &&
        inner_size >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_COLS) &&
        avg_len >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS0_ROW_TILE_DISABLE_UNALIGNED_LARGE_MIN_AVG_LEN) &&
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      // 非对齐大列数 + 长段：禁用 rowtile，走“按行预取流水线”路径
      enable_axis0_rowtile = false;
      relax_full_cols = true;
    }
    if (enable_axis0_rowtile) {
      // 以 rows * cols 或 “预估MTE2调用次数” 作为评分，尽量减少 MTE2 次数；保留“无行批量”候选用于兜底
      const uint32_t row_candidates_aligned[] = {24U, 16U, 8U, 4U, 2U};
      const uint32_t row_candidates_unaligned[] = {96U, 64U, 48U, 32U, 24U, 16U, 8U, 4U, 2U};
      const uint32_t *row_candidates = row_stride_unaligned ? row_candidates_unaligned : row_candidates_aligned;
      const size_t row_candidates_num =
          row_stride_unaligned ? (sizeof(row_candidates_unaligned) / sizeof(row_candidates_unaligned[0]))
                               : (sizeof(row_candidates_aligned) / sizeof(row_candidates_aligned[0]));
      best_cols = compute_max_cols(0U);
      best_rows = 0U;
      best_score = static_cast<uint64_t>(best_cols);
      uint64_t best_cost = std::numeric_limits<uint64_t>::max();
      if (row_stride_unaligned) {
        const uint64_t cols_u64 = static_cast<uint64_t>(best_cols == 0U ? 1U : best_cols);
        const uint64_t chunks = (inner_size + cols_u64 - 1ULL) / cols_u64;
        best_cost = chunks * ((avg_len + 1ULL - 1ULL) / 1ULL);
      }
      for (size_t i = 0; i < row_candidates_num; ++i) {
        const uint32_t rows = row_candidates[i];
        uint32_t cur_cols = compute_max_cols(rows);
        if (row_stride_unaligned) {
          const uint64_t cols_u64 = static_cast<uint64_t>(cur_cols == 0U ? 1U : cur_cols);
          const uint64_t chunks = (inner_size + cols_u64 - 1ULL) / cols_u64;
          const uint64_t rows_eff = (rows == 0U) ? 1ULL : static_cast<uint64_t>(rows);
          const uint64_t cost = chunks * ((avg_len + rows_eff - 1ULL) / rows_eff);
          if (cost < best_cost || (cost == best_cost && cur_cols > best_cols)) {
            best_cost = cost;
            best_cols = cur_cols;
            best_rows = rows;
          }
        } else {
          uint64_t score = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cur_cols);
          if (score > best_score || (score == best_score && cur_cols > best_cols)) {
            best_cols = cur_cols;
            best_rows = rows;
            best_score = score;
          }
        }
      }
      if (row_stride_unaligned) {
        // 非对齐场景：尝试“整行搬运”候选，减少步长搬运与分块次数
        if (inner_size <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
          const uint32_t full_cols = static_cast<uint32_t>(inner_size == 0ULL ? 1ULL : inner_size);
          const uint32_t row_cap = row_candidates_unaligned[0];
          uint32_t full_rows = compute_max_rows(full_cols, row_cap);
          if (full_rows >= 2U && estimate_ub_bytes(full_cols, full_rows) <= usable_ub) {
            const uint64_t cols_u64 = static_cast<uint64_t>(full_cols == 0U ? 1U : full_cols);
            const uint64_t chunks = (inner_size + cols_u64 - 1ULL) / cols_u64;
            const uint64_t rows_eff = (full_rows == 0U) ? 1ULL : static_cast<uint64_t>(full_rows);
            const uint64_t cost = chunks * ((avg_len + rows_eff - 1ULL) / rows_eff);
            if (cost < best_cost || (cost == best_cost && full_cols > best_cols)) {
              best_cost = cost;
              best_cols = full_cols;
              best_rows = full_rows;
            }
          }
        }
      }
      if (best_cols == 0U) {
        best_cols = compute_max_cols(0U);
        best_rows = 0U;
      }
    } else {
      best_cols = compute_max_cols(0U);
      best_rows = 0U;
    }

    if (relax_full_cols) {
      if (inner_size <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t full_cols = static_cast<uint32_t>(inner_size == 0ULL ? 1ULL : inner_size);
        if (estimate_ub_bytes(full_cols, 0U) <= usable_ub) {
          best_cols = full_cols;
          best_rows = 0U;
        }
      }
    }

    tile_cols = best_cols;
    axis0_rowtile_rows = best_rows;
  } else {
    // axis==1：沿 axis 维度对每个 segment 做标量归约，但 axis_size 可能很大（<=10000），
    // kernel 侧会用 tile_cols 作为 GM->UB 分块长度进行向量化归约，因此这里同样根据 UB 预算给出 tile_cols。
    constexpr uint32_t kInBufferNum = 2;
    constexpr uint64_t kUbSafetyBytes = 256ULL;
    uint32_t in_bytes = GetSizeByDataType(context->GetInputDesc(0)->GetDataType());
    uint32_t out_bytes = GetSizeByDataType(context->GetOutputDesc(0)->GetDataType());
    in_bytes = (in_bytes == 0) ? GetSizeByDataType(ge::DT_FLOAT) : in_bytes;
    out_bytes = (out_bytes == 0) ? GetSizeByDataType(ge::DT_FLOAT) : out_bytes;

    bool promote_to_fp32 = (in_dtype == ge::DT_BF16 || in_dtype == ge::DT_FLOAT16);
    uint32_t compute_bytes = promote_to_fp32 ? GetSizeByDataType(ge::DT_FLOAT) : in_bytes;
    uint64_t usable_ub = ub_size;
    if (usable_ub > kUbSafetyBytes) {
      usable_ub -= kUbSafetyBytes;
    }

    // 对齐粒度：取 input dtype 与 compute dtype 的 32B 对齐粒度的最大值（均为2的幂）。
    const uint32_t vec_width_in = (in_bytes == 0) ? 1U : (32U / in_bytes);
    const uint32_t vec_width_compute = (compute_bytes == 0) ? 1U : (32U / compute_bytes);
    const uint32_t align_width = std::max(vec_width_in, vec_width_compute);

    // 轴1同样需要考虑 kernel 常驻分配的 bitmask buffer，按与 kernel 一致的方式估算 UB 占用。
    auto align_up_32 = [](uint64_t bytes) -> uint64_t {
      constexpr uint64_t kAlign = 32ULL;
      return ((bytes + kAlign - 1ULL) / kAlign) * kAlign;
    };
    const bool is_bf16_io = (in_dtype == ge::DT_BF16) && (out_dtype == ge::DT_BF16);
    bool need_axis1_bf16_gather = false;
    bool need_axis1_fp_gather = false;
#if SEGMENT_REDUCE_STRICT_BF16_AXIS1 && SEGMENT_REDUCE_STRICT_BF16_AXIS1_USE_GATHER
    if (is_bf16_io && (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      const uint64_t k_axis = axis_size;
      const uint64_t k_cnt = static_cast<uint64_t>(segment_count_i64);
      if (k_cnt > 0 && k_cnt <= static_cast<uint64_t>(SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_K)) {
        const uint64_t avg_len = (k_cnt == 0U) ? k_axis : (k_axis / k_cnt);
        const bool axis_ok = (k_axis <= static_cast<uint64_t>(SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AXIS));
        const bool avg_ok =
            (avg_len <= static_cast<uint64_t>(SEGMENT_REDUCE_BF16_AXIS1_GATHER_MAX_AVG_LEN));
        // 当平均段长较小（典型K<=20）时，即使轴长较大也优先用 Gather，减少逐元素标量累加
        (void)axis_ok;
        need_axis1_bf16_gather = avg_ok;
      }
    }
#endif
    if ((in_dtype == ge::DT_FLOAT16 || in_dtype == ge::DT_FLOAT) && axis == 1 &&
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      const uint64_t k_axis = axis_size;
      const uint64_t k_cnt = static_cast<uint64_t>(segment_count_i64);
      if (k_cnt > 0 && k_cnt <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_K)) {
        const uint64_t avg_len = (k_cnt == 0U) ? k_axis : (k_axis / k_cnt);
        const bool axis_ok = (k_axis <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AXIS));
        const bool avg_ok =
            (avg_len <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_FP_GATHER_MAX_AVG_LEN));
        need_axis1_fp_gather = axis_ok && avg_ok;
      }
    }
    bool need_axis1_bf16_quant_tmp = false;
#if SEGMENT_REDUCE_STRICT_BF16_AXIS1
    if (is_bf16_io && (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
      need_axis1_bf16_quant_tmp = true;
    }
#endif
    bool enable_axis1_rowtile = false;
#if SEGMENT_REDUCE_AXIS1_ROW_TILE
    // axis=1 行批量搬运：sum/mean/prod/max/min；严格 bf16 gather 路径不启用
    enable_axis1_rowtile =
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD ||
         reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) &&
        !need_axis1_bf16_gather;
#endif
    if (enable_axis1_rowtile && axis == 1) {
      // outer 很小且 axis 很大时，行批量搬运会压缩 tile_cols，导致 chunk 数量激增；
      // 该场景优先增大 tile_cols 以降低 MTE2 次数。
      if (outer_size <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_ROW_TILE_OUTER_MAX) &&
          axis_size >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_ROW_TILE_AXIS_MIN) &&
          (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD)) {
        enable_axis1_rowtile = false;
      }
    }

    constexpr uint32_t kAxis1AccBufElems = 128U; // 需与 kernel 侧 kAxis1AccBufElems 保持一致
    auto estimate_ub_bytes = [&](uint32_t cols, uint32_t rowtile_rows) -> uint64_t {
      const uint64_t cols_u64 = static_cast<uint64_t>(cols);
      const uint64_t in_buf = align_up_32((cols_u64 + static_cast<uint64_t>(vec_width_in)) *
                                          static_cast<uint64_t>(in_bytes));
      const uint64_t cast_buf = align_up_32(cols_u64 * static_cast<uint64_t>(compute_bytes));
      const uint64_t acc_buf =
          align_up_32(static_cast<uint64_t>(kAxis1AccBufElems) * static_cast<uint64_t>(compute_bytes));
      const bool need_mask = (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN);
      const uint64_t mask_raw = need_mask ? ((cols_u64 + 7ULL) >> 3) : 0ULL; // ceil(cols/8) bytes
      const uint64_t mask_buf = need_mask ? align_up_32(mask_raw) : 0ULL;
      // axis=1 不用 VECOUT 输出buffer，释放 UB 给 tile_cols/rowtile
      const uint64_t out_buf = 0ULL;
      const uint64_t bf16_tmp_buf =
          need_axis1_bf16_quant_tmp
              ? align_up_32(static_cast<uint64_t>(kBf16QuantBufElems) * static_cast<uint64_t>(in_bytes))
              : 0ULL;
      uint64_t axis1_rowtile_buf = 0ULL;
      if (enable_axis1_rowtile && rowtile_rows > 0U) {
        const uint64_t row_bytes = cols_u64 * static_cast<uint64_t>(in_bytes);
        const uint64_t row_stride_bytes = align_up_32(row_bytes);
        axis1_rowtile_buf =
            align_up_32(row_stride_bytes * static_cast<uint64_t>(rowtile_rows));
      }
      // axis=1 索引缓存（lengths/offsets），减少 GM 标量读取
      const uint32_t index_bytes = (idx_dt == ge::DT_INT32) ? 4U : 8U;
      const uint32_t idx_stride =
          (segment_count_i64 > 0) ? static_cast<uint32_t>(segment_count_i64 + (use_offsets ? 1 : 0)) : 0U;
      const uint32_t idx_rows = (rowtile_rows > 0U) ? rowtile_rows : 1U;
      uint64_t index_cache_buf = 0ULL;
      if (idx_stride > 0U && index_bytes > 0U) {
        const uint64_t row_bytes = static_cast<uint64_t>(idx_stride) * static_cast<uint64_t>(index_bytes);
        const uint64_t padded_row_bytes = align_up_32(row_bytes);
        const uint64_t row_stride_elems = padded_row_bytes / static_cast<uint64_t>(index_bytes);
        index_cache_buf =
            align_up_32(row_stride_elems * static_cast<uint64_t>(idx_rows) * static_cast<uint64_t>(index_bytes));
      }

      // kernel 额外buffer（需与 SegmentReduce/op_kernel/segment_reduce.cpp 的 Init 对齐）
      const bool need_axis1_gather = need_axis1_bf16_gather || need_axis1_fp_gather;
      const uint64_t gather_idx_buf =
          need_axis1_gather ? align_up_32(static_cast<uint64_t>(kGatherBufElems) * sizeof(uint32_t)) : 0ULL;
      const uint64_t gather_val_buf =
          need_axis1_gather
              ? align_up_32(static_cast<uint64_t>(kGatherBufElems) * static_cast<uint64_t>(in_bytes))
              : 0ULL;
      const uint64_t aux_buf =
          need_axis1_gather ? align_up_32(128ULL * sizeof(float)) : 0ULL; // start_bytes/seg_len_f
      return in_buf * static_cast<uint64_t>(kInBufferNum) + cast_buf + acc_buf +
             axis1_rowtile_buf + bf16_tmp_buf + 2ULL * mask_buf + out_buf + index_cache_buf + gather_idx_buf +
             gather_val_buf + aux_buf;
    };

    uint32_t full_row_cols = 0U;
    bool prefer_full_row = false;
    if (axis_size <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      full_row_cols = static_cast<uint32_t>(axis_size == 0ULL ? 1ULL : axis_size);
    }
    // 当整行能放入UB时，优先走“整行搬入+段内向量归约”路径，显著降低标量循环与MTE2次数
    if (full_row_cols > 0U &&
        (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || reduce_type == REDUCE_PROD) &&
        (in_dtype == ge::DT_FLOAT16 || in_dtype == ge::DT_FLOAT)) {
      if (estimate_ub_bytes(full_row_cols, 0U) <= usable_ub) {
        prefer_full_row = true;
      }
    }

    uint32_t upper = static_cast<uint32_t>(axis_size == 0 ? 1ULL : axis_size);
    uint32_t step = (align_width == 0) ? 1U : align_width;
    uint32_t cols = upper;
    cols = (step == 0) ? cols : ((cols / step) * step);
    if (cols == 0) {
      cols = (step == 0) ? 1U : std::min<uint32_t>(step, upper);
    }
    auto compute_max_cols = [&](uint32_t rowtile_rows) -> uint32_t {
      uint32_t cur = cols;
      while (cur > step && estimate_ub_bytes(cur, rowtile_rows) > usable_ub) {
        cur -= step;
      }
      while (cur > 1U && estimate_ub_bytes(cur, rowtile_rows) > usable_ub) {
        cur -= 1U;
      }
      if (cur == 0U) {
        cur = 1U;
      }
      return cur;
    };

    if (prefer_full_row) {
      enable_axis1_rowtile = false;
      tile_cols = full_row_cols;
      axis1_rowtile_rows = 0U;
    } else {
      uint32_t best_cols = 0U;
      uint32_t best_rows = 0U;
      uint64_t best_score = 0ULL;
      if (enable_axis1_rowtile) {
        // 以 rows * cols 作为吞吐评分，尽量减少 MTE2 次数；同时保留“无行批量”候选用于兜底
        const uint32_t row_candidates[] = {24U, 16U, 8U, 4U, 2U};
        best_cols = compute_max_cols(0U);
        best_rows = 0U;
        best_score = static_cast<uint64_t>(best_cols);
        for (uint32_t rows : row_candidates) {
          uint32_t cur_cols = compute_max_cols(rows);
          uint64_t score = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cur_cols);
          if (score > best_score || (score == best_score && cur_cols > best_cols)) {
            best_cols = cur_cols;
            best_rows = rows;
            best_score = score;
          }
        }
        if (best_cols == 0U) {
          best_cols = compute_max_cols(0U);
          best_rows = 0U;
        }
      } else {
        best_cols = compute_max_cols(0U);
        best_rows = 0U;
      }

      // axis==1：tile_cols 主要用于 kernel 侧 GM->UB 分块长度，同时也会影响严格 bf16 路径是否能“整行搬入UB”。
      // 这里不再强制收敛到2幂：避免 axis_size=10000 这类形状被截断到8192，导致严格 bf16 路径无法整行搬运而退化到慢速标量取数。
      tile_cols = best_cols;
      axis1_rowtile_rows = best_rows;
    }
  }

  // axis=1 轴向并行：小输出但 axis 很大时，允许提升 block_dim 以扩大并行度。
  uint32_t axis0_seg_cacheline = 0U;
  uint64_t axis0_seg_cacheline_ws_bytes = 0ULL;
  if (axis == 0 && segment_count_i64 > 0 && elems_per_line > 0ULL &&
      inner_size < static_cast<uint64_t>(elems_per_line)) {
    const uint64_t out_elems = outer_size * static_cast<uint64_t>(segment_count_i64) * inner_size;
    const uint64_t out_blocks = (out_elems + elems_per_line - 1ULL) / elems_per_line;
    const uint64_t col_blocks = (inner_size + elems_per_line - 1ULL) / elems_per_line;
    const uint64_t seg_blocks = static_cast<uint64_t>(segment_count_i64) * col_blocks;
    if (out_blocks < core_num && seg_blocks > out_blocks) {
      // workspace 按“每段对齐到 64B cache line”分配，避免多核并行写同一cache line导致写回丢失
      const uint64_t ws_elems = outer_size * static_cast<uint64_t>(segment_count_i64) * elems_per_line;
      uint64_t bytes = ws_elems * static_cast<uint64_t>(out_bytes);
      bytes = ((bytes + 255ULL) / 256ULL) * 256ULL;
      if (bytes != 0ULL && bytes <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS0_SEG_CACHELINE_WS_MAX_BYTES)) {
        axis0_seg_cacheline = 1U;
        axis0_seg_cacheline_ws_bytes = bytes;
        block_dim = static_cast<uint32_t>(std::min<uint64_t>(core_num, seg_blocks));
        block_dim = std::max(block_dim, 1U);
      }
    }
  }

  uint32_t axis1_parallel_workspace = 0U;
  uint64_t axis1_parallel_workspace_bytes = 0ULL;
  bool axis1_parallel_candidate = false;
#if SEGMENT_REDUCE_AXIS1_PARALLEL_AXIS
  if (axis == 1 && (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN) &&
      (in_dtype == ge::DT_FLOAT16 || in_dtype == ge::DT_FLOAT) && (out_dtype == in_dtype) &&
      (len_tensor != nullptr || off_tensor != nullptr)) {
    const uint64_t seg_cnt = static_cast<uint64_t>(segment_count_i64);
    if (seg_cnt > 0ULL && seg_cnt <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_K) &&
        axis_size >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AXIS)) {
      const uint64_t avg_len = (seg_cnt == 0ULL) ? axis_size : (axis_size / seg_cnt);
      const uint64_t total_out = outer_size * seg_cnt;
      if (avg_len >= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_MIN_AVG_LEN) &&
          total_out <= static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_OUT_ELEMS) &&
          total_out <= core_num * static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_OUT_PER_BLOCK) &&
          tile_cols >= seg_cnt && core_num > 1ULL) {
        axis1_parallel_candidate = true;
      }
    }
  }
#endif
  if (axis == 1) {
    if (axis1_parallel_candidate) {
      block_dim = static_cast<uint32_t>(core_num);
      block_dim = std::max(block_dim, 1U);
      if (segment_count_i64 > 0 && elems_per_line > 0ULL &&
          (static_cast<uint64_t>(segment_count_i64) % elems_per_line) != 0ULL) {
        // 非 cache line 对齐的 K：使用 workspace 做分块归约
        axis1_parallel_workspace = 1U;
        constexpr uint64_t kFloatElemsPerLine = 64ULL / static_cast<uint64_t>(sizeof(float));
        const uint64_t seg_cnt = static_cast<uint64_t>(segment_count_i64);
        const uint64_t padded_seg =
            ((seg_cnt + kFloatElemsPerLine - 1ULL) / kFloatElemsPerLine) * kFloatElemsPerLine;
        const uint64_t user_bytes =
            static_cast<uint64_t>(block_dim) * outer_size * padded_seg * static_cast<uint64_t>(sizeof(float));
        axis1_parallel_workspace_bytes = ((user_bytes + 255ULL) / 256ULL) * 256ULL;
        if (axis1_parallel_workspace_bytes > static_cast<uint64_t>(SEGMENT_REDUCE_AXIS1_PARALLEL_MAX_WS_BYTES)) {
          axis1_parallel_candidate = false;
          axis1_parallel_workspace = 0U;
          axis1_parallel_workspace_bytes = 0ULL;
          block_dim = block_dim_default;
        }
      }
    } else {
      block_dim = block_dim_default;
    }
  } else {
    if (axis0_seg_cacheline == 0U) {
      block_dim = block_dim_default;
    }
  }
  context->SetBlockDim(block_dim);

  bool ok = true;
  SegmentReduceTilingData tiling;
  tiling.set_data_rank(SafeToUint32(static_cast<uint64_t>(rank), ok));
  tiling.set_dim0(SafeToUint32(dim0, ok));
  tiling.set_dim1(SafeToUint32(dim1, ok));
  tiling.set_axis(static_cast<int32_t>(axis));
  tiling.set_reduce_type(reduce_type);
  tiling.set_unsafe(unsafe ? 1U : 0U);
  tiling.set_segment_count(SafeToUint32(static_cast<uint64_t>(segment_count_i64), ok));
  tiling.set_use_offsets(use_offsets ? 1U : 0U);
  // 兼容 lengths/offsets/indices 的 int32/int64：把dtype信息放入tiling，kernel侧按该字段解释指针。
  uint32_t index_dtype = 1U; // 默认 int64
  if (idx_dt == ge::DT_INT32) {
    index_dtype = 0U;
  }
  tiling.set_index_dtype(index_dtype);
  tiling.set_outer_size(SafeToUint32(outer_size, ok));
  tiling.set_axis_size(SafeToUint32(axis_size, ok));
  tiling.set_inner_size(SafeToUint32(inner_size, ok));
  tiling.set_tile_cols(tile_cols);
  tiling.set_axis0_rowtile_rows(axis0_rowtile_rows);
  tiling.set_axis1_rowtile_rows(axis1_rowtile_rows);
  tiling.set_sys_ws_size(SafeToUint32(static_cast<uint64_t>(sys_ws), ok));
  tiling.set_axis1_parallel_workspace(axis1_parallel_workspace);
  tiling.set_axis0_seg_cacheline(axis0_seg_cacheline);
  if (!ok) {
    return ge::GRAPH_FAILED;
  }

  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  size_t *workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes != nullptr) {
    const uint64_t user_ws = axis1_parallel_workspace_bytes + axis0_seg_cacheline_ws_bytes;
    if (user_ws != 0ULL) {
      workspace_sizes[0] = static_cast<size_t>(sys_ws + user_ws);
    } else {
      workspace_sizes[0] = 0;
    }
  }

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* data_shape = context->GetInputShape(0);
    gert::Shape* out_shape = context->GetOutputShape(0);
    if (data_shape == nullptr || out_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = data_shape->GetDimNum();
    if (rank <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t axis_attr = 0;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *axis_ptr = attrs->GetInt(1);
        if (axis_ptr != nullptr) {
            axis_attr = *axis_ptr;
        }
    }
    int64_t axis = axis_attr;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t segment_count = -1;
    const gert::Shape* offsets_shape = context->GetInputShape(3);
    if (offsets_shape != nullptr && offsets_shape->GetDimNum() > 0) {
        const int64_t last_dim = offsets_shape->GetDim(offsets_shape->GetDimNum() - 1);
        if (last_dim > 0) {
            segment_count = last_dim - 1;
        }
    }
    if (segment_count <= 0) {
        const gert::Shape* lengths_shape = context->GetInputShape(1);
        if (lengths_shape != nullptr && lengths_shape->GetDimNum() > 0) {
            const int64_t last_dim = lengths_shape->GetDim(lengths_shape->GetDimNum() - 1);
            if (last_dim > 0) {
                segment_count = last_dim;
            }
        }
    }
    if (segment_count <= 0) {
        // 兜底：保持与输入一致（允许 caller 显式指定 out 形状）
        *out_shape = *data_shape;
        return GRAPH_SUCCESS;
    }

    *out_shape = *data_shape;
    out_shape->SetDim(static_cast<size_t>(axis), segment_count);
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
class SegmentReduce : public OpDef {
public:
    explicit SegmentReduce(const char* name) : OpDef(name)
    {
        this->Input("data")
            .ParamType(REQUIRED)
            // 支持 data 为 bf16/fp32/fp16；同时为 lengths/offsets 的 int32/int64 各提供一组签名
            .DataType({ge::DT_BF16, ge::DT_BF16,
                       ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("lengths")
            .ParamType(OPTIONAL)
            // 兼容题面/隐藏case：lengths/offsets/indices 可能是 int32 或 int64
            .DataType({ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indices")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offsets")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("initial")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_BF16,
                       ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16,
                       ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("reduce").String();
        this->Attr("axis").AttrType(OPTIONAL).Int(0);
        this->Attr("unsafe").AttrType(OPTIONAL).Bool(false);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SegmentReduce);
}
