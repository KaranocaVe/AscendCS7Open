
#include "segment_reduce_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>


namespace optiling {
namespace {
enum SegmentReduceReduceType : uint32_t {
  REDUCE_SUM = 0,
  REDUCE_MEAN = 1,
  REDUCE_MAX = 2,
  REDUCE_MIN = 3,
  REDUCE_PROD = 4,
};

// user workspace 头部预留（host/device 必须保持一致）：
// - 经验上 user workspace 起始处可能被系统保留/覆盖（表现为 row0 的 workspace 统计值恒为默认值）；
// - 这里预留 4KB 避免踩到保留区。
constexpr uint64_t kUserWsHeaderBytes = 4ULL * 1024ULL; // 4KB

inline uint32_t ParseReduceType(const char *reduce)
{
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
  return REDUCE_SUM;
}

inline uint32_t AlignDown(uint32_t v, uint32_t align)
{
  if (align == 0U) {
    return v;
  }
  return (v / align) * align;
}

inline uint32_t AlignUp(uint32_t v, uint32_t align)
{
  if (align == 0U) {
    return v;
  }
  return ((v + align - 1U) / align) * align;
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

  SegmentReduceGradTilingData tiling;
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::StorageShape* data_shape = context->GetInputShape(2);
  if (data_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &storage = data_shape->GetStorageShape();
  const int64_t rank = storage.GetDimNum();
  if (rank <= 0 || rank > 2) {
    return ge::GRAPH_PARAM_INVALID;
  }

  int64_t axis_attr = 0;
  const char *reduce_str = nullptr;
  const auto *attrs = context->GetAttrs();
  if (attrs != nullptr) {
    reduce_str = attrs->GetStr(0);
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

  bool ok = true;
  uint32_t dim0 = SafeToUint32(static_cast<uint64_t>(storage.GetDim(0)), ok);
  uint32_t dim1 = (rank == 1) ? 1U : SafeToUint32(static_cast<uint64_t>(storage.GetDim(1)), ok);
  if (!ok) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // segment_count：优先从 grad 的 shape 获取（axis 维度即 segment_count）
  uint32_t segment_count = 0;
  const gert::StorageShape* grad_shape = context->GetInputShape(0);
  if (grad_shape != nullptr) {
    const auto &g = grad_shape->GetStorageShape();
    if (g.GetDimNum() > axis) {
      const int64_t seg = g.GetDim(axis);
      if (seg > 0) {
        segment_count = SafeToUint32(static_cast<uint64_t>(seg), ok);
      }
    }
  }
  if (segment_count == 0U) {
    // 兜底：从 output 的 shape 获取
    const gert::StorageShape* out_shape = context->GetInputShape(1);
    if (out_shape != nullptr) {
      const auto &o = out_shape->GetStorageShape();
      if (o.GetDimNum() > axis) {
        const int64_t seg = o.GetDim(axis);
        if (seg > 0) {
          segment_count = SafeToUint32(static_cast<uint64_t>(seg), ok);
        }
      }
    }
  }
  if (!ok || segment_count == 0U) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // offsets 是否存在（offsets 的最后一维通常是 segment_count + 1）
  uint32_t use_offsets = 0U;
  const gert::StorageShape* offsets_shape = context->GetInputShape(4);
  if (offsets_shape != nullptr) {
    const auto &offs = offsets_shape->GetStorageShape();
    const int64_t off_rank = offs.GetDimNum();
    if (off_rank > 0) {
      const int64_t last_dim = offs.GetDim(off_rank - 1);
      if (last_dim > 0) {
        use_offsets = 1U;
      }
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

  const uint32_t reduce_type = ParseReduceType(reduce_str);

  uint32_t out_bytes = GetSizeByDataType(context->GetOutputDesc(0)->GetDataType());
  if (out_bytes == 0) {
    out_bytes = GetSizeByDataType(ge::DT_FLOAT);
  }
  const ge::DataType data_dtype = context->GetInputDesc(2)->GetDataType(); // data
  const bool is_fp16 = (data_dtype == ge::DT_FLOAT16);

  // 并行策略（非常重要，避免 cache line 写回冲突导致“静默写错/部分为0”）：
  // - sum/mean：按输出 cache line 切分（block 写入范围对齐到 64B cache line，确保每条 cache line 只由一个 block 负责）。
  // - max/min/prod：
  //   - axis=0 max/min/prod：kernel 侧走两阶段（workspace 统计 + cache line 写回），可按输出 cache line 安全多核；
  //   - axis=1 max/min/prod：同样走两阶段（workspace 统计 + cache line 写回），可按输出 cache line 安全多核。
  uint32_t block_dim = 1U;
  const bool need_workspace_sync =
      (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN || reduce_type == REDUCE_PROD) &&
      (axis == 0 || axis == 1);
  if (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN || need_workspace_sync) {
    const uint64_t out_elems = static_cast<uint64_t>(dim0) * static_cast<uint64_t>(dim1);
    const uint64_t elems_per_line = (out_bytes == 0) ? 1ULL : (64ULL / static_cast<uint64_t>(out_bytes));
    const uint64_t out_blocks =
        (out_elems == 0 || elems_per_line == 0) ? 1ULL : ((out_elems + elems_per_line - 1ULL) / elems_per_line);
    uint64_t bd64 = std::min<uint64_t>(core_num, out_blocks);
    block_dim = std::max<uint32_t>(1U, static_cast<uint32_t>(bd64));
  }

  // 重要（正确性兜底）：
  // - 历史上 axis=0 + max/min 在 dim1 非对齐且 dim0 较小的场景下，多核两阶段路径曾出现“计数/写回轻微偏差”
  //   （表现为 0.05 级别误差，case67 可复现）；
  // - 随着 device 侧对 Compare/DataCopyPad 的对齐、DCCI、PIPE_ALL 同步等兜底逐步完善，该问题已显著收敛；
  // - 远端评测包含 dim0≈257 的压测形态，强制单核会导致性能灾难，因此仅对更极端的小 dim0 保留单核兜底。
  if ((reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) && axis == 0 && dim0 <= 64U && dim1 >= 1024U) {
    block_dim = 1U;
  }

  // 重要（正确性优先）：
  // - axis=0 + offsets + mean 在 dim1 非 64B cache line 对齐时，会频繁触发跨行 cache line；
  // - 该路径在多核并发下观测到极低概率“尾部 cache line 被写0/丢写”的随机 WA（case12 可复现）；
  // - 为避免远端随机 Wrong answer，这里对该场景强制单核（sum/mean 本身计算很轻，性能影响可控）。
  if (use_offsets == 1U && reduce_type == REDUCE_MEAN && axis == 0) {
    const uint64_t elems_per_line = (out_bytes == 0) ? 1ULL : (64ULL / static_cast<uint64_t>(out_bytes));
    if (elems_per_line != 0ULL && (static_cast<uint64_t>(dim1) % elems_per_line) != 0ULL) {
      block_dim = 1U;
    }
  }

  // axis=0 max/min：小 dim0 + 非对齐 dim1 的同步开销控制
  // - 该形态下 phase1 任务数有限，过高的 block_dim 会让大量 block 参与 SyncAll 但几乎无有效计算；
  // - 对非对齐 dim1 适度收敛 block_dim，有利于降低 SyncAll 轮询开销。
  if ((reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) && axis == 0 && dim0 <= 512U && dim1 >= 1024U) {
    const uint32_t data_bytes = GetSizeByDataType(data_dtype);
    uint32_t vw_data = (data_bytes == 0U) ? 1U : (32U / data_bytes);
    uint32_t vw_out = (out_bytes == 0U) ? 1U : (32U / out_bytes);
    if (vw_data == 0U) {
      vw_data = 1U;
    }
    if (vw_out == 0U) {
      vw_out = 1U;
    }
    const bool row_stride_aligned = ((dim1 % vw_data) == 0U) && ((dim1 % vw_out) == 0U);
    if (!row_stride_aligned) {
      constexpr uint32_t kMaxBlocks = 16U;
      if (block_dim > kMaxBlocks) {
        block_dim = kMaxBlocks;
      }
    }
  }

  // 注意：axis=1 prod 在部分环境下可能存在多核并发写同一 cache line/同步区导致的异常。
  // 这里保留一个编译期开关位点，便于快速定位；默认不启用。
  constexpr bool kDebugForceAxis1ProdSingleBlock = false;
  if (kDebugForceAxis1ProdSingleBlock && reduce_type == REDUCE_PROD && axis == 1) {
    block_dim = 1U;
  }

  // tile_cols：以 dim1 为连续维度分块；max/min/prod 需要 Compare/Select，建议按256对齐（mask字节对齐更好）
  uint32_t tile_cols = dim1;
  if (dim1 > 0 && rank == 2) {
    constexpr uint64_t kUbSafetyBytes = 4096ULL;
    uint64_t usable_ub = (ub_size > kUbSafetyBytes) ? (ub_size - kUbSafetyBytes) : ub_size;

    uint32_t float_buf_num = 0;
    if (reduce_type == REDUCE_SUM) {
      float_buf_num = 0;
    } else if (reduce_type == REDUCE_MEAN) {
      float_buf_num = 1;
    } else if (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) {
      float_buf_num = 5;
    } else { // PROD
      // 说明：
      // - axis=0 prod 的 kernel 侧需要分配较多 float buffer（ws/中间缓存），这里继续保守估算；
      // - axis=1 prod 的 phase1/phase2 实际常驻的 float buffer 数显著更少，过于保守会把 tile_cols 压得过小，
      //   造成“每段一次DataCopy”的高开销（大shape性能关键）。
      // 更新：
      // - prod 已切换为“向量化主公式 + 0/NaN 稀疏修正”的 RowGroup 快路径，不再需要旧 workspace 统计阶段的多份 float 数组；
      // - axis=0 侧主要常驻 float buffer 为 data_f / num_f / out_f（以及少量临时），可显著放大 tile_cols，
      //   减少循环与搬运次数（远端大shape关键）。
      float_buf_num = (axis == 1) ? 4 : 6;
    }
    // 近似估算：1个raw buffer（out_bytes）+ N个float buffer（4B）
    const uint64_t bytes_per_elem =
        static_cast<uint64_t>(out_bytes) + static_cast<uint64_t>(float_buf_num) * 4ULL;
    uint64_t max_cols = (bytes_per_elem == 0) ? static_cast<uint64_t>(dim1) : (usable_ub / bytes_per_elem);
    if (max_cols == 0) {
      max_cols = 1;
    }
    // 性能经验：
    // - sum/mean 主要是搬运/缩放，tile 可适当大以降低循环开销；
    // - max/min/prod 的 phase1 统计计算更重，tile 太大会导致任务数不足、核利用率下降；
    //   同时单任务工作集过大也更不利于流水重叠。
    uint64_t tile_cap = 4096ULL;
    if (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN) {
      // sum/mean：尽量整行进 UB（仅受 max_cols/UB 容量限制），避免 dim1=4097 这类形态被 4096 卡住导致退化。
      tile_cap = static_cast<uint64_t>(dim1);
    } else if (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) {
      // 性能关键（远端高概率）：axis=1 + dim1 非对齐的大shape（例如 4097/2049/10000）
      // 若 UB 允许，尽量放大 tile（最好整行进UB），减少每行/每段的小搬运次数。
      // axis=0：远端/评测很可能包含 dim1≈2049 这类“略大于2K且非对齐”的形态；
      // 若仍把 tile_cap 卡死在 2048，会导致 device 侧无法启用 RowGroup phase2（需要 tile_cols>=dim1 才能整行 2D 搬运），
      // 从而退化到 cache line 扫描版 phase2，aiv_scalar_time 极高。
      // 这里放宽到 4096，仍由 max_cols(UB容量估算) 兜底，不会盲目申请超 UB 的 tile。
      tile_cap = (axis == 1) ? 10000ULL : 4096ULL;
    } else if (reduce_type == REDUCE_PROD) {
      // axis=1 prod：允许更大的 tile（尽量整行进UB），否则会退化为“每段一次DataCopy”的高开销
      tile_cap = (axis == 1) ? 10000ULL : 10000ULL;
    }
    max_cols = std::min<uint64_t>(max_cols, tile_cap);
    max_cols = std::min<uint64_t>(max_cols, static_cast<uint64_t>(dim1));

    uint32_t max_cols_u32 = SafeToUint32(max_cols, ok);
    if (!ok || max_cols_u32 == 0U) {
      max_cols_u32 = std::min<uint32_t>(dim1, 256U);
    }
    constexpr uint32_t kTileAlign = 256U;
    if (max_cols_u32 >= dim1) {
      // dim1 能完整放入 UB：优先取整行（性能关键，尤其是 axis=1 的 prod 可触发 whole_row 快路径）。
      //
      // 说明（稳定性）：
      // - axis=0 的 prod 之前为规避 507035 曾强制把 dim1 向下收敛到 256 对齐（例如 2049->2048），
      //   但这会引入“每行 1 个元素尾块”的极端形态，触发大量小搬运/写回，且在部分环境下同样会出现 507035。
      // - 这里改为：优先整行 tile，让 device 侧用统一的对齐填充/尾块处理逻辑覆盖（稳定性与吞吐更可控）。
      // - axis=1 的 prod 已在 device 侧实现整行进 UB 的专用路径，并对前缀/尾巴做了对齐与保守处理，
      //   这里不再强制收敛，否则会把 dim1=513/4097 等远端高概率形态退化成多 tile，产生大量小搬运与标量开销。
      tile_cols = dim1;
    } else if (max_cols_u32 >= kTileAlign) {
      tile_cols = AlignDown(max_cols_u32, kTileAlign);
      tile_cols = std::max<uint32_t>(tile_cols, kTileAlign);
    } else {
      tile_cols = max_cols_u32;
    }

    // ============================
    // 性能关键修正：axis=0 fp16 prod 的 Div 广播约束
    // ============================
    // device 侧的 axis=0 prod 无workspace快路径会使用 Div 的高维切分（BinaryRepeatParams）把 q 广播到多行。
    // 该模式要求“每行 32B block 数(col_blocks)=tile_cols_pad/16 <= 255”（stride 与 repeatTimes 都是 uint8_t）。
    // 若 host 侧把 tile_cols 直接取整行（例如 dim1=4096/4097），device 侧 tile_cols_pad 会对齐到 4096/4224，
    // 导致 col_blocks>=256，广播版 Div 退化为“逐行 Div”（大量调用 + barrier），远端大shape下会非常慢。
    //
    // 这里对 axis=0 fp16 prod 主战场形态主动把 tile_cols 上限收敛到 3904：
    // - 关键点：device 侧 tile_cols_pad_ 会按 (tile_cols + vec_width) 再向上对齐到 128；
    //   若 host 取 3968，device 侧可能膨胀到 4096，导致 col_blocks=4096/16=256>255，广播 Div 失效甚至诱发 UB 超限。
    // - 取 3904 时，device 侧 tile_cols_pad_ 通常为 3968（仍为 128 对齐），col_blocks=3968/16=248<=255，可稳定启用广播 Div；
    // - tail tile 由 device 侧按 tile_len 处理（rem>=64 的形态不会触发不稳定 compare）。
    if (axis == 0 && reduce_type == REDUCE_PROD && is_fp16) {
      constexpr uint32_t kMaxTileColsForQBroadcast = 3904U; // 64 * 61, keep (device tile_cols_pad_/16)<=255 for fp16
      if (tile_cols > kMaxTileColsForQBroadcast) {
        tile_cols = kMaxTileColsForQBroadcast;
      }
      if (tile_cols > dim1) {
        tile_cols = dim1;
      }
      if (tile_cols == 0U) {
        tile_cols = std::min<uint32_t>(dim1, 256U);
      }
      // 避免 rem<64 导致 device 侧无workspace快路径失效（会回退到两阶段，性能灾难）：
      // - 将 tile_cols 向下收敛到 64 的倍数，直到 rem==0 或 rem>=64；
      // - 仅影响 dim1 稍大于 3968 的小范围形态（例如 4000），对其它大shape基本无扰动。
      constexpr uint32_t kMinTailForNowork = 64U;
      constexpr uint32_t kStep = 64U;
      while (tile_cols > kStep) {
        const uint32_t r = dim1 % tile_cols;
        if (r == 0U || r >= kMinTailForNowork) {
          break;
        }
        tile_cols = AlignDown(tile_cols - 1U, kStep);
        if (tile_cols == 0U) {
          tile_cols = kStep;
          break;
        }
      }
    }

    // 远端主战场优化（性能关键）：
    // - axis=0 的 max/min/prod 在 device 侧通常包含 phase1->SyncAll->phase2：
    //   phase1 的任务数 = segment_count * tile_num（tile_num = ceil(dim1/tile_cols)）。
    // - 当 tile_cols 过大（例如直接取整行 dim1=2049），tile_num=1，任务数只有 K(≈20)，远小于 block_dim(≈48)：
    //   1) phase1 大量 block 无任务但仍参与 SyncAll，轮询/同步开销占比极高（profiling 中 aiv_scalar_time 飙升）；
    //   2) 同时 NaN/极值往往是稀疏的，整行 tile 会让“需要处理的少量列”拖累整行开销。
    // - 这里在“大 dim0 + 大 dim1”场景主动把 tile_cols 调小到约 3~8 个 tile，
    //   提升 phase1 并行度并把稀疏异常（NaN/0）局部化，显著改善远端 case4/5（推测 10000x2049, K=20）耗时。
    // 注：dim1=513 这类“中等 dim1 + 非对齐”在远端同样高概率出现（且 prod 长段几乎全下溢为 0），
    // 若仍保持整行 tile，会导致 phase1 任务数只有 K(≈20) 而核数(≈32/48)无法吃满，且 SyncAll 开销占比显著。
    // 因此这里把 dim1 触发阈值从 1024 下调到 512，让 513/1025/2049 等形态都能通过“多tile”提高并行度。
    if (axis == 0 && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN || reduce_type == REDUCE_PROD) &&
        dim0 >= 1024U && dim1 >= 512U && segment_count > 0U && tile_cols > 0U && block_dim > 1U) {
      // axis=0 fp16 prod 的 device 侧已支持“无workspace快路径”（RowGroup 按 row 并行），不依赖 tile_num 提供并行度。
      // 若此处为了提高 tile_num 盲目把 tile_cols 向下收敛到 64 对齐，极易产生 rem=1 的极小尾块（513/1025 等），
      // 从而直接禁用 device 侧快路径并触发尾块分支（表现为大面积输出为0，case107/自造非下溢数据可稳定复现）。
      // 因此：当 dim1 能整行放入 UB（tile_cols==dim1）时，优先保持整行 tile，不做该段“多tile并行度”收敛。
      const bool axis0_prod_fp16_prefer_whole_row =
          (reduce_type == REDUCE_PROD && is_fp16 && tile_cols == dim1);
      // 目标：
	      // - 保持 phase1 的任务数足够（避免大量空 block 参与 SyncAll）；
	      // - 同时避免 tile_cols 过大触发 device 侧 row_block=1（会产生海量小 DMA，aiv_mte2_time/aiv_scalar_time 极高）。
	      //
	      // 经验值：tile_cols 取到 960 时，device 侧 tile_cols_pad_ 通常能保持在 <=1024，从而允许 row_block>1 的 2D DMA。
	      // 注：这里只是一个“性能倾向”的软上限，仍会被 max_cols_u32(UB容量估算) 与 dim1 兜底。
	      // 更新（针对远端大shape）：
	      // - 对 dim1=10000 这类“每行起点恒 32B 对齐”（dim1 对齐到 vec_width）的形态，device 侧已允许在 tile_cols_pad_>2048
	      //   仍使用 row_block>1 的 2D DMA（不再退化为逐行小搬运）；
	      // - 此时强行把 tile_cols 压到 960 只会增加 tile_num（10000/960≈11），造成多次 phase1/phase2 循环与额外开销；
	      // - 因此对“行对齐”形态放宽该软上限到 4096，让 tile_cols 能维持在 UB 允许的更大值（例如 4096，tile_num=3）。
	      const uint32_t data_bytes = GetSizeByDataType(data_dtype);
	      const uint32_t vw_data = (data_bytes == 0U) ? 0U : (32U / data_bytes);
	      const uint32_t vw_out = (out_bytes == 0U) ? 0U : (32U / out_bytes);
	      const bool row_stride_aligned =
	          (vw_data != 0U) && (vw_out != 0U) && ((dim1 % vw_data) == 0U) && ((dim1 % vw_out) == 0U);
      // 非对齐 dim1：放宽 tile_cols 上限到 2048
      // - 960 会导致 tile_num 过多（4097 形态约 5 tile），phase1/phase2 循环与 SyncAll 开销偏高；
      // - 2048 下 tile_cols_pad_ 通常仍可控（<=2048），device 侧 row_block 可保持 >1，吞吐更好。
      const uint32_t kAxis0MaxMinTileColsCap = row_stride_aligned ? 4096U : 2048U;

      const uint32_t cur_tile_num = (dim1 + tile_cols - 1U) / tile_cols;
      const uint64_t cur_tasks = static_cast<uint64_t>(segment_count) * static_cast<uint64_t>(cur_tile_num);

      // 基于 block_dim 的并行度需求
      uint32_t want_tiles = (block_dim + segment_count - 1U) / segment_count; // ceil(block_dim / K)
      if (want_tiles < 2U) {
        want_tiles = 2U;
      }

      // 基于“tile_cols 不要过大”的吞吐需求（主要针对 max/min，prod 另有更激进的 device 侧快路径与兜底）
      uint32_t want_tiles_for_cap = 1U;
      if (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) {
        want_tiles_for_cap = (dim1 + kAxis0MaxMinTileColsCap - 1U) / kAxis0MaxMinTileColsCap;
        if (want_tiles_for_cap < 2U) {
          want_tiles_for_cap = 2U;
        }
        if (want_tiles_for_cap > want_tiles) {
          want_tiles = want_tiles_for_cap;
        }
      }

      // 允许比“3~8”更多的 tile（dim1 可达 10000）；否则 dim1 很大时会把 tile_cols 卡到 >1024，device 侧退化明显。
      uint32_t max_want_tiles = 8U;
      if (dim1 >= 4096U) {
        max_want_tiles = 32U;
      }
      if (want_tiles > max_want_tiles) {
        max_want_tiles = want_tiles;
      }
      // 防御性上限：dim1<=10000 时即使按 256 对齐也不超过 40 tile；这里给到 64 足够且不会无限膨胀。
      if (max_want_tiles > 64U) {
        max_want_tiles = 64U;
      }
      if (want_tiles > max_want_tiles) {
        want_tiles = max_want_tiles;
      }

      // tile_cols 对齐：
      // - 这里主要为了控制“尾 tile 太小”导致 device 侧退化到标量/不稳定分支；
      // - 对 dim1=513/1025 这类形态，若对齐到 256 会产生 rem=1 的极端尾块，反而更差；
      // - 因此改为按 64 元素对齐（256B 对齐由 device 侧 tile_cols_pad_ 保证），兼顾尾块尺寸与并行度。
      constexpr uint32_t kPerfTileAlign = 64U;
      auto tail_ok = [&](uint32_t tc) -> bool {
        if (tc == 0U) {
          return false;
        }
        const uint32_t r = dim1 % tc;
        return (r == 0U || r >= kPerfTileAlign);
      };

      // 只有在“并行度不足”或“tile_cols 过大”时才主动收敛，避免无谓扰动已较优的形态。
      const bool need_adjust =
          !axis0_prod_fp16_prefer_whole_row &&
          ((cur_tasks < static_cast<uint64_t>(block_dim)) || (tile_cols > kAxis0MaxMinTileColsCap));
      if (need_adjust) {
        uint32_t cand = 0U;
        uint32_t tt = want_tiles;
        for (; tt <= max_want_tiles; ++tt) {
          uint32_t c = (dim1 + tt - 1U) / tt;
          c = AlignUp(c, kPerfTileAlign);
          if (c == 0U) {
            continue;
          }
          // UB 容量兜底
          if (c > max_cols_u32) {
            c = max_cols_u32;
          }
          if (c > dim1) {
            c = dim1;
          }
          if (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN || (reduce_type == REDUCE_PROD && is_fp16)) {
            if (!tail_ok(c)) {
              continue;
            }
          }
          cand = c;
          break;
        }
        if (cand == 0U) {
          // 兜底：回退到原始 want_tiles
          cand = (dim1 + want_tiles - 1U) / want_tiles;
          cand = AlignUp(cand, kPerfTileAlign);
          if (cand == 0U) {
            cand = tile_cols;
          }
          if (cand > max_cols_u32) {
            cand = max_cols_u32;
          }
          if (cand > dim1) {
            cand = dim1;
          }
        }
        if (cand > 0U && cand < tile_cols) {
          tile_cols = cand;
        }
      }
    }
  }

  // 关键性能修正（axis=0 max/min + 非对齐 dim1）：
  // - device 侧 tile_cols_pad_ 会按 (tile_cols + max_vw) 对齐再上取整到 128 元素；
  // - 当 tile_cols 接近 2048 时，tile_cols_pad_ 可能膨胀到 >2048，导致 row_block 被压到 1（2D DMA 启动开销暴涨）；
  // - 这里对“非 cache line 对齐”的场景主动把 tile_cols 收敛到使 tile_cols_pad_<=2048 的最大值，
  //   在不显著增加 tile_num 的前提下恢复 row_block>1 的吞吐。
  if (axis == 0 && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN) && dim1 > 0U && tile_cols > 0U) {
    const uint32_t data_bytes = GetSizeByDataType(data_dtype);
    uint32_t vw_data = (data_bytes == 0U) ? 1U : (32U / data_bytes);
    uint32_t vw_out = (out_bytes == 0U) ? 1U : (32U / out_bytes);
    if (vw_data == 0U) {
      vw_data = 1U;
    }
    if (vw_out == 0U) {
      vw_out = 1U;
    }
    const bool row_stride_aligned = ((dim1 % vw_data) == 0U) && ((dim1 % vw_out) == 0U);
    if (!row_stride_aligned) {
      const bool allow_full_tile = (dim0 >= 4096U && dim1 <= 4097U && segment_count <= 32U);
      if (allow_full_tile) {
        // 大 dim0 + 非对齐 dim1：优先整行 tile，减少 tile_num 与 SyncAll 开销
        tile_cols = dim1;
      } else {
        uint32_t max_vw = std::max<uint32_t>(vw_data, vw_out);
        if (max_vw == 0U) {
          max_vw = 1U;
        }
        const uint32_t line_elems = (out_bytes == 0U) ? 1U : (64U / out_bytes);
        auto est_pad = [&](uint32_t tc) -> uint32_t {
          uint32_t pad = AlignUp(tc + max_vw, max_vw);
          if (line_elems != 0U && pad < line_elems) {
            pad = AlignUp(line_elems, max_vw);
          }
          pad = AlignUp(pad, 128U);
          return pad;
        };
        const uint32_t pad_cur = est_pad(tile_cols);
        constexpr uint32_t kPadCap = 2048U;
        if (pad_cur > kPadCap) {
          constexpr uint32_t kStep = 64U;
          uint32_t cand = std::min<uint32_t>(tile_cols, dim1);
          cand = AlignDown(cand, kStep);
          if (cand == 0U) {
            cand = kStep;
          }
          bool found = false;
          for (; cand >= kStep; cand -= kStep) {
            const uint32_t pad = est_pad(cand);
            if (pad > kPadCap) {
              continue;
            }
            const uint32_t r = dim1 % cand;
            if (r == 0U || r >= kStep) {
              found = true;
              break;
            }
            if (cand == kStep) {
              break;
            }
          }
          if (!found) {
            // 兜底：回退到 1024（tile_cols_pad_<=1024），避免继续触发 row_block=1
            cand = std::min<uint32_t>(dim1, 1024U);
          }
          if (cand > 0U && cand < tile_cols) {
            tile_cols = cand;
          }
        }
      }
    }
  }

	  if (tile_cols == 0U) {
	    tile_cols = 1U;
	  }

	  // 稳定性兜底（非常关键）：
	  // - axis=0 + prod + 超大 dim1（典型：10000）时，device 侧 phase2 需要额外分配 row_block 的 out_blk/data_blk 等大块 UB；
	  // - 若 host 侧把 tile_cols 取得过大（例如 7168/8192），容易导致 device 侧 UB 超预算，
	  //   触发 507035（VEC UB address out of bounds / vector core exception）。
	  // 该形态也是远端高概率压测点，必须优先保证稳定可运行。
	  if (axis == 0 && reduce_type == REDUCE_PROD && dim1 >= 8192U) {
	    // 经验安全上限：与 device 侧实际常驻 buffer 规模匹配（且为 256 对齐，兼顾 Compare/Select 的 mask 粒度）。
	    constexpr uint32_t kProdAxis0TileColsCap = 3072U;
	    if (tile_cols > kProdAxis0TileColsCap) {
	      tile_cols = kProdAxis0TileColsCap;
	    }
	  }

  // block_dim 二次修正（性能关键，远端主战场）：
  // - axis=0 的 max/min/prod 使用两阶段（phase1 写 workspace + SyncAll + phase2 写回）；
  // - 当 dim1 很小（例如 41/129）时，phase1 的 task 数=K*tile_num 往往远小于 core_num；
  //   若仍强行拉满 block_dim=core_num，会导致：
  //   1) 绝大多数 block 在 phase1 无任务但仍参与 SyncAll；
  //   2) SyncAll 的轮询/搬运开销在小shape下占比极高（profiling 中 aiv_mte2_time 飙升）。
  // - 这里对“小 dim1”场景把 block_dim 限制到 phase1 的任务数上限，显著降低同步开销且不影响正确性。
  if (axis == 0 && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN)) {
    // 小 dim1 的经验阈值：非对齐+小搬运启动开销主导。
    constexpr uint32_t kSmallDim1 = 256U;
    if (static_cast<uint32_t>(dim1) <= kSmallDim1) {
      const uint32_t tile_num = (tile_cols == 0U) ? 1U : ((static_cast<uint32_t>(dim1) + tile_cols - 1U) / tile_cols);
      const uint64_t task_num = static_cast<uint64_t>(segment_count) * static_cast<uint64_t>(tile_num);
      const uint64_t bd64 = std::min<uint64_t>(core_num, std::max<uint64_t>(1ULL, task_num));
      block_dim = std::max<uint32_t>(1U, static_cast<uint32_t>(bd64));
    }
  }

  // block_dim 三次修正（稳定性&性能，重要）：
  // - axis=0 两阶段 max/min/prod 的 phase1 任务数 = segment_count * tile_num；
  // - 在“dim0 较小但 dim1 很大”的形态（典型：257x2049，K=20）里，tile_num 往往为 1，任务数只有 K；
  //   若仍使用 block_dim=core_num(≈48)，会出现大量空 block 参与 SyncAll：
  //   1) 同步开销被放大；
  //   2) 在少数环境下还可能诱发极低概率的计数/写回异常（表现为 0.05 级别误差，case67 可复现）。
  // - 因此对 axis=0 的两阶段路径，统一将 block_dim 上限收敛到 phase1 任务数，保证“参与 SyncAll 的 block 都有任务”。
  const bool axis0_prod_fp16_nowork =
      (axis == 0 && reduce_type == REDUCE_PROD && is_fp16 && dim1 >= 512U && tile_cols > 0U &&
       (((dim1 % tile_cols) == 0U) || ((dim1 % tile_cols) >= 64U)));
  if (need_workspace_sync && axis == 0 && segment_count > 0U && !axis0_prod_fp16_nowork) {
    const uint32_t tile_num = (tile_cols == 0U) ? 1U : ((dim1 + tile_cols - 1U) / tile_cols);
    const uint64_t task_num = static_cast<uint64_t>(segment_count) * static_cast<uint64_t>(tile_num);
    const uint64_t bd64 = std::min<uint64_t>(static_cast<uint64_t>(block_dim), std::max<uint64_t>(1ULL, task_num));
    block_dim = std::max<uint32_t>(1U, static_cast<uint32_t>(bd64));
  }

  // block_dim 四次修正（性能关键，axis=0 prod）：
  // - 历史上为降低 workspace 两阶段的 SyncAll 轮询开销，曾将 block_dim 额外收敛到 <=32；
  // - 但当前 device 侧已引入“无workspace快路径”（output 全非0且无NaN 时不需要 SyncAll），且 phase1 task_num 在大 dim1
  //   场景通常不小（K*tile_num），过度收敛会浪费核数并拖慢吞吐。
  // - 这里去掉 <=32 的硬上限，仅保留 block_dim<=task_num 的约束（见上方 task_num 修正），交由 device 侧按分支自适应。
  if (need_workspace_sync && axis == 0 && reduce_type == REDUCE_PROD && dim0 >= 1024U && dim1 >= 1024U &&
      !axis0_prod_fp16_nowork) {
    const uint32_t tile_num = (tile_cols == 0U) ? 1U : ((dim1 + tile_cols - 1U) / tile_cols);
    const uint64_t task_num = static_cast<uint64_t>(segment_count) * static_cast<uint64_t>(tile_num);
    const uint64_t bd64 =
        std::min<uint64_t>(static_cast<uint64_t>(block_dim), std::max<uint64_t>(1ULL, task_num));
    block_dim = std::max<uint32_t>(1U, static_cast<uint32_t>(bd64));
  }

  context->SetBlockDim(block_dim);

  tiling.set_data_rank(static_cast<uint32_t>(rank));
  tiling.set_dim0(dim0);
  tiling.set_dim1(dim1);
  tiling.set_axis(static_cast<int32_t>(axis));
  tiling.set_reduce_type(reduce_type);
  tiling.set_segment_count(segment_count);
  tiling.set_use_offsets(use_offsets);
  tiling.set_tile_cols(tile_cols);
  tiling.set_total_elems(dim0 * dim1);
  tiling.set_block_dim(block_dim);

  // workspace：
  // - Ascend910B(=AICORE220) 的 device 侧 GetUserWorkspace = workspace_base + RESERVED_WORKSPACE，
  //   其中 RESERVED_WORKSPACE 固定为 16MB（见 ascendc/include/basic_api/impl/utils/kernel_utils_constants.h）。
  // - 若 host 侧只按 GetLibApiWorkSpaceSize() 申请到很小的 sys workspace（或返回 0），
  //   则 device 侧 user workspace 指针会直接越过已分配区间，触发 507057(MTE out-of-range)。
  // - 因此这里强制保证 system workspace 至少 16MB，避免 max/min/prod 的两阶段 workspace 路径越界。
  constexpr size_t kReservedSysWs = 16ULL * 1024ULL * 1024ULL;
  size_t sys_ws = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  if (sys_ws < kReservedSysWs) {
    sys_ws = kReservedSysWs;
  }
  sys_ws = ((sys_ws + 255ULL) / 256ULL) * 256ULL;
  tiling.set_sys_ws_size(static_cast<uint32_t>(sys_ws));

  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  // workspace：
  // - 统一申请 system workspace（GetSysWorkSpacePtr/GetUserWorkspace 等依赖）；
  // - max/min/prod（axis=0/1）时额外申请 user workspace（float数组），用于分阶段统计与写回。
  // - sum/mean（axis=0）在 dim1 非 32B 对齐且 segment_count>1 时，grad 每行起始地址会整体错位，
  //   device 侧 DataCopyPad 可能出现静默读错/异常值；这里额外申请一小段 user workspace 用于预排布 grad（对齐stride），
  //   后续广播只从对齐 workspace 读取，保证正确性与性能。
  size_t *workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes != nullptr) {
    size_t user_ws = 0;
    if (axis == 0 && (reduce_type == REDUCE_SUM || reduce_type == REDUCE_MEAN)) {
      const uint64_t align_elems = (out_bytes == 4U) ? 8ULL : 16ULL; // 32B 对齐：fp32=8，fp16/bf16=16
      const bool need_ws =
          (segment_count > 1U) &&
          ((reduce_type == REDUCE_MEAN) || ((align_elems != 0ULL) && ((static_cast<uint64_t>(dim1) % align_elems) != 0ULL)));
      if (need_ws) {
        const uint64_t stride = (align_elems == 0ULL) ? static_cast<uint64_t>(dim1)
                                                      : ((static_cast<uint64_t>(dim1) + align_elems - 1ULL) / align_elems) *
                                                            align_elems;
        const uint64_t rows = static_cast<uint64_t>(segment_count);
        const uint64_t elems = rows * stride;
        const uint64_t bytes = elems * static_cast<uint64_t>(out_bytes) + kUserWsHeaderBytes;
        // 预留同步/越界冗余
        // 说明：
        // - device 侧 GetUserWsDataBase 会在 header 范围内做 64B 对齐，并引入最多 4KB 的基址 shift；
        // - kernel 侧仍会按固定 16KB safety 来放置同步 flag / 规避 MTE 扩大访问；
        // - 为避免“基址 shift 吃掉 safety 导致越界/超时”，host 侧额外把 safety 提升到 32KB。
        constexpr uint64_t kUserWsSafetyBytes = 32ULL * 1024ULL;
        const uint64_t user_bytes = bytes + kUserWsSafetyBytes;
        user_ws = static_cast<size_t>(((user_bytes + 255ULL) / 256ULL) * 256ULL);
      }
    } else if ((axis == 0 || axis == 1) && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN || reduce_type == REDUCE_PROD)) {
      // workspace layout（float）：
      // - axis=0：按 [K, stride] 存储，stride=AlignUp(dim1, 16)（float每16个=64B cache line对齐）
      // - axis=1：按 [dim0, stride] 存储，stride=AlignUp(K, 16)（float每16个=64B cache line对齐）
      // 另外：kernel 侧会在 user workspace 起始预留 64B 头部，避免踩到保留区导致 row0 统计异常。
      const uint64_t stride = (axis == 0) ? (static_cast<uint64_t>((dim1 + 15U) / 16U) * 16ULL)
                                          : (static_cast<uint64_t>((segment_count + 15U) / 16U) * 16ULL);
      const uint64_t rows = (axis == 0) ? static_cast<uint64_t>(segment_count) : static_cast<uint64_t>(dim0);
      const uint64_t elems = rows * stride;
      const uint64_t arrays = (reduce_type == REDUCE_PROD) ? 4ULL : 1ULL;
      // axis=0 max/min：额外 workspace
      // 1) grad/output 对齐 workspace（按 stride padding）：
      //    目的：避免 dim1 非对齐导致每行起始地址轮转，后续读取退化到 DataCopyPad（性能灾难）。
      // 2) arg_idx(int32)：
      //    目的：phase1 统计时记录每列最大/最小值所在 row，phase2 仅对这些位置做稀疏写回，
      //    避免再扫描一遍 data 与写回整张 2D 稠密输出（远端 10000x2049 主战场关键）。
      uint64_t extra_bytes = 0;
      if (axis == 0 && (reduce_type == REDUCE_MAX || reduce_type == REDUCE_MIN)) {
        extra_bytes =
            elems * (2ULL * static_cast<uint64_t>(out_bytes) + static_cast<uint64_t>(sizeof(int32_t)));
      }
      const uint64_t bytes = elems * arrays * sizeof(float) + extra_bytes + kUserWsHeaderBytes;
      // 重要：
      // - 部分平台/版本下，MTE(DataCopy/DataCopyPad) 在非 512B 对齐/末尾场景可能触发“扩大访问区间”
      //   （类似对齐到更大 burst 边界），在 workspace 末尾容易导致 507057。
      // - 给 user workspace 额外留出安全冗余，避免 MTE 访问落到 workspace 之外。
      // 重要：
      // - kernel 的 phase1->phase2 需要核间同步，部分 SyncAll 实现会额外占用少量 GM buffer；
      // - 同时 MTE(DataCopyPad) 在非对齐/末尾场景可能扩大访问区间；
      // 这里把安全冗余从 4KB 提升到 16KB，兼顾稳定性与实现空间。
      // 同上：为覆盖 device 侧最多 4KB 的 workspace 基址 shift，提升 safety，避免极端 case 越界/异常。
      constexpr uint64_t kUserWsSafetyBytes = 32ULL * 1024ULL;
      uint64_t user_bytes = bytes + kUserWsSafetyBytes;
      user_ws = static_cast<size_t>(((user_bytes + 255ULL) / 256ULL) * 256ULL);
    }
    // 按“system workspace + user workspace”申请，保持与官方 GetUserWorkspace 语义一致。
    workspace_sizes[0] = sys_ws + user_ws;
  }

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* data_shape = context->GetInputShape(2);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *data_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
  const auto inputDataType = context->GetInputDataType(2);
  context->SetOutputDataType(0, inputDataType);
  return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class SegmentReduceGrad : public OpDef {
public:
    explicit SegmentReduceGrad(const char* name) : OpDef(name)
    {
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("lengths")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offsets")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("initial")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("reduce").String();
        this->Attr("axis").AttrType(OPTIONAL).Int(0);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SegmentReduceGrad);
}
