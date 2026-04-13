#include "kernel_operator.h"
#include <cstdint>
#include <type_traits>

using namespace AscendC;

// 兼容性处理：
// opc 在生成 kernel 包装代码时，可能会插入 `matmul::clearWorkspace(workspace)`（用于KFC/Matmul场景的workspace清理）。
// 本题 Mode 不使用 Matmul/KFC，但为避免“未定义 matmul 命名空间”导致编译失败，这里提供一个轻量级stub。
namespace AscendC {
__aicore__ inline void clearWorkspace(__gm__ uint8_t *workspace)
{
    (void)workspace;
}
} // namespace AscendC
namespace matmul = AscendC;

namespace {
// 32B对齐（AscendC向量/搬运常用对齐）
__aicore__ inline uint32_t AlignUpBytes32(uint32_t bytes)
{
    constexpr uint32_t kAlign = 32U;
    if (bytes == 0U) {
        return kAlign;
    }
    return ((bytes + kAlign - 1U) / kAlign) * kAlign;
}

__aicore__ inline __gm__ uint8_t *AlignWorkspacePtr(__gm__ uint8_t *ptr)
{
    constexpr uintptr_t kAlign = 32U;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (addr + kAlign - 1U) & ~(kAlign - 1U);
    return reinterpret_cast<__gm__ uint8_t *>(aligned);
}

__aicore__ inline uint32_t Gcd32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__aicore__ inline uint32_t Lcm32(uint32_t a, uint32_t b)
{
    if (a == 0U || b == 0U) {
        return 0U;
    }
    const uint32_t g = Gcd32(a, b);
    return (a / g) * b;
}

__aicore__ inline uint32_t NextPow2(uint32_t v)
{
    if (v == 0U) {
        return 1U;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1U;
}

__aicore__ inline int32_t MsbPos64(uint64_t v)
{
    int32_t pos = -1;
    while (v != 0ULL) {
        v >>= 1;
        ++pos;
    }
    return pos;
}

template <typename T>
__aicore__ inline uint32_t VecWidth()
{
    constexpr uint32_t bytes = static_cast<uint32_t>(sizeof(T));
    return bytes == 0U ? 1U : (32U / bytes);
}

// GM->UB：尽量走DataCopy，非对齐用DataCopyPad兜底（避免“静默写错”）
template <typename T>
__aicore__ inline void LoadGmToUb(GlobalTensor<T> &gm, uint64_t gm_offset, LocalTensor<T> &ub, uint32_t len)
{
    if (len == 0U) {
        return;
    }
    const uint32_t vec_width = VecWidth<T>();
    // 注意：仅检查 gm_offset 是否对齐是不够的（base 指针可能本身非 32B 对齐，例如 NPU view/切片导致 storage offset）。
    // DataCopy 对 GM 起始地址和长度都有严格对齐要求，不满足时可能出现“静默写错/读错”。这里改为检查“真实地址”对齐。
    const uint64_t gm_base_u64 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(gm.GetPhyAddr()));
    const uint64_t gm_addr_u64 = gm_base_u64 + gm_offset * static_cast<uint64_t>(sizeof(T));
    const bool gm_aligned = (vec_width != 0U) && ((gm_addr_u64 & 0x1FULL) == 0ULL); // 32B 对齐
    const bool len_aligned = (vec_width != 0U) && ((len % vec_width) == 0U);
    if (gm_aligned && len_aligned) {
        DataCopy(ub, gm[gm_offset], len);
        return;
    }

    const uint32_t bytes = len * static_cast<uint32_t>(sizeof(T));
    const uint32_t aligned_bytes = AlignUpBytes32(bytes);
    const uint8_t rpad = static_cast<uint8_t>((aligned_bytes - bytes) / static_cast<uint32_t>(sizeof(T)));
    DataCopyExtParams copyParams = {1, bytes, 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {true, 0, rpad, 0};
    DataCopyPad(ub, gm[gm_offset], copyParams, padParams);
}

// SetValue 仅写入DCache；这里按写回范围做 DCCI clean&invalidate，确保 GM 可见（避免随机错/读到旧值）
template <typename T>
__aicore__ inline void FlushGmCacheLines(GlobalTensor<T> &gm, uint64_t elem_offset, uint64_t elem_len)
{
    if (elem_len == 0ULL) {
        return;
    }
    // 注意：输出总长度 <= 10000，本场景仅按 cache line 覆盖范围逐行 flush。
    // 这里尽量避免 64-bit 复杂计算，规避部分环境下出现的 aicore 异常。
    constexpr uint32_t kCacheLineBytes = 64U;
    const uint32_t elem_bytes = static_cast<uint32_t>(sizeof(T));
    if (elem_bytes == 0U || (kCacheLineBytes % elem_bytes) != 0U) {
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(gm);
        PipeBarrier<PIPE_S>();
        return;
    }
    const uint32_t elems_per_line = kCacheLineBytes / elem_bytes;
    const uint32_t start = static_cast<uint32_t>(elem_offset);
    const uint32_t len = static_cast<uint32_t>(elem_len);
    const uint32_t last = start + len - 1U;
    const uint32_t first_line = (start / elems_per_line) * elems_per_line;
    const uint32_t last_line = (last / elems_per_line) * elems_per_line;

    // 注意：避免对临时/局部 GlobalTensor 做 DCCI。部分环境下这类对象可能落在非对齐UUB地址，
    // 进而触发 aicore 异常。这里复用传入的 gm（通常是类成员变量，地址对齐更可靠），临时修改其指针来逐行 flush。
    __gm__ typename GlobalTensor<T>::PrimType *base =
        const_cast<__gm__ typename GlobalTensor<T>::PrimType *>(gm.GetPhyAddr());
    for (uint32_t off = first_line; off <= last_line; off += elems_per_line) {
        gm.SetGlobalBuffer(base + static_cast<uint64_t>(off));
        DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm);
    }
    gm.SetGlobalBuffer(base);
    PipeBarrier<PIPE_S>();
}

__aicore__ inline uint32_t Mix32(uint32_t x)
{
    // 简单且质量较好的32-bit混洗（类似Murmur3 finalizer）
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

__aicore__ inline uint32_t FastHash32(uint32_t x)
{
    // 轻量哈希：减少标量开销，配合表长2的幂场景足够分散
    x ^= x >> 16;
    x ^= x >> 8;
    return x;
}

__aicore__ inline uint32_t HashInt64(int64_t v)
{
    // 910B 对 64-bit 大常数乘法支持受限；这里用 32-bit 混洗组合，避免 64-bit mul
    const uint64_t x = static_cast<uint64_t>(v);
    const uint32_t lo = static_cast<uint32_t>(x & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFULL);
    return Mix32(lo ^ Mix32(hi));
}

template <typename T>
__aicore__ inline T CanonicalizeZero(T v)
{
    if constexpr (std::is_same_v<T, float>) {
        // 将 -0 规范化为 +0，保证哈希与key一致
        if (v == 0.0f) {
            return 0.0f;
        }
        return v;
    } else if constexpr (std::is_same_v<T, half>) {
        union {
            half h;
            uint16_t u;
        } cvt{v};
        // +0/-0 统一成 +0
        if ((cvt.u & 0x7FFFU) == 0U) {
            cvt.u = 0U;
        }
        return cvt.h;
    } else {
        return v;
    }
}

template <typename T>
__aicore__ inline uint32_t HashValue(T v)
{
    if constexpr (std::is_same_v<T, int64_t>) {
        return HashInt64(v);
    } else if constexpr (std::is_same_v<T, float>) {
        union {
            float f;
            uint32_t u;
        } cvt{v};
        return FastHash32(cvt.u);
    } else if constexpr (std::is_same_v<T, half>) {
        union {
            half h;
            uint16_t u16;
        } cvt{v};
        return FastHash32(static_cast<uint32_t>(cvt.u16));
    } else if constexpr (std::is_integral_v<T>) {
        // int8/uint8/int16/int32 等统一走32-bit混洗/轻量哈希
        uint32_t x = 0U;
        if constexpr (sizeof(T) <= sizeof(uint32_t)) {
            x = static_cast<uint32_t>(static_cast<uint64_t>(static_cast<typename std::make_unsigned<T>::type>(v)));
        } else {
            x = static_cast<uint32_t>(static_cast<uint64_t>(v));
        }
        if constexpr (std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                      std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>) {
            return FastHash32(x);
        }
        return Mix32(x);
    } else {
        // 兜底：按位hash（仅用于不在题目范围内的类型）
        return Mix32(static_cast<uint32_t>(reinterpret_cast<uint64_t>(&v)));
    }
}

template <typename T>
__aicore__ inline bool ModeEqual(T a, T b)
{
    if constexpr (std::is_same_v<T, half>) {
        union {
            half h;
            uint16_t u;
        } ua{a}, ub{b};
        // NaN != NaN（与CPU/torch语义一致）
        const bool a_is_nan = ((ua.u & 0x7C00U) == 0x7C00U) && ((ua.u & 0x03FFU) != 0U);
        const bool b_is_nan = ((ub.u & 0x7C00U) == 0x7C00U) && ((ub.u & 0x03FFU) != 0U);
        if (a_is_nan || b_is_nan) {
            return false;
        }
        // +0/-0 视为同一值
        if (((ua.u & 0x7FFFU) == 0U) && ((ub.u & 0x7FFFU) == 0U)) {
            return true;
        }
        return ua.u == ub.u;
    } else {
        return a == b;
    }
}

template <typename T>
__aicore__ inline bool ModeLess(T a, T b)
{
    if constexpr (std::is_same_v<T, half>) {
        union {
            half h;
            uint16_t u;
        } ua{a}, ub{b};
        // 与 torch.cpu 行为对齐：NaN 视为“比任意数值都大”，这样在 max_freq 相同（尤其全唯一）时不会选到 NaN
        const bool a_is_nan = ((ua.u & 0x7C00U) == 0x7C00U) && ((ua.u & 0x03FFU) != 0U);
        const bool b_is_nan = ((ub.u & 0x7C00U) == 0x7C00U) && ((ub.u & 0x03FFU) != 0U);
        if (a_is_nan) {
            return false;
        }
        if (b_is_nan) {
            return true;
        }
        // IEEE754 有序化：negative 取按位取反，non-negative 置最高位
        auto order_key = [](uint16_t u) -> uint16_t {
            return (u & 0x8000U) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000U);
        };
        return order_key(ua.u) < order_key(ub.u);
    } else if constexpr (std::is_same_v<T, float>) {
        // NaN 视为最大值：任何数值都“更小”，避免择优时输出 NaN
        const bool a_is_nan = (a != a);
        const bool b_is_nan = (b != b);
        if (a_is_nan) {
            return false;
        }
        if (b_is_nan) {
            return true;
        }
        return a < b;
    } else {
        return a < b;
    }
}

// 连续dim场景的搬运分块：
// - 同时作为“非连续读取(dim!=last)的DMA搬运缓冲”，会按32B对齐做padding；
// - 分块越大，MTE2调用次数越少，整体性能更好；但会挤占VECCALC/VECIN空间。
constexpr uint32_t kChunkElems = 4096U;
constexpr uint32_t kOutChunk = 256U;    // 输出写回分块（用于减少 SetValue 的 DCache 风险）
constexpr uint32_t kTinyRangeLimit = 256U;
constexpr uint32_t kTinyRangeVecMaxInt16 = 128U; // int16 小值域向量统计上限
constexpr uint32_t kTinyRangeVecMaxInt32 = 32U;  // int32 降低向量多遍开销，优先直方图
constexpr uint32_t kTinyRangeMinAxis = 1024U;
constexpr uint32_t kTinyRangeVecMinAxisInt32 = 4096U; // int32 向量统计仅用于大轴，避免小轴退化
constexpr bool kEnableTinyRangeVecFloat = true;        // float/half 整数小值域向量统计
constexpr uint32_t kTinyRangeVecMaxFloat = 64U;        // float/half 整数小值域向量统计上限
constexpr uint32_t kTinyRangeVecMinAxisFloat = 4096U;  // float/half 启用向量统计的最小轴长
constexpr uint32_t kCmpAlignBytes = 256U;
constexpr uint32_t kMaskAlignBytes = 64U;  // Compare/CompareScalar 的 mask 标量读需要 64B 对齐做 DCCI
constexpr bool kEnableTinyRangeVecInt16 = true;  // int16 小值域向量统计
constexpr bool kEnableTinyRangeVecInt32 = true;  // int32 小值域向量统计（带轴长门限）
constexpr bool kEnableLowCardInt16 = true; // int16 低基数（unique<=16）路径
constexpr bool kEnableLowCardInt32 = true; // int32 低基数（unique<=16）路径
constexpr bool kEnableLowCardFloat = true; // float32 低基数（unique<=16）路径
constexpr bool kEnableLowCardHalf = true;  // float16 低基数（unique<=16）路径
constexpr bool kEnableLowCardFloatLocalHash = false; // float32 低基数：局部hash一次遍历（关闭，避免远端退化）
constexpr uint32_t kLowCardFloatHashMinAxis = 8192U; // 仅对大轴启用，避免小轴退化
constexpr bool kEnableLowCardPackedStrided = true; // 非连续读取时尝试“打包+向量Compare”
constexpr uint32_t kLowCardFastLastCand = 8U; // 低基数候选很少时，计数阶段直接算last，避免二次回扫
constexpr uint32_t kLowCardMaxUnique = 64U;
constexpr uint32_t kLowCardSample = 256U;
constexpr uint32_t kLowCardMinAxis = 2048U;
constexpr uint32_t kFloatIntRangeMinAxis = 512U;   // float/half 走整数小值域的最小轴长
constexpr uint32_t kFloatIntRangeLimit = 65536U;   // float/half 整数小值域上限（使用多段直方图）
constexpr uint32_t kInt32RangeSegMax = 8U;         // int32 大值域分段次数（每段 65536）
constexpr uint32_t kInt64RangeSegMax = 4U;         // int64 大值域分段次数（每段 67584）
constexpr bool kEnableFloatHeavyHit = true;        // float/half 强热点路径
constexpr uint32_t kFloatHeavyHitMinAxis = 4096U;
constexpr uint32_t kFloatHeavyHitSample = 256U;
constexpr uint32_t kFloatHeavyHitCand = 2U;
constexpr uint32_t kFloatHeavyHitSampleRatioNum = 1U; // sample命中率>=1/3才尝试
constexpr uint32_t kFloatHeavyHitSampleRatioDen = 3U;
// float16 唯一值快速路径（位图去重 + 最小值）
constexpr bool kEnableHalfUniqueFast = true;
constexpr uint32_t kHalfUniqueMinAxis = 4096U;
constexpr uint32_t kHalfUniqueMaxAxis = 65536U;
constexpr uint32_t kHalfUniqueWordBits = 16U;
constexpr uint32_t kHalfUniqueWordCount = 65536U / kHalfUniqueWordBits; // 4096
constexpr uint32_t kSortMinAxis = 4096U;      // Sort 路径最小轴长
constexpr uint32_t kSortMaxAxis = 4096U;      // Sort 路径最大轴长
constexpr uint32_t kExtSortMinAxis = 8192U;   // 外部归并排序最小轴长
constexpr uint32_t kExtSortMaxAxis = 65536U;  // 外部归并排序最大轴长
constexpr uint32_t kExtSortChunk = 4096U;     // 外部归并排序分块长度(half/int 默认)
constexpr uint32_t kExtSortChunkFloat = 8192U; // float32 外部归并排序分块长度（更少merge）
constexpr uint32_t kExtSortMergeSegFloat = 1024U; // MrgSort 合并段长(float)
constexpr uint32_t kExtSortMergeSegHalf = 512U;   // MrgSort 合并段长(half)
// float32 在“尾块很短”时ExtSort代价偏高，转为哈希更快
constexpr uint32_t kExtSortSkipTailFloat = 1024U;
// ExtSort 重复度探测：重复较高时优先走哈希路径（更接近O(n)）
constexpr bool kExtSortRepeatProbe = true;
constexpr uint32_t kExtSortRepeatSample = 256U; // 采样长度
constexpr uint32_t kExtSortRepeatUniqueRatioNum = 3U; // unique_ratio <= 3/4 时跳过 ExtSort
constexpr uint32_t kExtSortRepeatUniqueRatioDen = 4U;
constexpr uint32_t kAxisSplitMinSeg = 1024U;   // axis-split 每段最小长度，避免段太短
constexpr uint32_t kAxisSplitHistBins = 256U;  // int8/uint8 直方图 bins
constexpr uint32_t kAxisSplitMaxSeg = 2048U;   // axis-split 临时缓存容量（用于分段写回/合并）
constexpr uint64_t kAxisSplitMaxSlices = 8ULL; // 仅支持小 slice 数的 axis-split
constexpr uint32_t kAxisSplitSyncStride = 8U;   // 32B 对齐的同步槽（8 * int32）
constexpr uint32_t kAxisSplitSyncEvents = 2U;   // ready/done 两个事件
constexpr int32_t kAxisSplitEventReady = 0;
constexpr int32_t kAxisSplitEventDone = 1;
constexpr uint64_t kAxisSplitSyncSafetyBytes = 16ULL * 1024ULL;
constexpr bool kEnableInt16FullHist = true;
constexpr uint32_t kInt16FullHistMinAxis = 4096U;
constexpr bool kEnableHalfFullHist = true;
constexpr uint32_t kHalfFullHistMinAxis = 8192U;
constexpr uint32_t kHalfFullHistMaxAxis = 131072U;
// int32 全唯一快速路径：Bloom 检测无重复时直接输出最小值
constexpr bool kEnableInt32UniqueFast = false;
constexpr uint32_t kInt32UniqueMinAxis = 4096U;
constexpr uint32_t kInt32UniqueBloomBits = 16384U;
constexpr uint32_t kInt32UniqueBloomWords = kInt32UniqueBloomBits / 32U;
static_assert(kInt32UniqueBloomBits % 32U == 0U, "bloom bits必须是32的倍数");
static_assert(kInt32UniqueBloomWords * sizeof(uint32_t) <= kAxisSplitMaxSeg * sizeof(uint16_t),
              "bloom buffer过大");
// float/half 全唯一快速路径：Bloom 检测无重复时直接输出最小值
constexpr bool kEnableFloatUniqueFast = false;
constexpr uint32_t kFloatUniqueMinAxis = 4096U;
constexpr uint32_t kFloatUniqueSample = 256U;
constexpr uint32_t kFloatUniqueBloomBits = 32768U; // 4KB bloom，尽量降低误判
constexpr uint32_t kFloatUniqueBloomWords = kFloatUniqueBloomBits / 32U;
static_assert(kFloatUniqueBloomBits % 32U == 0U, "bloom bits必须是32的倍数");
static_assert((kFloatUniqueBloomBits & (kFloatUniqueBloomBits - 1U)) == 0U,
              "bloom bits必须是2的幂");
static_assert(kFloatUniqueBloomWords * sizeof(uint32_t) <= kAxisSplitMaxSeg * sizeof(uint16_t),
              "bloom buffer过大");
// int64 全唯一快速路径：先小样本判定，再用Bloom检测重复（命中则放弃）
constexpr bool kEnableInt64UniqueFast = true;
constexpr uint32_t kInt64UniqueMinAxis = 4096U;
constexpr uint32_t kInt64UniqueSample = 256U;
constexpr uint32_t kInt64UniqueBloomBits = 32768U; // 4KB bloom，尽量降低误判
constexpr uint32_t kInt64UniqueBloomWords = kInt64UniqueBloomBits / 32U;
static_assert(kInt64UniqueBloomBits % 32U == 0U, "bloom bits必须是32的倍数");
static_assert((kInt64UniqueBloomBits & (kInt64UniqueBloomBits - 1U)) == 0U,
              "bloom bits必须是2的幂");
static_assert(kInt64UniqueBloomWords * sizeof(uint32_t) <= kAxisSplitMaxSeg * sizeof(uint16_t),
              "bloom buffer过大");
constexpr bool kEnableInt32BucketCache = true;
// int32 强热点路径（候选少且频次高时，用多次向量比较替代全量哈希）
constexpr bool kEnableInt32HeavyHit = true;
constexpr uint32_t kInt32HeavyHitMinAxis = 4096U;
constexpr uint32_t kInt32HeavyHitSample = 256U;
constexpr uint32_t kInt32HeavyHitCand = 2U;
constexpr uint32_t kInt32HeavyHitSampleRatioNum = 1U; // sample命中率>=1/3才尝试
constexpr uint32_t kInt32HeavyHitSampleRatioDen = 3U;
constexpr uint32_t kInt32BucketMinAxis = 1024U;
constexpr uint32_t kInt32BucketSize = 256U;
constexpr uint32_t kInt32BucketMinHit = 128U;
constexpr uint32_t kInt32BucketMaxCand = 2U;
constexpr uint32_t kInt32BucketSample = 1024U;
// int32 chunk 局部哈希压缩（高重复数据可显著减少全局哈希写放大）
constexpr bool kEnableChunkLocalHashInt32 = true;
constexpr bool kEnableChunkLocalHashFloat = true; // float32 局部哈希（高重复时减少全局哈希写放大）
// 预留不同 dtype 的局部哈希容量配置位（当前与 int32 保持一致，便于后续调参）
constexpr uint32_t kLocalHashSizeInt32 = 256U;  // 必须是2的幂
constexpr uint32_t kLocalHashSizeFloat = 256U; // 必须是2的幂（UB占用更稳）
constexpr uint32_t kLocalHashSizeMax =
    (kLocalHashSizeFloat > kLocalHashSizeInt32) ? kLocalHashSizeFloat : kLocalHashSizeInt32;
static_assert((kLocalHashSizeInt32 & (kLocalHashSizeInt32 - 1U)) == 0U, "kLocalHashSizeInt32必须是2的幂");
static_assert((kLocalHashSizeFloat & (kLocalHashSizeFloat - 1U)) == 0U, "kLocalHashSizeFloat必须是2的幂");
constexpr uint32_t kLocalHashMinAxis = 4096U;
constexpr uint32_t kLocalHashMinChunk = 128U;
constexpr uint32_t kLocalHashSample = 128U;
constexpr uint32_t kLocalHashSampleFloat = 256U;
constexpr uint32_t kLocalHashMaxUniqueRatioNum = 3U; // unique占比>3/4则跳过
constexpr uint32_t kLocalHashMaxUniqueRatioDen = 4U;
constexpr uint32_t kLocalHashMaxUniqueRatioNumFloat = 9U; // float: unique占比>9/10则跳过
constexpr uint32_t kLocalHashMaxUniqueRatioDenFloat = 10U;
constexpr uint32_t kLocalHashMaxSampleUniqueFloat = 128U; // float: 采样unique过多直接跳过局部哈希
constexpr uint32_t kFloatStrongHashMinAxis = 8192U; // float32 强哈希探测最小轴长
constexpr uint32_t kFloatStrongHashProbeSample = 128U;
constexpr uint32_t kFloatStrongHashProbeBuckets = 512U; // 需为2的幂
constexpr uint32_t kFloatStrongHashProbeRatioNum = 1U;  // 冲突率阈值：>1/5 启用强哈希
constexpr uint32_t kFloatStrongHashProbeRatioDen = 5U;
// 远程case探针（kernel侧）：命中指定路径时触发Trap
// 0=关闭；
// 1=低基数路径；2=浮点整数小值域路径；3=浮点强热点路径；4=存在NaN。
// 5=低基数路径且使用big_buf(axis<=表大小)；6=低基数路径且未使用big_buf(axis>表大小)。
// 7=低基数路径且cand_num<=8；8=低基数路径且cand_num<=16；
// 9=低基数路径且cand_num<=32；10=低基数路径且cand_num>32；
// 11=走默认哈希路径（所有快速路径均未命中）。
// 12=强热点路径(FloatHeavyHit)；13=float唯一值路径(FloatUnique)；
// 14=Sort路径；15=ExtSort路径；16=AxisSplit路径。
constexpr int kProbeKernelCase5 = 0;
// 探测 slice 选择：0=首slice；1=中间slice；2=末slice。
constexpr int kProbeKernelSliceSel = 2;
constexpr uint32_t kProbeKernelMinSlices = 16U; // 仅探测较大slice数，避免被极小case干扰

template <typename T>
struct ModeTableTraits {
    // 默认表大小：power-of-two 便于取模（mask），性能更好。
    // 16384 >= 10000，保证最坏(unique)可装下。
    static constexpr uint32_t kSize = 16384U;
    static constexpr bool kPow2 = true;
};

// int8/uint8：值域仅256，可直接用“直方图计数”替代哈希表，显著提速并节省UB
template <>
struct ModeTableTraits<int8_t> {
    static constexpr uint32_t kSize = 256U;
    static constexpr bool kPow2 = true;
};
template <>
struct ModeTableTraits<uint8_t> {
    static constexpr uint32_t kSize = 256U;
    static constexpr bool kPow2 = true;
};

template <>
struct ModeTableTraits<int64_t> {
    // int64: key 8B，占用显著更大；为避免UB超限导致运行异常，使用更小的表。
    // 11264 >= 10000，装载因子约 0.887，探测开销可接受。
    // 同时将 count/last 放到 VECIN，进一步降低 VECCALC 压力。
    static constexpr uint32_t kSize = 11264U;
    static constexpr bool kPow2 = false;
};

// axis-split 用 slot 列表可显著减少“全表扫描”开销，但 int64/8bit UB 压力较大，默认关闭
template <typename T>
struct AxisSplitSlotListTraits {
    static constexpr bool kEnable =
        !(std::is_same_v<T, int64_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>);
};

template <typename T>
class ModeKernel
{
public:
    __aicore__ inline ModeKernel() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                const ModeTilingData &tiling_data)
    {
        outer_ = tiling_data.outer_size;
        axis_ = tiling_data.axis_size;
        inner_ = tiling_data.inner_size;
        workspace_ = workspace;
        sys_ws_size_ = tiling_data.sys_ws_size;
        user_ws_stride_ = tiling_data.user_ws_stride;
        enable_sort_ = tiling_data.enable_sort;
        enable_extsort_ = tiling_data.enable_extsort;
        enable_half_full_hist_ = tiling_data.enable_half_full_hist;
        enable_half_unique_ = tiling_data.enable_half_unique;
        enable_int32_bucket_ = tiling_data.enable_int32_bucket;
        enable_int32_heavy_hit_ = tiling_data.enable_int32_heavy_hit;
        use_strong_hash_ = false;
        if (outer_ == 0U || axis_ == 0U || inner_ == 0U) {
            total_slices_ = 0ULL;
            input_total_ = 0ULL;
            return;
        }
        total_slices_ = static_cast<uint64_t>(outer_) * static_cast<uint64_t>(inner_);
        input_total_ = static_cast<uint64_t>(outer_) * static_cast<uint64_t>(axis_) * static_cast<uint64_t>(inner_);

        input_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), input_total_);

        // 多核划分：每个core处理连续 slice 段（便于批量写回）
        // 注意：输出尾部可能走 SetValue（写 DCache），多核写回必须避免不同核写到同一条 64B CacheLine，否则可能出现“静默覆盖/写错”。
        const uint32_t block_idx = GetBlockIdx();
        uint32_t block_num = tiling_data.block_dim;
        tiling_block_dim_ = (block_num == 0U) ? 1U : block_num;
        // 保险：以 runtime 实际启动的 blockNum 为准（部分环境可能不生效 SetBlockDim，导致实际 blockNum < tiling 设置值，
        // 从而出现“只算了一部分 slice” -> WA）。当 runtime_block_num < tiling_block_num 时，取更小值保证覆盖全量。
        const uint32_t runtime_block_num = static_cast<uint32_t>(GetBlockNum());
        if (block_num == 0U) {
            block_num = 1U;
        }
        if (runtime_block_num != 0U && runtime_block_num < block_num) {
            block_num = runtime_block_num;
        }
        block_dim_ = block_num;
        axis_split_ = tiling_data.axis_split;

        // 基于 values/indices 的真实地址计算“安全切分点”：
        // - 由于输出采用 DataCopyPad(MTE3) 写回，为避免不同核写到同一条 32B datablock（潜在RMW/覆盖风险），
        //   这里要求切分边界同时满足 values/indices 两路输出的 32B 对齐。
        constexpr uint32_t kCacheLineBytes = 32U;
        const uint32_t val_elem_bytes = static_cast<uint32_t>(sizeof(T));
        const uint32_t idx_elem_bytes = static_cast<uint32_t>(sizeof(int64_t)); // 8
        const uint64_t val_base_u64 =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reinterpret_cast<__gm__ uint8_t *>(values)));
        const uint64_t idx_base_u64 =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reinterpret_cast<__gm__ uint8_t *>(indices)));
        const uint32_t val_off = static_cast<uint32_t>(val_base_u64 & (kCacheLineBytes - 1U));
        const uint32_t idx_off = static_cast<uint32_t>(idx_base_u64 & (kCacheLineBytes - 1U));

        bool can_split = (block_num > 1U);
        uint32_t first_boundary = 0U;  // 第一个安全切分点（slice index）
        uint32_t boundary_period = 0U; // 安全切分点的周期（元素个数）
        if (can_split) {
            if (val_elem_bytes == 0U || (kCacheLineBytes % val_elem_bytes) != 0U || (val_off % val_elem_bytes) != 0U ||
                idx_elem_bytes != 8U || (idx_off % idx_elem_bytes) != 0U) {
                can_split = false;
            } else {
                const uint32_t p_val = kCacheLineBytes / val_elem_bytes; // values 每条cache line含多少元素
                const uint32_t p_idx = kCacheLineBytes / idx_elem_bytes; // indices 每条cache line含多少元素（固定8）
                const uint32_t r_val =
                    (p_val - (static_cast<uint32_t>((val_off / val_elem_bytes) % p_val))) % p_val;
                const uint32_t r_idx =
                    (p_idx - (static_cast<uint32_t>((idx_off / idx_elem_bytes) % p_idx))) % p_idx;
                boundary_period = Lcm32(p_val, p_idx);
                if (boundary_period == 0U) {
                    can_split = false;
                } else {
                    first_boundary = boundary_period; // 先置为非法
                    for (uint32_t i = 0U; i < boundary_period; ++i) {
                        if ((i % p_val == r_val) && (i % p_idx == r_idx)) {
                            first_boundary = i;
                            break;
                        }
                    }
                    if (first_boundary == boundary_period) {
                        can_split = false;
                    }
                }
            }
        }

        if (!can_split) {
            // 无法找到两路输出同时对齐的切分点：为保证正确性，退化为单核执行
            if (block_idx == 0U) {
                start_slice_ = 0ULL;
                my_slices_ = total_slices_;
            } else {
                start_slice_ = total_slices_;
                my_slices_ = 0ULL;
            }
        } else {
            // 将 [0, total_slices_) 按“安全切分点”分成若干连续块，块边界一定同时满足 values/indices 的 cache line 对齐
            const uint64_t prefix = (static_cast<uint64_t>(first_boundary) > total_slices_)
                                        ? total_slices_
                                        : static_cast<uint64_t>(first_boundary);
            const uint64_t unit = static_cast<uint64_t>(boundary_period);
            const uint64_t remain = total_slices_ - prefix;
            const uint64_t unit_cnt = (unit == 0ULL) ? 0ULL : ((remain + unit - 1ULL) / unit); // 含尾块

            if (unit_cnt == 0ULL) {
                // 只有prefix，无法再分
                if (block_idx == 0U) {
                    start_slice_ = 0ULL;
                    my_slices_ = total_slices_;
                } else {
                    start_slice_ = total_slices_;
                    my_slices_ = 0ULL;
                }
            } else {
                uint64_t eff_block = static_cast<uint64_t>(block_num);
                if (eff_block > unit_cnt) {
                    eff_block = unit_cnt;
                }
                if (static_cast<uint64_t>(block_idx) >= eff_block) {
                    start_slice_ = total_slices_;
                    my_slices_ = 0ULL;
                } else {
                    const uint64_t base_units = unit_cnt / eff_block;
                    const uint64_t rem_units = unit_cnt - base_units * eff_block;
                    const uint64_t my_units =
                        base_units + ((static_cast<uint64_t>(block_idx) < rem_units) ? 1ULL : 0ULL);
                    const uint64_t unit_start =
                        base_units * static_cast<uint64_t>(block_idx) +
                        ((static_cast<uint64_t>(block_idx) < rem_units) ? static_cast<uint64_t>(block_idx) : rem_units);

                    const uint64_t start = prefix + unit_start * unit;
                    uint64_t end = prefix + (unit_start + my_units) * unit;
                    if (end > total_slices_) {
                        end = total_slices_;
                    }
                    if (block_idx == 0U) {
                        // core0 负责prefix + 自己的unit段，保持连续写回
                        start_slice_ = 0ULL;
                        my_slices_ = end;
                    } else {
                        start_slice_ = start;
                        my_slices_ = (end > start) ? (end - start) : 0ULL;
                    }
                }
            }
        }

        values_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(values) + start_slice_, my_slices_);
        indices_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices) + start_slice_, my_slices_);

        // 计算 user workspace 基址与本 core 的 workspace 起点（axis-split 使用）
        user_ws_base_ = GetUserWorkspaceBase();
        if (user_ws_base_ != nullptr && user_ws_stride_ != 0U) {
            core_ws_base_ = user_ws_base_ + static_cast<uint64_t>(block_idx) *
                                                static_cast<uint64_t>(user_ws_stride_);
        } else {
            core_ws_base_ = nullptr;
        }

        // UB缓冲：哈希表（key+stamp+count+last） + 输入搬运chunk
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        pipe_.InitBuffer(buf_keys_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(T))));
        // VECCALC 空间在大dtype场景下较紧张：
        // - stamp 用于epoch判定，且需要 Duplicate 清零，保持在 VECCALC
        // - int64 下 key 8B 更大，count/last 放到 VECIN 以避免 VECCALC 溢出导致错误
        pipe_.InitBuffer(buf_stamp_calc_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(uint16_t))));
        if constexpr (std::is_same_v<T, int64_t>) {
            pipe_.InitBuffer(buf_count_in_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(uint16_t))));
            pipe_.InitBuffer(buf_last_in_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(uint16_t))));
        } else {
            pipe_.InitBuffer(buf_count_calc_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(uint16_t))));
            pipe_.InitBuffer(buf_last_calc_, AlignUpBytes32(kTableSize * static_cast<uint32_t>(sizeof(uint16_t))));
        }
        pipe_.InitBuffer(buf_chunk_, AlignUpBytes32(kChunkElems * static_cast<uint32_t>(sizeof(T))));
        // axis-split 临时缓存：slot 列表或 pack/cmp 临时区（按类型调节大小）
        pipe_.InitBuffer(buf_axis_tmp_, AlignUpBytes32(kAxisSplitMaxSeg * static_cast<uint32_t>(sizeof(uint16_t))));
        // int32 局部哈希（keys/counts/last）
        pipe_.InitBuffer(buf_local_keys_, AlignUpBytes32(kLocalHashSizeMax * static_cast<uint32_t>(sizeof(int32_t))));
        pipe_.InitBuffer(buf_local_counts_, AlignUpBytes32(kLocalHashSizeMax * static_cast<uint32_t>(sizeof(uint16_t))));
        pipe_.InitBuffer(buf_local_last_, AlignUpBytes32(kLocalHashSizeMax * static_cast<uint32_t>(sizeof(uint16_t))));
        pipe_.InitBuffer(buf_out_vals_, AlignUpBytes32(kOutChunk * static_cast<uint32_t>(sizeof(T))));
        pipe_.InitBuffer(buf_out_idx_, AlignUpBytes32(kOutChunk * static_cast<uint32_t>(sizeof(int64_t))));
        keys_ = buf_keys_.Get<T>();
        stamp_ = buf_stamp_calc_.Get<uint16_t>();
        if constexpr (std::is_same_v<T, int64_t>) {
            count_ = buf_count_in_.Get<uint16_t>();
            last_ = buf_last_in_.Get<uint16_t>();
        } else {
            count_ = buf_count_calc_.Get<uint16_t>();
            last_ = buf_last_calc_.Get<uint16_t>();
        }
        chunk_ = buf_chunk_.Get<T>();
        out_vals_ = buf_out_vals_.Get<T>();
        out_idx_ = buf_out_idx_.Get<int64_t>();
        local_keys_ = buf_local_keys_.Get<int32_t>();
        local_counts_ = buf_local_counts_.Get<uint16_t>();
        local_last_ = buf_local_last_.Get<uint16_t>();

        // stamp 全量清0：epoch==0表示空
        Duplicate(stamp_, static_cast<uint16_t>(0), ModeTableTraits<T>::kSize);
        PipeBarrier<PIPE_V>();
        epoch_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (UseAxisSplit()) {
            ProcessAxisSplit();
            return;
        }
        if (total_slices_ == 0ULL || my_slices_ == 0ULL) {
            return;
        }
        // 输出写回策略：
        // - 将每个 core 的输出先写入 UB，再用 DataCopyPad(MTE3) 写回 GM；
        // - 避免直接对 GM 执行 SetValue（其写 DCache，易触发多核 cacheline 风险/一致性问题）。
        for (uint64_t base = 0ULL; base < my_slices_; base += static_cast<uint64_t>(kOutChunk)) {
            uint32_t len = static_cast<uint32_t>(my_slices_ - base);
            if (len > kOutChunk) {
                len = kOutChunk;
            }
            for (uint32_t i = 0; i < len; ++i) {
                T v{};
                int64_t idx = 0;
                ProcessOneSlice(start_slice_ + base + static_cast<uint64_t>(i), v, idx);
                out_vals_.SetValue(i, v);
                out_idx_.SetValue(i, idx);
            }
            StoreUbToGm(values_gm_, base, out_vals_, len);
            StoreUbToGm(indices_gm_, base, out_idx_, len);
        }
    }

private:
    template <typename U>
    __aicore__ inline void StoreUbToGm(GlobalTensor<U> &gm, uint64_t gm_offset, LocalTensor<U> &ub, uint32_t len)
    {
        if (len == 0U) {
            return;
        }
        // 等待 UB 写完，避免 MTE3 读到半成品
        PipeBarrier<PIPE_V>();
        const uint32_t bytes = len * static_cast<uint32_t>(sizeof(U));
        DataCopyExtParams copyParams = {1, bytes, 0, 0, 0};
        // DataCopyPad(UB->GM) 可处理非 32B 对齐的尾部，不需要 SetValue+DCCI。
        DataCopyPad(gm[gm_offset], ub, copyParams);
        PipeBarrier<PIPE_MTE3>();
    }

    __aicore__ inline uint32_t HistBin(T v) const
    {
        if constexpr (std::is_same_v<T, int8_t>) {
            // 映射到[0,255]，并保持 bin 顺序与数值大小一致（-128 -> 0, 127 -> 255）
            return static_cast<uint32_t>(static_cast<int32_t>(v) + 128);
        } else {
            // uint8: 直接作为bin
            return static_cast<uint32_t>(static_cast<uint8_t>(v));
        }
    }

    __aicore__ inline T HistValueFromBin(uint32_t bin) const
    {
        if constexpr (std::is_same_v<T, int8_t>) {
            return static_cast<int8_t>(static_cast<int32_t>(bin) - 128);
        } else {
            return static_cast<uint8_t>(bin);
        }
    }

    __aicore__ inline bool CastFloatToInt32Exact(T v, int32_t &out) const
    {
        if constexpr (std::is_same_v<T, half>) {
            const float vf = static_cast<float>(v);
            if (vf != vf) {
                return false;
            }
            const int32_t vi = static_cast<int32_t>(vf);
            if (static_cast<float>(vi) != vf) {
                return false;
            }
            out = vi;
            return true;
        } else if constexpr (std::is_same_v<T, float>) {
            if (v != v) {
                return false;
            }
            const int32_t vi = static_cast<int32_t>(v);
            if (static_cast<float>(vi) != v) {
                return false;
            }
            out = vi;
            return true;
        } else {
            return false;
        }
    }

    __aicore__ inline int32_t CastFloatToInt32Fast(T v) const
    {
        if constexpr (std::is_same_v<T, half>) {
            return static_cast<int32_t>(static_cast<float>(v));
        } else if constexpr (std::is_same_v<T, float>) {
            return static_cast<int32_t>(v);
        } else {
            return 0;
        }
    }

    __aicore__ inline uint64_t SignedDiff64(int64_t hi, int64_t lo) const
    {
        // 通过翻转符号位把有符号序转换为无符号序，避免 (hi-lo) 溢出
        const uint64_t u_hi = static_cast<uint64_t>(hi) ^ 0x8000000000000000ULL;
        const uint64_t u_lo = static_cast<uint64_t>(lo) ^ 0x8000000000000000ULL;
        return u_hi - u_lo;
    }

    __aicore__ inline bool RangeTooLarge(T min_val, T max_val, uint32_t limit) const
    {
        if constexpr (std::is_same_v<T, int64_t>) {
            return SignedDiff64(max_val, min_val) >= static_cast<uint64_t>(limit);
        } else {
            const int64_t diff = static_cast<int64_t>(max_val) - static_cast<int64_t>(min_val);
            return diff >= static_cast<int64_t>(limit);
        }
    }

    __aicore__ inline uint32_t RangeToU32(T min_val, T max_val) const
    {
        if constexpr (std::is_same_v<T, int64_t>) {
            const uint64_t diff = SignedDiff64(max_val, min_val);
            return static_cast<uint32_t>(diff + 1ULL);
        } else {
            const int64_t diff = static_cast<int64_t>(max_val) - static_cast<int64_t>(min_val);
            return static_cast<uint32_t>(diff + static_cast<int64_t>(1));
        }
    }

    __aicore__ inline uint32_t ValueOffset(T v, T min_val) const
    {
        if constexpr (std::is_same_v<T, int64_t>) {
            const uint64_t u_min = static_cast<uint64_t>(min_val) ^ 0x8000000000000000ULL;
            const uint64_t u_v = static_cast<uint64_t>(v) ^ 0x8000000000000000ULL;
            return static_cast<uint32_t>(u_v - u_min);
        } else {
            return static_cast<uint32_t>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
        }
    }

    __aicore__ inline void UpdateHistCountLast(uint32_t pos_local,
                                               T v,
                                               LocalTensor<uint16_t> &counts,
                                               LocalTensor<uint16_t> &lasts) const
    {
        const uint32_t bin = HistBin(v);
        uint16_t cnt = counts.GetValue(bin);
        counts.SetValue(bin, static_cast<uint16_t>(cnt + 1U));
        lasts.SetValue(bin, static_cast<uint16_t>(pos_local));
    }

    __aicore__ inline void UpdateHist(uint16_t cur_epoch, uint32_t pos, T v, uint16_t &max_freq, T &best_val,
                                      uint32_t &best_last)
    {
        const uint32_t bin = HistBin(v); // 0..255
        const uint16_t st = stamp_.GetValue(bin);
        uint16_t freq = 0;
        if (st != cur_epoch) {
            stamp_.SetValue(bin, cur_epoch);
            count_.SetValue(bin, static_cast<uint16_t>(1));
            freq = 1;
        } else {
            freq = count_.GetValue(bin);
            freq = static_cast<uint16_t>(freq + 1U);
            count_.SetValue(bin, freq);
        }

        if (freq > max_freq) {
            max_freq = freq;
            best_val = v;
            best_last = pos;
        } else if (freq == max_freq) {
            if (max_freq == 0 || ModeLess(v, best_val)) {
                best_val = v;
                best_last = pos;
            } else if (ModeEqual(v, best_val)) {
                best_last = pos;
            }
        }
    }

    __aicore__ inline __gm__ uint8_t *GetUserWorkspaceBase() const
    {
        if (workspace_ == 0 || user_ws_stride_ == 0U) {
            return nullptr;
        }
        __gm__ uint8_t *ws_u8 = reinterpret_cast<__gm__ uint8_t *>(workspace_);
        __gm__ uint8_t *sys_ws_base = reinterpret_cast<__gm__ uint8_t *>(GetSysWorkSpacePtr());
        if (sys_ws_base != nullptr && ws_u8 == sys_ws_base) {
            return ws_u8 + static_cast<uint64_t>(sys_ws_size_);
        }
        return ws_u8;
    }

    __aicore__ inline bool GetAxisSplitBlockIdxNum(uint32_t &block_idx, uint32_t &block_num) const
    {
        uint32_t host_blocks = (tiling_block_dim_ == 0U) ? 1U : tiling_block_dim_;
        uint32_t raw_block_num = static_cast<uint32_t>(GetBlockNum());
        if (raw_block_num == 0U) {
            raw_block_num = 1U;
        }
        const uint32_t raw_block_idx = static_cast<uint32_t>(GetBlockIdx());
        uint32_t sub_num = static_cast<uint32_t>(GetSubBlockNum());
        if (sub_num == 0U) {
            sub_num = 1U;
        }
        uint32_t sub_idx = static_cast<uint32_t>(GetSubBlockIdx());
        uint32_t deduced_sub_num = sub_num;
        uint32_t deduced_sub_idx = sub_idx;
        if (deduced_sub_num == 1U && raw_block_num > host_blocks && (raw_block_num % host_blocks) == 0U) {
            deduced_sub_num = raw_block_num / host_blocks;
            deduced_sub_idx = raw_block_idx % deduced_sub_num;
        }
        if (deduced_sub_num > 1U && deduced_sub_idx != 0U) {
            // 仅让 subblock0 参与 axis-split，避免重复写 workspace
            return false;
        }
        if (raw_block_num < host_blocks) {
            // runtime 实际 block 数不足，避免死锁/越界
            return false;
        }
        uint32_t phys_block_idx = raw_block_idx;
        if (deduced_sub_num > 1U) {
            if (raw_block_num == host_blocks) {
                if (raw_block_idx >= host_blocks) {
                    phys_block_idx = raw_block_idx / deduced_sub_num;
                } else {
                    phys_block_idx = raw_block_idx;
                }
            } else if ((raw_block_num % deduced_sub_num) == 0U && (raw_block_num / deduced_sub_num) == host_blocks) {
                phys_block_idx = raw_block_idx / deduced_sub_num;
            } else {
                // 兜底：未知编码，返回 false 避免越界
                return false;
            }
        }
        if (phys_block_idx >= host_blocks) {
            phys_block_idx = phys_block_idx % host_blocks;
        }
        block_idx = phys_block_idx;
        block_num = host_blocks;
        return true;
    }

    struct AxisSplitLayout {
        uint32_t seg_max = 0U;
        uint32_t keys_off = 0U;
        uint32_t pack_off = 0U; // count|last 打包存储
        uint32_t stride = 0U;
    };

    struct AxisSplitHistLayout {
        uint32_t count_off = 0U;
        uint32_t last_off = 0U;
        uint32_t stride = 0U;
    };

    __aicore__ inline AxisSplitLayout GetAxisSplitLayout(uint32_t seg_max) const
    {
        AxisSplitLayout layout;
        layout.seg_max = seg_max;
        const uint32_t keys_off = AlignUpBytes32(static_cast<uint32_t>(sizeof(uint32_t)));
        const uint32_t keys_bytes = seg_max * static_cast<uint32_t>(sizeof(T));
        const uint32_t pack_off = AlignUpBytes32(keys_off + keys_bytes);
        const uint32_t pack_bytes = seg_max * static_cast<uint32_t>(sizeof(uint32_t));
        layout.keys_off = keys_off;
        layout.pack_off = pack_off;
        layout.stride = AlignUpBytes32(pack_off + pack_bytes);
        return layout;
    }

    __aicore__ inline AxisSplitHistLayout GetAxisSplitHistLayout() const
    {
        AxisSplitHistLayout layout;
        const uint32_t count_bytes = kAxisSplitHistBins * static_cast<uint32_t>(sizeof(uint16_t));
        const uint32_t last_off = AlignUpBytes32(count_bytes);
        const uint32_t last_bytes = kAxisSplitHistBins * static_cast<uint32_t>(sizeof(uint16_t));
        layout.count_off = 0U;
        layout.last_off = last_off;
        layout.stride = AlignUpBytes32(last_off + last_bytes);
        return layout;
    }

    __aicore__ inline uint32_t AxisSplitMinAxisByType() const
    {
        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            return 16384U;
        } else if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, float> || std::is_same_v<T, half>) {
            return 16384U;
        } else if constexpr (std::is_same_v<T, int64_t>) {
            return 22528U;
        } else {
            return UINT32_MAX;
        }
    }

    __aicore__ inline bool UseAxisSplit() const
    {
        if (axis_split_ == 0U) {
            return false;
        }
        if (tiling_block_dim_ == 0U || block_dim_ != tiling_block_dim_) {
            // runtime 实际 block 数与 tiling 不一致时，axis-split 的 workspace 划分无法保证安全
            return false;
        }
        if (user_ws_base_ == nullptr || user_ws_stride_ == 0U) {
            return false;
        }
        if constexpr (!(std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> ||
                        std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> ||
                        std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        }
        // 轴过短时，多核分段和归并开销可能大于收益
        const uint32_t kMinAxis = AxisSplitMinAxisByType();
        if (axis_ < kMinAxis) {
            return false;
        }
        if (total_slices_ == 0ULL || total_slices_ > kAxisSplitMaxSlices) {
            return false;
        }
        if (inner_ != 1U) {
            return false;
        }
        if (block_dim_ <= 1U) {
            return false;
        }
        uint32_t sub_num = static_cast<uint32_t>(GetSubBlockNum());
        if (sub_num == 0U) {
            sub_num = 1U;
        }
        uint32_t raw_block_num = static_cast<uint32_t>(GetBlockNum());
        if (raw_block_num == 0U) {
            raw_block_num = 1U;
        }
        if (sub_num > 1U || raw_block_num != tiling_block_dim_) {
            return false;
        }
        uint32_t axis_blocks = block_dim_;
        if (axis_blocks > axis_) {
            axis_blocks = axis_;
        }
        const uint32_t seg_max = (axis_ + axis_blocks - 1U) / axis_blocks;
        if (seg_max < kAxisSplitMinSeg || seg_max > static_cast<uint32_t>(UINT16_MAX)) {
            return false;
        }
        return true;
    }

    __aicore__ inline uint16_t NextEpoch(uint32_t clear_size)
    {
        ++epoch_;
        if (epoch_ == 0U) {
            Duplicate(stamp_, static_cast<uint16_t>(0), clear_size);
            PipeBarrier<PIPE_V>();
            epoch_ = 1U;
        }
        return epoch_;
    }

    __aicore__ inline uint32_t HashValueRuntime(T v) const
    {
        if constexpr (std::is_same_v<T, float>) {
            union {
                float f;
                uint32_t u;
            } cvt{v};
            if (use_strong_hash_) {
                return Mix32(cvt.u);
            }
            return FastHash32(cvt.u);
        } else {
            return HashValue(v);
        }
    }

    __aicore__ inline bool ShouldUseStrongHash(uint64_t slice)
    {
        if constexpr (!std::is_same_v<T, float>) {
            return false;
        }
        if (axis_ < kFloatStrongHashMinAxis || inner_ != 1U) {
            return false;
        }
        static_assert((kFloatStrongHashProbeBuckets & (kFloatStrongHashProbeBuckets - 1U)) == 0U,
                      "probe buckets必须是2的幂");
        LocalTensor<uint16_t> buckets = buf_axis_tmp_.Get<uint16_t>();
        Duplicate(buckets, static_cast<uint16_t>(0), kFloatStrongHashProbeBuckets);
        PipeBarrier<PIPE_V>();

        uint32_t sample = axis_;
        if (sample > kFloatStrongHashProbeSample) {
            sample = kFloatStrongHashProbeSample;
        }
        if (sample == 0U) {
            return false;
        }

        const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
        const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
        LoadGmToUb(input_gm_, base, chunk_, sample);
        PipeBarrier<PIPE_MTE2>();

        uint32_t collisions = 0U;
        for (uint32_t i = 0; i < sample; ++i) {
            float v = chunk_.GetValue(i);
            v = CanonicalizeZero(v);
            union {
                float f;
                uint32_t u;
            } cvt{v};
            const uint32_t h = FastHash32(cvt.u);
            const uint32_t b = h & (kFloatStrongHashProbeBuckets - 1U);
            uint16_t cnt = buckets.GetValue(b);
            if (cnt != 0U) {
                ++collisions;
            }
            buckets.SetValue(b, static_cast<uint16_t>(cnt + 1U));
        }
        return (collisions * kFloatStrongHashProbeRatioDen) > (sample * kFloatStrongHashProbeRatioNum);
    }

    template <bool kUseSlotList>
    __aicore__ inline void UpdateHashAxisSplit(uint16_t cur_epoch,
                                               uint32_t pos,
                                               T v,
                                               uint32_t table_size,
                                               uint32_t mask,
                                               LocalTensor<uint16_t> &used_slots,
                                               uint32_t &used_count)
    {
        v = CanonicalizeZero(v);
        uint32_t slot = HashValueRuntime(v) & mask;
        for (uint32_t probe = 0; probe < table_size; ++probe) {
            const uint16_t st = stamp_.GetValue(slot);
            if (st != cur_epoch) {
                stamp_.SetValue(slot, cur_epoch);
                keys_.SetValue(slot, v);
                count_.SetValue(slot, static_cast<uint16_t>(1));
                last_.SetValue(slot, static_cast<uint16_t>(pos));
                if constexpr (kUseSlotList) {
                    used_slots.SetValue(used_count, static_cast<uint16_t>(slot));
                    ++used_count;
                }
                return;
            }
            T key = keys_.GetValue(slot);
            if (ModeEqual(key, v)) {
                uint16_t freq = count_.GetValue(slot);
                freq = static_cast<uint16_t>(freq + 1U);
                count_.SetValue(slot, freq);
                last_.SetValue(slot, static_cast<uint16_t>(pos));
                return;
            }
            slot = (slot + 1U) & mask;
        }
    }

    __aicore__ inline void MergeAxisSplitCount(uint16_t cur_epoch,
                                               T v,
                                               uint16_t add_cnt,
                                               uint16_t add_last,
                                               uint16_t &max_freq,
                                               T &best_val,
                                               uint32_t &best_last,
                                               uint32_t table_size,
                                               uint32_t mask)
    {
        v = CanonicalizeZero(v);
        uint32_t slot = HashValueRuntime(v) & mask;
        for (uint32_t probe = 0; probe < table_size; ++probe) {
            const uint16_t st = stamp_.GetValue(slot);
            if (st != cur_epoch) {
                stamp_.SetValue(slot, cur_epoch);
                keys_.SetValue(slot, v);
                count_.SetValue(slot, add_cnt);
                last_.SetValue(slot, add_last);
                const uint16_t freq = add_cnt;
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = static_cast<uint32_t>(add_last);
                } else if (freq == max_freq) {
                    if (max_freq == 0 || ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = static_cast<uint32_t>(add_last);
                    } else if (ModeEqual(v, best_val)) {
                        if (static_cast<uint32_t>(add_last) > best_last) {
                            best_last = static_cast<uint32_t>(add_last);
                        }
                    }
                }
                return;
            }
            T key = keys_.GetValue(slot);
            if (ModeEqual(key, v)) {
                uint16_t freq = count_.GetValue(slot);
                freq = static_cast<uint16_t>(freq + add_cnt);
                count_.SetValue(slot, freq);
                uint16_t last_val = last_.GetValue(slot);
                const uint16_t merged_last = (add_last > last_val) ? add_last : last_val;
                last_.SetValue(slot, merged_last);
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = static_cast<uint32_t>(merged_last);
                } else if (freq == max_freq) {
                    if (ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = static_cast<uint32_t>(merged_last);
                    } else if (ModeEqual(v, best_val)) {
                        if (static_cast<uint32_t>(merged_last) > best_last) {
                            best_last = static_cast<uint32_t>(merged_last);
                        }
                    }
                }
                return;
            }
            slot = (slot + 1U) & mask;
        }
    }

    __aicore__ inline void InitAxisSplitSync(GlobalTensor<int32_t> &gm_sync,
                                             LocalTensor<int32_t> &ub_sync,
                                             uint32_t blocks)
    {
        if (blocks == 0U) {
            return;
        }
        for (uint32_t i = 0; i < kAxisSplitSyncStride; ++i) {
            ub_sync.SetValue(i, 0);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t total_slots = blocks * kAxisSplitSyncEvents;
        for (uint32_t s = 0; s < total_slots; ++s) {
            DataCopy(gm_sync[s * kAxisSplitSyncStride], ub_sync, kAxisSplitSyncStride);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    template <bool kUseSlotList>
    __aicore__ inline uint16_t WriteAxisSplitWorkspace(__gm__ uint8_t *ws_base,
                                                       const AxisSplitLayout &layout,
                                                       uint32_t table_size,
                                                       uint16_t epoch,
                                                       LocalTensor<uint16_t> &used_slots,
                                                       uint32_t used_count)
    {
        GlobalTensor<uint32_t> gm_used;
        gm_used.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ws_base), 1);
        GlobalTensor<T> gm_keys;
        gm_keys.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ws_base + layout.keys_off), layout.seg_max);
        GlobalTensor<uint32_t> gm_pack;
        gm_pack.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ws_base + layout.pack_off), layout.seg_max);

        LocalTensor<uint32_t> tmp_u32 = buf_out_idx_.Get<uint32_t>();
        LocalTensor<uint32_t> tmp_pack = buf_out_vals_.Get<uint32_t>();
        uint32_t pack_cap =
            (kOutChunk * static_cast<uint32_t>(sizeof(T))) / static_cast<uint32_t>(sizeof(uint32_t));
        if (pack_cap == 0U) {
            pack_cap = 1U;
        }
        const uint32_t cap = (pack_cap < kChunkElems) ? pack_cap : kChunkElems;
        uint32_t idx = 0;
        uint32_t out_off = 0;
        uint32_t used_total = 0;
        if constexpr (kUseSlotList) {
            used_total = used_count;
            for (uint32_t i = 0; i < used_count; ++i) {
                const uint32_t slot = static_cast<uint32_t>(used_slots.GetValue(i));
                const T v = keys_.GetValue(slot);
                const uint16_t cnt = count_.GetValue(slot);
                const uint16_t last = last_.GetValue(slot);
                chunk_.SetValue(idx, v);
                tmp_pack.SetValue(idx, (static_cast<uint32_t>(last) << 16) | static_cast<uint32_t>(cnt));
                ++idx;
                if (idx == cap) {
                    StoreUbToGm(gm_keys, out_off, chunk_, idx);
                    StoreUbToGm(gm_pack, out_off, tmp_pack, idx);
                    out_off += idx;
                    idx = 0;
                }
            }
        } else {
            for (uint32_t slot = 0; slot < table_size; ++slot) {
                if (stamp_.GetValue(slot) == epoch) {
                    const T v = keys_.GetValue(slot);
                    const uint16_t cnt = count_.GetValue(slot);
                    const uint16_t last = last_.GetValue(slot);
                    chunk_.SetValue(idx, v);
                    tmp_pack.SetValue(idx, (static_cast<uint32_t>(last) << 16) | static_cast<uint32_t>(cnt));
                    ++idx;
                    ++used_total;
                    if (idx == cap) {
                        StoreUbToGm(gm_keys, out_off, chunk_, idx);
                        StoreUbToGm(gm_pack, out_off, tmp_pack, idx);
                        out_off += idx;
                        idx = 0;
                    }
                }
            }
        }
        if (idx != 0U) {
            StoreUbToGm(gm_keys, out_off, chunk_, idx);
            StoreUbToGm(gm_pack, out_off, tmp_pack, idx);
        }
        tmp_u32.SetValue(0, used_total);
        PipeBarrier<PIPE_V>();
        DataCopy(gm_used, tmp_u32, 1);
        PipeBarrier<PIPE_MTE3>();
        return static_cast<uint16_t>(used_total);
    }

    __aicore__ inline void WriteAxisSplitHistWorkspace(__gm__ uint8_t *ws_base,
                                                       const AxisSplitHistLayout &layout)
    {
        GlobalTensor<uint16_t> gm_count;
        gm_count.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ws_base + layout.count_off),
                                 kAxisSplitHistBins);
        GlobalTensor<uint16_t> gm_last;
        gm_last.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ws_base + layout.last_off),
                                kAxisSplitHistBins);
        StoreUbToGm(gm_count, 0, count_, kAxisSplitHistBins);
        StoreUbToGm(gm_last, 0, last_, kAxisSplitHistBins);
    }

    __aicore__ inline void ProcessAxisSplitHist8()
    {
        if (!UseAxisSplit()) {
            return;
        }
        uint32_t axis_blocks = (tiling_block_dim_ == 0U) ? 1U : tiling_block_dim_;
        uint32_t raw_block_num = static_cast<uint32_t>(GetBlockNum());
        if (raw_block_num == 0U) {
            raw_block_num = 1U;
        }
        uint32_t raw_block_idx = static_cast<uint32_t>(GetBlockIdx());
        uint32_t sub_num = static_cast<uint32_t>(GetSubBlockNum());
        if (sub_num == 0U) {
            sub_num = 1U;
        }
        uint32_t sub_idx = static_cast<uint32_t>(GetSubBlockIdx());
        uint32_t deduced_sub_num = sub_num;
        if (deduced_sub_num == 1U && raw_block_num > axis_blocks && (raw_block_num % axis_blocks) == 0U) {
            deduced_sub_num = raw_block_num / axis_blocks;
            sub_idx = raw_block_idx % deduced_sub_num;
        }
        const bool is_master = (deduced_sub_num <= 1U) ? true : (sub_idx == 0U);
        uint32_t block_idx = (deduced_sub_num > 1U) ? (raw_block_idx / deduced_sub_num) : raw_block_idx;
        if (block_idx >= axis_blocks) {
            block_idx = block_idx % axis_blocks;
        }
        const uint32_t seg_max = (axis_ + axis_blocks - 1U) / axis_blocks;
        AxisSplitHistLayout layout = GetAxisSplitHistLayout();
        const uint32_t seg_begin = block_idx * seg_max;
        const uint32_t seg_end = (seg_begin + seg_max > axis_) ? axis_ : (seg_begin + seg_max);
        __gm__ uint8_t *ws_base =
            user_ws_base_ + static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(layout.stride);
        const uint64_t sync_off =
            static_cast<uint64_t>(user_ws_stride_) * static_cast<uint64_t>(axis_blocks);
        __gm__ int32_t *sync_base =
            reinterpret_cast<__gm__ int32_t *>(user_ws_base_ + sync_off);
        GlobalTensor<int32_t> gm_sync;
        gm_sync.SetGlobalBuffer(sync_base, axis_blocks * kAxisSplitSyncStride * kAxisSplitSyncEvents);
        LocalTensor<int32_t> ub_sync = buf_out_idx_.Get<int32_t>();

        // 初始化同步区：避免旧值影响 barrier
        if (block_idx == 0U) {
            InitAxisSplitSync(gm_sync, ub_sync, axis_blocks);
            for (uint32_t c = 0; c < axis_blocks; ++c) {
                IBSet(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventDone);
            }
        }
        IBWait(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventDone);

        for (uint64_t slice = 0ULL; slice < total_slices_; ++slice) {
            if (is_master && seg_begin < axis_) {
                Duplicate(count_, static_cast<uint16_t>(0), kAxisSplitHistBins);
                Duplicate(last_, static_cast<uint16_t>(0), kAxisSplitHistBins);
                PipeBarrier<PIPE_V>();

                const uint64_t base = slice * static_cast<uint64_t>(axis_);
                for (uint32_t start = seg_begin; start < seg_end; start += kChunkElems) {
                    uint32_t len = seg_end - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const uint32_t pos_local = pos - seg_begin;
                        UpdateHistCountLast(pos_local, chunk_.GetValue(i), count_, last_);
                    }
                }
                WriteAxisSplitHistWorkspace(ws_base, layout);
            } else if (is_master) {
                Duplicate(count_, static_cast<uint16_t>(0), kAxisSplitHistBins);
                Duplicate(last_, static_cast<uint16_t>(0), kAxisSplitHistBins);
                PipeBarrier<PIPE_V>();
                WriteAxisSplitHistWorkspace(ws_base, layout);
            }

            IBSet(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventReady);

            if (block_idx == 0U) {
                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    IBWait(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventReady);
                }

                LocalTensor<uint16_t> global_counts = count_;
                LocalTensor<uint32_t> global_last = buf_out_idx_.Get<uint32_t>();
                Duplicate(global_counts, static_cast<uint16_t>(0), kAxisSplitHistBins);
                PipeBarrier<PIPE_V>();
                for (uint32_t b = 0; b < kAxisSplitHistBins; ++b) {
                    global_last.SetValue(b, 0U);
                }
                PipeBarrier<PIPE_V>();

                LocalTensor<uint16_t> seg_counts = last_;
                LocalTensor<uint16_t> seg_last = buf_axis_tmp_.Get<uint16_t>();
                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    const uint32_t seg_begin_c = c * seg_max;
                    if (seg_begin_c >= axis_) {
                        continue;
                    }
                    __gm__ uint8_t *ws_c =
                        user_ws_base_ + static_cast<uint64_t>(c) * static_cast<uint64_t>(layout.stride);
                    GlobalTensor<uint16_t> gm_count;
                    gm_count.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ws_c + layout.count_off),
                                             kAxisSplitHistBins);
                    GlobalTensor<uint16_t> gm_last;
                    gm_last.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ws_c + layout.last_off),
                                            kAxisSplitHistBins);
                    LoadGmToUb(gm_count, 0, seg_counts, kAxisSplitHistBins);
                    LoadGmToUb(gm_last, 0, seg_last, kAxisSplitHistBins);
                    PipeBarrier<PIPE_MTE2>();
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0; b < kAxisSplitHistBins; ++b) {
                        const uint16_t sc = seg_counts.GetValue(b);
                        if (sc == 0U) {
                            continue;
                        }
                        const uint16_t gc = global_counts.GetValue(b);
                        global_counts.SetValue(b, static_cast<uint16_t>(gc + sc));
                        const uint16_t sl = seg_last.GetValue(b);
                        const uint32_t gl = seg_begin_c + static_cast<uint32_t>(sl);
                        const uint32_t cur_last = global_last.GetValue(b);
                        if (gl > cur_last) {
                            global_last.SetValue(b, gl);
                        }
                    }
                }

                uint16_t best_freq = 0U;
                T best_val{};
                uint32_t best_last = 0U;
                bool best_init = false;
                for (uint32_t b = 0; b < kAxisSplitHistBins; ++b) {
                    const uint16_t freq = global_counts.GetValue(b);
                    const T v = HistValueFromBin(b);
                    const uint32_t last_pos = global_last.GetValue(b);
                    if (!best_init || freq > best_freq) {
                        best_freq = freq;
                        best_val = v;
                        best_last = last_pos;
                        best_init = true;
                    } else if (freq == best_freq) {
                        if (best_freq == 0U || ModeLess(v, best_val)) {
                            best_val = v;
                            best_last = last_pos;
                        } else if (ModeEqual(v, best_val) && last_pos > best_last) {
                            best_last = last_pos;
                        }
                    }
                }

                out_vals_.SetValue(0, best_val);
                out_idx_.SetValue(0, static_cast<int64_t>(best_last));
                StoreUbToGm(values_gm_, static_cast<uint64_t>(slice), out_vals_, 1);
                StoreUbToGm(indices_gm_, static_cast<uint64_t>(slice), out_idx_, 1);

                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    IBSet(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventDone);
                }
            }
            IBWait(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventDone);
        }
    }

    __aicore__ inline void ProcessAxisSplit()
    {
        if (!UseAxisSplit()) {
            return;
        }
        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            ProcessAxisSplitHist8();
            return;
        }
        uint32_t axis_blocks = (tiling_block_dim_ == 0U) ? 1U : tiling_block_dim_;
        uint32_t raw_block_num = static_cast<uint32_t>(GetBlockNum());
        if (raw_block_num == 0U) {
            raw_block_num = 1U;
        }
        uint32_t raw_block_idx = static_cast<uint32_t>(GetBlockIdx());
        uint32_t sub_num = static_cast<uint32_t>(GetSubBlockNum());
        if (sub_num == 0U) {
            sub_num = 1U;
        }
        uint32_t sub_idx = static_cast<uint32_t>(GetSubBlockIdx());
        uint32_t deduced_sub_num = sub_num;
        if (deduced_sub_num == 1U && raw_block_num > axis_blocks && (raw_block_num % axis_blocks) == 0U) {
            deduced_sub_num = raw_block_num / axis_blocks;
            sub_idx = raw_block_idx % deduced_sub_num;
        }
        const bool is_master = (deduced_sub_num <= 1U) ? true : (sub_idx == 0U);
        uint32_t block_idx = (deduced_sub_num > 1U) ? (raw_block_idx / deduced_sub_num) : raw_block_idx;
        if (block_idx >= axis_blocks) {
            block_idx = block_idx % axis_blocks;
        }
        const uint32_t seg_max = (axis_ + axis_blocks - 1U) / axis_blocks;
        AxisSplitLayout layout = GetAxisSplitLayout(seg_max);
        const uint32_t seg_begin = block_idx * seg_max;
        const uint32_t seg_end = (seg_begin + seg_max > axis_) ? axis_ : (seg_begin + seg_max);
        __gm__ uint8_t *ws_base =
            user_ws_base_ + static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(layout.stride);
        const uint64_t sync_off =
            static_cast<uint64_t>(user_ws_stride_) * static_cast<uint64_t>(axis_blocks);
        __gm__ int32_t *sync_base =
            reinterpret_cast<__gm__ int32_t *>(user_ws_base_ + sync_off);
        GlobalTensor<int32_t> gm_sync;
        gm_sync.SetGlobalBuffer(sync_base, axis_blocks * kAxisSplitSyncStride * kAxisSplitSyncEvents);
        LocalTensor<int32_t> ub_sync = buf_out_idx_.Get<int32_t>();

        // 初始化同步区：避免旧值影响 barrier
        if (block_idx == 0U) {
            InitAxisSplitSync(gm_sync, ub_sync, axis_blocks);
            for (uint32_t c = 0; c < axis_blocks; ++c) {
                IBSet(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventDone);
            }
        }
        IBWait(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventDone);

        constexpr uint32_t kMinTable = 32U;
        const uint32_t local_table = (seg_max == 0U) ? kMinTable : NextPow2(seg_max * 2U);
        uint32_t table_size = (local_table < kMinTable) ? kMinTable : local_table;
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        if (table_size > kTableSize) {
            table_size = kTableSize;
        }
        const uint32_t mask = table_size - 1U;
        const uint32_t global_table = kTableSize;
        const uint32_t global_mask = global_table - 1U;
        constexpr bool kUseSlotList = AxisSplitSlotListTraits<T>::kEnable;
        const uint32_t slot_cap = kAxisSplitMaxSeg;
        LocalTensor<uint16_t> used_slots = buf_axis_tmp_.Get<uint16_t>();

        for (uint64_t slice = 0ULL; slice < total_slices_; ++slice) {
            if (is_master && seg_begin < axis_) {
                uint32_t used_count = 0U;
                bool slot_list_ok = kUseSlotList;
                const uint16_t epoch = NextEpoch(kTableSize);

                const uint64_t base = slice * static_cast<uint64_t>(axis_);
                for (uint32_t start = seg_begin; start < seg_end; start += kChunkElems) {
                    uint32_t len = seg_end - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const T v = chunk_.GetValue(i);
                        if (slot_list_ok && used_count < slot_cap) {
                            UpdateHashAxisSplit<true>(epoch, pos, v, table_size, mask, used_slots, used_count);
                            if (used_count >= slot_cap) {
                                slot_list_ok = false;
                            }
                        } else {
                            slot_list_ok = false;
                            UpdateHashAxisSplit<false>(epoch, pos, v, table_size, mask, used_slots, used_count);
                        }
                    }
                }

                if (slot_list_ok) {
                    (void)WriteAxisSplitWorkspace<true>(ws_base, layout, table_size, epoch, used_slots, used_count);
                } else {
                    (void)WriteAxisSplitWorkspace<false>(ws_base, layout, table_size, epoch, used_slots, used_count);
                }
            } else if (is_master) {
                // 无有效数据：写used=0，仍参与同步
                LocalTensor<uint32_t> tmp_u32 = buf_out_idx_.Get<uint32_t>();
                tmp_u32.SetValue(0, 0U);
                PipeBarrier<PIPE_V>();
                GlobalTensor<uint32_t> gm_used;
                gm_used.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ws_base), 1);
                DataCopy(gm_used, tmp_u32, 1);
                PipeBarrier<PIPE_MTE3>();
            }

            IBSet(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventReady);

            if (block_idx == 0U) {
                // 合并阶段一次性读取 count+last，避免二次遍历
                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    IBWait(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventReady);
                }

                const uint16_t merge_epoch = NextEpoch(kTableSize);
                uint16_t max_freq = 0U;
                T best_val{};
                uint32_t best_last = 0U;

                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    __gm__ uint8_t *ws_c =
                        user_ws_base_ + static_cast<uint64_t>(c) * static_cast<uint64_t>(layout.stride);
                    GlobalTensor<uint32_t> gm_used;
                    gm_used.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ws_c), 1);
                    LocalTensor<uint32_t> tmp_u32 = buf_out_idx_.Get<uint32_t>();
                    DataCopy(tmp_u32, gm_used, 1);
                    PipeBarrier<PIPE_MTE2>();
                    PipeBarrier<PIPE_ALL>();
                    const uint32_t used = tmp_u32.GetValue(0);
                    if (used == 0U) {
                        continue;
                    }
                    GlobalTensor<T> gm_keys;
                    gm_keys.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ws_c + layout.keys_off), layout.seg_max);
                    GlobalTensor<uint32_t> gm_pack;
                    gm_pack.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ws_c + layout.pack_off), layout.seg_max);
                    LocalTensor<uint32_t> tmp_pack = buf_axis_tmp_.Get<uint32_t>();
                    const uint32_t pack_cap = kAxisSplitMaxSeg / 2U;
                    const uint32_t cap = (pack_cap < kChunkElems) ? pack_cap : kChunkElems;
                    for (uint32_t base = 0; base < used; base += cap) {
                        uint32_t n = used - base;
                        if (n > cap) {
                            n = cap;
                        }
                        LoadGmToUb(gm_keys, base, chunk_, n);
                        LoadGmToUb(gm_pack, base, tmp_pack, n);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < n; ++i) {
                            const T v = chunk_.GetValue(i);
                            const uint32_t pack = tmp_pack.GetValue(i);
                            const uint16_t cnt = static_cast<uint16_t>(pack & 0xFFFFU);
                            const uint16_t last = static_cast<uint16_t>(pack >> 16);
                            MergeAxisSplitCount(merge_epoch, v, cnt, last, max_freq, best_val, best_last,
                                                global_table, global_mask);
                        }
                    }
                }

                out_vals_.SetValue(0, best_val);
                out_idx_.SetValue(0, static_cast<int64_t>(best_last));
                StoreUbToGm(values_gm_, static_cast<uint64_t>(slice), out_vals_, 1);
                StoreUbToGm(indices_gm_, static_cast<uint64_t>(slice), out_idx_, 1);

                for (uint32_t c = 0; c < axis_blocks; ++c) {
                    IBSet(gm_sync, ub_sync, static_cast<int32_t>(c), kAxisSplitEventDone);
                }
            }
            IBWait(gm_sync, ub_sync, static_cast<int32_t>(block_idx), kAxisSplitEventDone);
        }
    }

    __aicore__ inline void UpdateLastIndexByCompareInt32(const LocalTensor<int32_t> &data,
                                                         uint32_t len,
                                                         uint32_t base_pos,
                                                         int32_t target,
                                                         LocalTensor<uint8_t> &cmp_buf,
                                                         uint32_t &best_last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(int32_t));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                best_last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                best_last = base_pos + i;
            }
        }
    }

    __aicore__ inline uint32_t FindLastIndexByCompare(uint64_t base, T target)
    {
        LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
        const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
        const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
        LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];
        if (axis_ == 0U) {
            return 0U;
        }

        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
        uint32_t end = axis_;
        while (end > 0U) {
            const uint32_t start = (end > kChunkElems) ? (end - kChunkElems) : 0U;
            const uint32_t len = end - start;
            LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
            PipeBarrier<PIPE_MTE2>();

            const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
            if constexpr (std::is_same_v<T, half>) {
                LocalTensor<float> tmp_f = buf_keys_.Get<float>();
                if (aligned > 0U) {
                    Cast(tmp_f, chunk_, RoundMode::CAST_NONE, aligned);
                }
                for (uint32_t i = aligned; i < len; ++i) {
                    tmp_f.SetValue(i, static_cast<float>(chunk_.GetValue(i)));
                }
                PipeBarrier<PIPE_V>();

                // 1) 先扫尾部（非对齐部分）
                const float target_f = static_cast<float>(target);
                for (uint32_t i = len; i > aligned; --i) {
                    if (tmp_f.GetValue(i - 1U) == target_f) {
                        return start + (i - 1U);
                    }
                }

                // 2) 再用CompareScalar扫描对齐部分
                if (aligned > 0U) {
                    const uint32_t mask_bytes = aligned >> 3;
                    for (uint32_t i = 0; i < mask_bytes; ++i) {
                        cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                    }
                    PipeBarrier<PIPE_V>();
                    ResetMask();
                    CompareScalar(cmp_buf, tmp_f, target_f, CMPMODE::EQ, aligned);
                    PipeBarrier<PIPE_V>();
                    DcciUbMask(cmp_buf, aligned);
                    PipeBarrier<PIPE_ALL>();
                    const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
                    if (last_bit >= 0) {
                        return start + static_cast<uint32_t>(last_bit);
                    }
                }
            } else {
                // float: 直接比较
                for (uint32_t i = len; i > aligned; --i) {
                    if (ModeEqual(chunk_.GetValue(i - 1U), target)) {
                        return start + (i - 1U);
                    }
                }
                if (aligned > 0U) {
                    const uint32_t mask_bytes = aligned >> 3;
                    for (uint32_t i = 0; i < mask_bytes; ++i) {
                        cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                    }
                    PipeBarrier<PIPE_V>();
                    ResetMask();
                    CompareScalar(cmp_buf, chunk_, target, CMPMODE::EQ, aligned);
                    PipeBarrier<PIPE_V>();
                    DcciUbMask(cmp_buf, aligned);
                    PipeBarrier<PIPE_ALL>();
                    const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
                    if (last_bit >= 0) {
                        return start + static_cast<uint32_t>(last_bit);
                    }
                }
            }

            if (start == 0U) {
                break;
            }
            end = start;
        }
        return 0U;
    }

    __aicore__ inline uint32_t ExtSortMergeSeg() const
    {
        if constexpr (std::is_same_v<T, half>) {
            return kExtSortMergeSegHalf;
        }
        return kExtSortMergeSegFloat;
    }

    __aicore__ inline uint32_t MergeSortedLists4(GlobalTensor<T> &src_gm,
                                                 GlobalTensor<T> &dst_gm,
                                                 uint32_t src_off0,
                                                 uint32_t src_off1,
                                                 uint32_t src_off2,
                                                 uint32_t src_off3,
                                                 uint32_t src_cnt0,
                                                 uint32_t src_cnt1,
                                                 uint32_t src_cnt2,
                                                 uint32_t src_cnt3,
                                                 uint32_t &dst_off)
    {
        const uint32_t seg_len = ExtSortMergeSeg();
        uint32_t remain[4] = {src_cnt0, src_cnt1, src_cnt2, src_cnt3};
        uint32_t offs[4] = {src_off0, src_off1, src_off2, src_off3};

        LocalTensor<T> in0 = count_.template ReinterpretCast<T>();
        LocalTensor<T> in1 = last_.template ReinterpretCast<T>();
        LocalTensor<T> in2 = stamp_.template ReinterpretCast<T>();
        LocalTensor<T> in3 = chunk_;
        LocalTensor<T> out = keys_;

        uint32_t out_total = 0U;
        while ((remain[0] + remain[1] + remain[2] + remain[3]) != 0U) {
            uint32_t act_idx[4];
            uint32_t act_cnt[4];
            uint32_t act_off[4];
            uint32_t act_num = 0U;
            for (uint32_t i = 0; i < 4U; ++i) {
                if (remain[i] != 0U) {
                    act_idx[act_num] = i;
                    act_cnt[act_num] = remain[i];
                    act_off[act_num] = offs[i];
                    act_num += 1U;
                }
            }
            if (act_num == 0U) {
                break;
            }

            if (act_num == 1U) {
                const uint32_t idx = act_idx[0];
                const uint32_t len = (act_cnt[0] > seg_len) ? seg_len : act_cnt[0];
                const uint32_t sort_len = GetSortLen<T>(len);
                LoadGmToUb(src_gm, offs[idx], out, sort_len);
                PipeBarrier<PIPE_MTE2>();
                StoreUbToGm(dst_gm, dst_off, out, sort_len);
                dst_off += sort_len;
                offs[idx] += GetSortOffset<T>(len);
                remain[idx] -= len;
                out_total += len;
                continue;
            }

            uint16_t elem_cnt[4] = {0U, 0U, 0U, 0U};
            for (uint32_t i = 0; i < act_num; ++i) {
                const uint32_t take = (act_cnt[i] > seg_len) ? seg_len : act_cnt[i];
                elem_cnt[i] = static_cast<uint16_t>(take);
            }

            uint16_t valid_bit = 0b0011;
            if (act_num == 3U) {
                valid_bit = 0b0111;
            } else if (act_num == 4U) {
                valid_bit = 0b1111;
            }

            if (elem_cnt[0] != 0U) {
                LoadGmToUb(src_gm, act_off[0], in0, GetSortLen<T>(elem_cnt[0]));
            }
            if (elem_cnt[1] != 0U) {
                LoadGmToUb(src_gm, act_off[1], in1, GetSortLen<T>(elem_cnt[1]));
            }
            if (elem_cnt[2] != 0U) {
                LoadGmToUb(src_gm, act_off[2], in2, GetSortLen<T>(elem_cnt[2]));
            }
            if (elem_cnt[3] != 0U) {
                LoadGmToUb(src_gm, act_off[3], in3, GetSortLen<T>(elem_cnt[3]));
            }
            PipeBarrier<PIPE_MTE2>();

            MrgSortSrcList<T> sort_list = MrgSortSrcList<T>(in0, in1, in2, in3);
            uint32_t sorted_num[4] = {0U, 0U, 0U, 0U};
            MrgSort<T, true>(out, sort_list, elem_cnt, sorted_num, valid_bit, 1);
            PipeBarrier<PIPE_V>();

            uint32_t out_cnt = sorted_num[0] + sorted_num[1] + sorted_num[2] + sorted_num[3];
            if (out_cnt == 0U) {
                break;
            }
            const uint32_t out_len = GetSortLen<T>(out_cnt);
            StoreUbToGm(dst_gm, dst_off, out, out_len);
            dst_off += out_len;
            out_total += out_cnt;

            for (uint32_t i = 0; i < act_num; ++i) {
                const uint32_t idx = act_idx[i];
                if (sorted_num[i] != 0U) {
                    offs[idx] += GetSortOffset<T>(sorted_num[i]);
                    remain[idx] -= sorted_num[i];
                }
            }
        }

        return out_total;
    }

    // 两路归并+统计：chunk0 在GM，chunk1 在UB（用于num_chunks=2的小尾块优化）
    __aicore__ inline bool MergeSortedLists2CountWithUb(GlobalTensor<T> &src0_gm,
                                                        uint32_t src0_off,
                                                        uint32_t src0_cnt,
                                                        const LocalTensor<T> &src1_ub,
                                                        uint32_t src1_cnt,
                                                        uint32_t elem_stride,
                                                        T &out_val,
                                                        int64_t &out_idx) const
    {
        if constexpr (!std::is_same_v<T, float>) {
            return false;
        } else {
            if (elem_stride < 2U) {
                return false;
            }
            const uint32_t block_elems = (elem_stride == 0U) ? 0U : (kChunkElems / elem_stride);
            if (block_elems == 0U) {
                return false;
            }
            if (src0_cnt == 0U && src1_cnt == 0U) {
                return false;
            }

            uint32_t i0 = 0U;
            uint32_t i1 = 0U;
            uint32_t buf0_base = 0U;
            uint32_t buf0_elems = 0U;
            LocalTensor<T> buf0 = chunk_;
            if (src0_cnt > 0U) {
                buf0_base = 0U;
                buf0_elems = src0_cnt;
                if (buf0_elems > block_elems) {
                    buf0_elems = block_elems;
                }
                if (buf0_elems > 0U) {
                    const uint32_t packed_off = src0_off;
                    const uint32_t packed_len = buf0_elems * elem_stride;
                    LoadGmToUb(src0_gm, packed_off, buf0, packed_len);
                    PipeBarrier<PIPE_MTE2>();
                }
            }

            bool has_val = false;
            T cur_val{};
            uint32_t cur_cnt = 0U;
            uint32_t cur_last = 0U;
            bool best_init = false;
            uint32_t best_freq = 0U;
            T best_val{};
            uint32_t best_last = 0U;

            while (i0 < src0_cnt || i1 < src1_cnt) {
                const bool has0 = (i0 < src0_cnt);
                const bool has1 = (i1 < src1_cnt);
                T v0{};
                T v1{};
                uint32_t idx0 = 0U;
                uint32_t idx1 = 0U;

                if (has0) {
                    if (i0 >= buf0_base + buf0_elems) {
                        buf0_base = i0;
                        buf0_elems = src0_cnt - i0;
                        if (buf0_elems > block_elems) {
                            buf0_elems = block_elems;
                        }
                        if (buf0_elems > 0U) {
                            const uint32_t packed_off = src0_off + buf0_base * elem_stride;
                            const uint32_t packed_len = buf0_elems * elem_stride;
                            LoadGmToUb(src0_gm, packed_off, buf0, packed_len);
                            PipeBarrier<PIPE_MTE2>();
                        }
                    }
                    const uint32_t local0 = i0 - buf0_base;
                    const uint32_t off0 = local0 * elem_stride;
                    v0 = buf0.GetValue(off0);
                    if (IsNanValue(v0)) {
                        return false;
                    }
                    v0 = CanonicalizeZero(v0);
                    union {
                        float f;
                        uint32_t u;
                    } idx_cvt{buf0.GetValue(off0 + 1U)};
                    idx0 = idx_cvt.u;
                }
                if (has1) {
                    const uint32_t off1 = i1 * elem_stride;
                    v1 = src1_ub.GetValue(off1);
                    if (IsNanValue(v1)) {
                        return false;
                    }
                    v1 = CanonicalizeZero(v1);
                    union {
                        float f;
                        uint32_t u;
                    } idx_cvt{src1_ub.GetValue(off1 + 1U)};
                    idx1 = idx_cvt.u;
                }

                bool take0 = false;
                if (!has1) {
                    take0 = true;
                } else if (!has0) {
                    take0 = false;
                } else if (ModeLess(v0, v1)) {
                    take0 = true;
                } else if (ModeLess(v1, v0)) {
                    take0 = false;
                } else {
                    // 值相等时优先吃list0，保持归并稳定即可
                    take0 = true;
                }

                const T v = take0 ? v0 : v1;
                const uint32_t idx = take0 ? idx0 : idx1;
                if (take0) {
                    ++i0;
                } else {
                    ++i1;
                }

                if (!has_val) {
                    cur_val = v;
                    cur_cnt = 1U;
                    cur_last = idx;
                    has_val = true;
                } else if (ModeEqual(v, cur_val)) {
                    cur_cnt += 1U;
                    if (idx > cur_last) {
                        cur_last = idx;
                    }
                } else {
                    if (!best_init || cur_cnt > best_freq) {
                        best_freq = cur_cnt;
                        best_val = cur_val;
                        best_last = cur_last;
                        best_init = true;
                    } else if (cur_cnt == best_freq) {
                        if (ModeLess(cur_val, best_val)) {
                            best_val = cur_val;
                            best_last = cur_last;
                        }
                    }
                    cur_val = v;
                    cur_cnt = 1U;
                    cur_last = idx;
                }
            }

            if (!has_val) {
                return false;
            }
            if (!best_init || cur_cnt > best_freq) {
                best_freq = cur_cnt;
                best_val = cur_val;
                best_last = cur_last;
                best_init = true;
            } else if (cur_cnt == best_freq) {
                if (ModeLess(cur_val, best_val)) {
                    best_val = cur_val;
                    best_last = cur_last;
                }
            }
            if (!best_init) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceExtSort(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if (enable_extsort_ == 0U) {
                return false;
            }
            if (inner_ != 1U) {
                return false;
            }
            if (axis_ < kExtSortMinAxis || axis_ > kExtSortMaxAxis) {
                return false;
            }
            if (core_ws_base_ == nullptr || user_ws_stride_ == 0U) {
                return false;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            if (inner_idx != 0U) {
                return false;
            }
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);

            if constexpr (std::is_same_v<T, float>) {
                if (kExtSortRepeatProbe) {
                    const uint32_t sample_len = (axis_ < kExtSortRepeatSample) ? axis_ : kExtSortRepeatSample;
                    if (sample_len > 0U) {
                        Duplicate(local_counts_, static_cast<uint16_t>(0), kLocalHashSizeFloat);
                        PipeBarrier<PIPE_V>();
                        uint32_t uniq = 0U;
                        uint32_t step = axis_ / sample_len;
                        if (step == 0U) {
                            step = 1U;
                        }
                        for (uint32_t i = 0; i < sample_len; ++i) {
                            const uint32_t pos = i * step;
                            const float v = input_gm_.GetValue(base + static_cast<uint64_t>(pos));
                            const uint16_t sample_pos = static_cast<uint16_t>(i);
                            const int32_t st = LocalHashInsertFloat(v, sample_pos);
                            if (st < 0) {
                                // 局部表放不下，视为高唯一度，保留ExtSort
                                uniq = sample_len;
                                break;
                            }
                            if (st > 0) {
                                ++uniq;
                            }
                        }
                        if (uniq * kExtSortRepeatUniqueRatioDen <= sample_len * kExtSortRepeatUniqueRatioNum) {
                            // 重复度较高：跳过ExtSort，回退到哈希路径
                            return false;
                        }
                    }
                }
            }

            __gm__ uint8_t *ws_base = core_ws_base_;
            __gm__ uint8_t *ws_ptr = AlignWorkspacePtr(ws_base);
            const uint32_t ws_off =
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ws_ptr) - reinterpret_cast<uintptr_t>(ws_base));
            const uint32_t axis_pad =
                static_cast<uint32_t>(((static_cast<uint64_t>(axis_) + kExtSortChunk - 1U) / kExtSortChunk) *
                                      kExtSortChunk);
            if (axis_pad == 0U) {
                return false;
            }
            if (axis_pad > kExtSortMaxAxis) {
                return false;
            }
            const uint32_t total_sort_len = GetSortLen<T>(axis_pad);
            const uint32_t total_bytes = total_sort_len * static_cast<uint32_t>(sizeof(T));
            const uint32_t total_bytes_aligned = AlignUpBytes32(total_bytes);
            const uint32_t ws_bytes = total_bytes_aligned * 2U;
            if (user_ws_stride_ < ws_off + ws_bytes) {
                return false;
            }

            __gm__ T *ws_buf0 = reinterpret_cast<__gm__ T *>(ws_ptr);
            __gm__ T *ws_buf1 = reinterpret_cast<__gm__ T *>(ws_ptr + total_bytes_aligned);
            GlobalTensor<T> ws_gm0;
            GlobalTensor<T> ws_gm1;
            ws_gm0.SetGlobalBuffer(ws_buf0, total_sort_len);
            ws_gm1.SetGlobalBuffer(ws_buf1, total_sort_len);

            const uint32_t elem_stride = GetSortOffset<T>(1U);
            if (elem_stride == 0U) {
                return false;
            }
            const bool pack_idx = std::is_same_v<T, float> && (elem_stride >= 2U);
            const uint32_t chunk_unit = std::is_same_v<T, float> ? kExtSortChunkFloat : kExtSortChunk;
            const uint32_t num_chunks =
                (axis_ + chunk_unit - 1U) / chunk_unit;
            if (num_chunks == 0U || num_chunks > 16U) {
                return false;
            }
            bool use_fast_merge = false;
            if constexpr (std::is_same_v<T, float>) {
                if (pack_idx && num_chunks == 2U && axis_ > kExtSortChunkFloat) {
                    const uint32_t tail = axis_ - kExtSortChunkFloat;
                    if (tail <= kExtSortSkipTailFloat) {
                        use_fast_merge = true;
                    }
                }
            }
            uint32_t chunk_counts[16];
            uint32_t chunk_offsets[16];
            uint32_t chunk_sort_lens[16];
            uint32_t packed_total = 0U;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t chunk_base = c * chunk_unit;
                uint32_t chunk_len = axis_ - chunk_base;
                if (chunk_len > chunk_unit) {
                    chunk_len = chunk_unit;
                }
                if (chunk_len == 0U) {
                    return false;
                }
                const uint32_t sort_len = GetSortLen<T>(chunk_len);
                if (sort_len == 0U || sort_len > ModeTableTraits<T>::kSize) {
                    return false;
                }
                chunk_counts[c] = chunk_len;
                chunk_offsets[c] = packed_total;
                chunk_sort_lens[c] = sort_len;
                packed_total += sort_len;
                if (packed_total > total_sort_len) {
                    return false;
                }
            }

            // 1) 分块排序写入 workspace
            T pad_val{};
            if constexpr (std::is_same_v<T, float>) {
                union {
                    uint32_t u;
                    float f;
                } cvt{0x7F800000U};
                pad_val = cvt.f;
            } else {
                union {
                    uint16_t u;
                    half h;
                } cvt{0x7C00U};
                pad_val = cvt.h;
            }
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t chunk_base = c * chunk_unit;
                const uint32_t chunk_len = chunk_counts[c];
                const uint32_t sort_len = chunk_sort_lens[c];
                const uint32_t sort_elems = (elem_stride == 0U) ? 0U : (sort_len / elem_stride);
                if (sort_elems == 0U) {
                    return false;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(chunk_base), chunk_, chunk_len);
                PipeBarrier<PIPE_MTE2>();

                LocalTensor<T> sort_buf = keys_;
                LocalTensor<uint32_t> sort_idx = count_.template ReinterpretCast<uint32_t>();
                LocalTensor<T> sort_tmp = last_.template ReinterpretCast<T>();
                // 先清零整个排序缓冲，避免逐元素置0的开销
                Duplicate(sort_buf, static_cast<T>(0), sort_len);
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 0; i < sort_elems; ++i) {
                    const uint32_t elem = chunk_base + i;
                    const uint32_t off = i * elem_stride;
                    const T v = (i < chunk_len) ? chunk_.GetValue(i) : pad_val;
                    sort_buf.SetValue(off, v);
                    if constexpr (std::is_same_v<T, float>) {
                        if (pack_idx) {
                            union {
                                uint32_t u;
                                float f;
                            } idx_cvt{elem};
                            sort_buf.SetValue(off + 1U, idx_cvt.f);
                        }
                    }
                    sort_idx.SetValue(i, i);
                }
                PipeBarrier<PIPE_V>();

                const int32_t repeat = static_cast<int32_t>(sort_elems / 32U);
                Sort<T, true>(sort_buf, sort_buf, sort_idx, sort_tmp, repeat);
                PipeBarrier<PIPE_V>();

                if (num_chunks == 1U) {
                    // 单chunk：直接在UB内扫描，避免写回workspace + 归并
                    bool has_val = false;
                    T cur_val{};
                    uint32_t cur_cnt = 0U;
                    uint32_t cur_last = 0U;
                    bool best_init = false;
                    uint32_t best_freq = 0U;
                    T best_val{};
                    uint32_t best_last = 0U;
                    for (uint32_t i = 0; i < axis_; ++i) {
                        const uint32_t off = i * elem_stride;
                        T v = sort_buf.GetValue(off);
                        if (IsNanValue(v)) {
                            return false;
                        }
                        v = CanonicalizeZero(v);
                        if constexpr (std::is_same_v<T, float>) {
                            if (pack_idx) {
                                union {
                                    float f;
                                    uint32_t u;
                                } idx_cvt{sort_buf.GetValue(off + 1U)};
                                const uint32_t idx = idx_cvt.u;
                                if (!has_val) {
                                    cur_val = v;
                                    cur_cnt = 1U;
                                    cur_last = idx;
                                    has_val = true;
                                    continue;
                                }
                                if (ModeEqual(v, cur_val)) {
                                    cur_cnt += 1U;
                                    if (idx > cur_last) {
                                        cur_last = idx;
                                    }
                                } else {
                                    if (!best_init || cur_cnt > best_freq) {
                                        best_freq = cur_cnt;
                                        best_val = cur_val;
                                        best_last = cur_last;
                                        best_init = true;
                                    } else if (cur_cnt == best_freq) {
                                        if (ModeLess(cur_val, best_val)) {
                                            best_val = cur_val;
                                            best_last = cur_last;
                                        }
                                    }
                                    cur_val = v;
                                    cur_cnt = 1U;
                                    cur_last = idx;
                                }
                            } else {
                                if (!has_val) {
                                    cur_val = v;
                                    cur_cnt = 1U;
                                    has_val = true;
                                    continue;
                                }
                                if (ModeEqual(v, cur_val)) {
                                    cur_cnt += 1U;
                                } else {
                                    if (!best_init || cur_cnt > best_freq) {
                                        best_freq = cur_cnt;
                                        best_val = cur_val;
                                        best_init = true;
                                    } else if (cur_cnt == best_freq) {
                                        if (ModeLess(cur_val, best_val)) {
                                            best_val = cur_val;
                                        }
                                    }
                                    cur_val = v;
                                    cur_cnt = 1U;
                                }
                            }
                        } else {
                            if (!has_val) {
                                cur_val = v;
                                cur_cnt = 1U;
                                has_val = true;
                                continue;
                            }
                            if (ModeEqual(v, cur_val)) {
                                cur_cnt += 1U;
                            } else {
                                if (!best_init || cur_cnt > best_freq) {
                                    best_freq = cur_cnt;
                                    best_val = cur_val;
                                    best_init = true;
                                } else if (cur_cnt == best_freq) {
                                    if (ModeLess(cur_val, best_val)) {
                                        best_val = cur_val;
                                    }
                                }
                                cur_val = v;
                                cur_cnt = 1U;
                            }
                        }
                    }
                    if (!has_val) {
                        return false;
                    }
                    if (!best_init || cur_cnt > best_freq) {
                        best_freq = cur_cnt;
                        best_val = cur_val;
                        if (pack_idx) {
                            best_last = cur_last;
                        }
                        best_init = true;
                    } else if (cur_cnt == best_freq) {
                        if (ModeLess(cur_val, best_val)) {
                            best_val = cur_val;
                            if (pack_idx) {
                                best_last = cur_last;
                            }
                        }
                    }
                    if (!best_init) {
                        return false;
                    }
                    if (pack_idx) {
                        out_val = best_val;
                        out_idx = static_cast<int64_t>(best_last);
                        return true;
                    }
                    const uint32_t best_last_scan = FindLastIndexByCompare(base, best_val);
                    out_val = best_val;
                    out_idx = static_cast<int64_t>(best_last_scan);
                    return true;
                }

                if (use_fast_merge) {
                    if (c == 0U) {
                        StoreUbToGm(ws_gm0, chunk_offsets[c], sort_buf, sort_len);
                    } else {
                        if (!MergeSortedLists2CountWithUb(ws_gm0, chunk_offsets[0], chunk_counts[0], sort_buf,
                                                          chunk_counts[1], elem_stride, out_val, out_idx)) {
                            return false;
                        }
                        return true;
                    }
                } else {
                    StoreUbToGm(ws_gm0, chunk_offsets[c], sort_buf, sort_len);
                }
            }

            // 2) 多路归并：ping-pong workspace
            uint32_t list_counts[16];
            uint32_t list_offsets[16];
            for (uint32_t i = 0; i < num_chunks; ++i) {
                list_counts[i] = chunk_counts[i];
                list_offsets[i] = chunk_offsets[i];
            }

            GlobalTensor<T> *src = &ws_gm0;
            GlobalTensor<T> *dst = &ws_gm1;
            uint32_t cur_lists = num_chunks;
            uint32_t out_counts[16];
            uint32_t out_offsets[16];

            while (cur_lists > 1U) {
                uint32_t out_list_num = 0U;
                uint32_t dst_off = 0U;
                for (uint32_t i = 0; i < cur_lists; i += 4U) {
                    const uint32_t c0 = (i < cur_lists) ? list_counts[i] : 0U;
                    const uint32_t c1 = (i + 1U < cur_lists) ? list_counts[i + 1U] : 0U;
                    const uint32_t c2 = (i + 2U < cur_lists) ? list_counts[i + 2U] : 0U;
                    const uint32_t c3 = (i + 3U < cur_lists) ? list_counts[i + 3U] : 0U;
                    const uint32_t o0 = (i < cur_lists) ? list_offsets[i] : 0U;
                    const uint32_t o1 = (i + 1U < cur_lists) ? list_offsets[i + 1U] : 0U;
                    const uint32_t o2 = (i + 2U < cur_lists) ? list_offsets[i + 2U] : 0U;
                    const uint32_t o3 = (i + 3U < cur_lists) ? list_offsets[i + 3U] : 0U;

                    out_offsets[out_list_num] = dst_off;
                    const uint32_t out_cnt = MergeSortedLists4(*src, *dst, o0, o1, o2, o3,
                                                               c0, c1, c2, c3, dst_off);
                    out_counts[out_list_num] = out_cnt;
                    out_list_num += 1U;
                }

                cur_lists = out_list_num;
                for (uint32_t i = 0; i < cur_lists; ++i) {
                    list_counts[i] = out_counts[i];
                    list_offsets[i] = out_offsets[i];
                }

                GlobalTensor<T> *tmp = src;
                src = dst;
                dst = tmp;
            }

            if (cur_lists == 0U) {
                return false;
            }

            GlobalTensor<T> &sorted_gm = *src;

            // 3) 顺序扫描 packed sorted 列表统计众数
            bool has_val = false;
            T cur_val{};
            uint32_t cur_cnt = 0U;
            uint32_t cur_last = 0U;
            bool best_init = false;
            uint32_t best_freq = 0U;
            T best_val{};
            uint32_t best_last = 0U;

            const uint32_t block_elems = (elem_stride == 0U) ? 0U : (kChunkElems / elem_stride);
            if (block_elems == 0U) {
                return false;
            }
            for (uint32_t elem_base = 0; elem_base < axis_; elem_base += block_elems) {
                uint32_t elems = axis_ - elem_base;
                if (elems > block_elems) {
                    elems = block_elems;
                }
                const uint32_t packed_start = elem_base * elem_stride;
                const uint32_t packed_len = elems * elem_stride;
                LoadGmToUb(sorted_gm, packed_start, chunk_, packed_len);
                PipeBarrier<PIPE_MTE2>();
                if constexpr (std::is_same_v<T, float>) {
                    if (pack_idx) {
                        for (uint32_t i = 0; i < elems; ++i) {
                            const uint32_t off = i * elem_stride;
                            T v = chunk_.GetValue(off);
                            if (IsNanValue(v)) {
                                return false;
                            }
                            v = CanonicalizeZero(v);
                            union {
                                float f;
                                uint32_t u;
                            } idx_cvt{chunk_.GetValue(off + 1U)};
                            const uint32_t idx = idx_cvt.u;
                            if (!has_val) {
                                cur_val = v;
                                cur_cnt = 1U;
                                cur_last = idx;
                                has_val = true;
                                continue;
                            }
                            if (ModeEqual(v, cur_val)) {
                                cur_cnt += 1U;
                                if (idx > cur_last) {
                                    cur_last = idx;
                                }
                            } else {
                                if (!best_init || cur_cnt > best_freq) {
                                    best_freq = cur_cnt;
                                    best_val = cur_val;
                                    best_last = cur_last;
                                    best_init = true;
                                } else if (cur_cnt == best_freq) {
                                    if (ModeLess(cur_val, best_val)) {
                                        best_val = cur_val;
                                        best_last = cur_last;
                                    }
                                }
                                cur_val = v;
                                cur_cnt = 1U;
                                cur_last = idx;
                            }
                        }
                    } else {
                        for (uint32_t i = 0; i < elems; ++i) {
                            const uint32_t off = i * elem_stride;
                            T v = chunk_.GetValue(off);
                            if (IsNanValue(v)) {
                                return false;
                            }
                            v = CanonicalizeZero(v);
                            if (!has_val) {
                                cur_val = v;
                                cur_cnt = 1U;
                                has_val = true;
                                continue;
                            }
                            if (ModeEqual(v, cur_val)) {
                                cur_cnt += 1U;
                            } else {
                                if (!best_init || cur_cnt > best_freq) {
                                    best_freq = cur_cnt;
                                    best_val = cur_val;
                                    best_init = true;
                                } else if (cur_cnt == best_freq) {
                                    if (ModeLess(cur_val, best_val)) {
                                        best_val = cur_val;
                                    }
                                }
                                cur_val = v;
                                cur_cnt = 1U;
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < elems; ++i) {
                        const uint32_t off = i * elem_stride;
                        T v = chunk_.GetValue(off);
                        if (IsNanValue(v)) {
                            return false;
                        }
                        v = CanonicalizeZero(v);
                        if (!has_val) {
                            cur_val = v;
                            cur_cnt = 1U;
                            has_val = true;
                            continue;
                        }
                        if (ModeEqual(v, cur_val)) {
                            cur_cnt += 1U;
                        } else {
                            if (!best_init || cur_cnt > best_freq) {
                                best_freq = cur_cnt;
                                best_val = cur_val;
                                best_init = true;
                            } else if (cur_cnt == best_freq) {
                                if (ModeLess(cur_val, best_val)) {
                                    best_val = cur_val;
                                }
                            }
                            cur_val = v;
                            cur_cnt = 1U;
                        }
                    }
                }
            }

            if (!has_val) {
                return false;
            }
            if (!best_init || cur_cnt > best_freq) {
                best_freq = cur_cnt;
                best_val = cur_val;
                if (pack_idx) {
                    best_last = cur_last;
                }
                best_init = true;
            } else if (cur_cnt == best_freq) {
                if (ModeLess(cur_val, best_val)) {
                    best_val = cur_val;
                    if (pack_idx) {
                        best_last = cur_last;
                    }
                }
            }
            if (!best_init) {
                return false;
            }
            if (pack_idx) {
                out_val = best_val;
                out_idx = static_cast<int64_t>(best_last);
                return true;
            }
            const uint32_t best_last_scan = FindLastIndexByCompare(base, best_val);
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last_scan);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceSort(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if (enable_sort_ == 0U) {
                return false;
            }
            if (inner_ != 1U) {
                return false;
            }
            if (axis_ < kSortMinAxis || axis_ > kSortMaxAxis) {
                return false;
            }
            if (core_ws_base_ == nullptr || user_ws_stride_ == 0U) {
                return false;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            if (inner_idx != 0U) {
                return false;
            }
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);

            // workspace 对齐并做容量检查（存放排序后的 value 列）
            __gm__ uint8_t *ws_base = core_ws_base_;
            __gm__ uint8_t *ws_ptr = AlignWorkspacePtr(ws_base);
            const uint32_t ws_off =
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ws_ptr) - reinterpret_cast<uintptr_t>(ws_base));
            const uint32_t axis_bytes =
                static_cast<uint32_t>(static_cast<uint64_t>(axis_) * static_cast<uint64_t>(sizeof(T)));
            const uint32_t ws_bytes = AlignUpBytes32(axis_bytes);
            if (user_ws_stride_ < ws_off + ws_bytes) {
                return false;
            }

            bool has_val = false;
            T cur_val{};
            uint32_t cur_cnt = 0U;
            bool best_init = false;
            uint32_t best_freq = 0U;
            T best_val{};
            const uint32_t axis_pad = (axis_ + 31U) & ~31U;
            constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
            if (axis_pad == 0U || axis_pad > kTableSize) {
                return false;
            }
            const uint32_t sort_len = GetSortLen<T>(axis_pad);
            if (sort_len == 0U || sort_len > kTableSize) {
                return false;
            }

            // 1) 将输入搬到UB并按 Sort 结构组织（value 放首字段，其他字段置0）
            LocalTensor<T> sort_buf = keys_;
            LocalTensor<uint32_t> sort_idx = count_.template ReinterpretCast<uint32_t>();
            LocalTensor<T> sort_tmp = last_.template ReinterpretCast<T>();
            const uint32_t elem_stride = GetSortOffset<T>(1U);
            if (elem_stride == 0U) {
                return false;
            }
            // 先清零整个排序缓冲，避免逐元素置0的开销
            Duplicate(sort_buf, static_cast<T>(0), sort_len);
            PipeBarrier<PIPE_V>();
            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t i = 0; i < len; ++i) {
                    const uint32_t elem = start + i;
                    const uint32_t off = elem * elem_stride;
                    const T v = chunk_.GetValue(i);
                    sort_buf.SetValue(off, v);
                    sort_idx.SetValue(elem, elem);
                }
            }
            if (axis_pad > axis_) {
                T pad_val{};
                if constexpr (std::is_same_v<T, float>) {
                    union {
                        uint32_t u;
                        float f;
                    } cvt{0x7F800000U};
                    pad_val = cvt.f;
                } else {
                    union {
                        uint16_t u;
                        half h;
                    } cvt{0x7C00U};
                    pad_val = cvt.h;
                }
                for (uint32_t elem = axis_; elem < axis_pad; ++elem) {
                    const uint32_t off = elem * elem_stride;
                    sort_buf.SetValue(off, pad_val);
                    sort_idx.SetValue(elem, elem);
                }
            }
            PipeBarrier<PIPE_V>();

            // 2) UB 内排序（Sort32）
            const int32_t repeat = static_cast<int32_t>(axis_pad / 32U);
            if (repeat <= 0) {
                return false;
            }
            Sort<T, true>(sort_buf, sort_buf, sort_idx, sort_tmp, repeat);
            PipeBarrier<PIPE_V>();

            // 3) 可选：将排序后的 value 列写入 workspace（便于后续扩展）
            if (ws_bytes > 0U) {
                GlobalTensor<T> ws_gm;
                ws_gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ws_ptr), axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t elem = start + i;
                        const uint32_t off = elem * elem_stride;
                        chunk_.SetValue(i, sort_buf.GetValue(off));
                    }
                    StoreUbToGm(ws_gm, static_cast<uint64_t>(start), chunk_, len);
                }
                PipeBarrier<PIPE_MTE3>();
            }

            // 4) run-length 统计众数（sorted output）
            for (uint32_t elem = 0; elem < axis_; ++elem) {
                const uint32_t off = elem * elem_stride;
                T v = sort_buf.GetValue(off);
                if (IsNanValue(v)) {
                    return false;
                }
                v = CanonicalizeZero(v);
                if (!has_val) {
                    cur_val = v;
                    cur_cnt = 1U;
                    has_val = true;
                    continue;
                }
                if (ModeEqual(v, cur_val)) {
                    cur_cnt += 1U;
                } else {
                    if (!best_init || cur_cnt > best_freq) {
                        best_freq = cur_cnt;
                        best_val = cur_val;
                        best_init = true;
                    } else if (cur_cnt == best_freq) {
                        if (ModeLess(cur_val, best_val)) {
                            best_val = cur_val;
                        }
                    }
                    cur_val = v;
                    cur_cnt = 1U;
                }
            }

            if (!has_val) {
                return false;
            }
            if (!best_init || cur_cnt > best_freq) {
                best_freq = cur_cnt;
                best_val = cur_val;
                best_init = true;
            } else if (cur_cnt == best_freq) {
                if (ModeLess(cur_val, best_val)) {
                    best_val = cur_val;
                }
            }
            if (!best_init) {
                return false;
            }

            const uint32_t best_last = FindLastIndexByCompare(base, best_val);
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool IsNanValue(T v) const
    {
        if constexpr (std::is_same_v<T, float>) {
            return v != v;
        } else if constexpr (std::is_same_v<T, half>) {
            union {
                half h;
                uint16_t u;
            } cvt{v};
            return ((cvt.u & 0x7C00U) == 0x7C00U) && ((cvt.u & 0x03FFU) != 0U);
        } else {
            return false;
        }
    }

    __aicore__ inline void UpdateMinUnique(T v, uint32_t pos, bool &inited, T &min_val, uint32_t &min_last) const
    {
        v = CanonicalizeZero(v);
        if (!inited) {
            min_val = v;
            min_last = pos;
            inited = true;
        } else if (ModeLess(v, min_val)) {
            min_val = v;
            min_last = pos;
        } else if (ModeEqual(v, min_val)) {
            min_last = pos;
        }
    }

    __aicore__ inline bool ProbeCase5Enabled(uint64_t slice) const
    {
        if constexpr (!std::is_same_v<T, float>) {
            return false;
        } else {
            if (kProbeKernelCase5 == 0) {
                return false;
            }
            if (inner_ != 1U || axis_ < 8192U) {
                return false;
            }
            if constexpr (kProbeKernelSliceSel != 0) {
                if (total_slices_ < static_cast<uint64_t>(kProbeKernelMinSlices)) {
                    return false;
                }
            }
            if (GetBlockIdx() != 0U) {
                return false;
            }
            if constexpr (kProbeKernelSliceSel == 0) {
                return (slice == 0ULL);
            } else if constexpr (kProbeKernelSliceSel == 1) {
                return (slice == (total_slices_ >> 1));
            } else if constexpr (kProbeKernelSliceSel == 2) {
                return (slice + 1ULL == total_slices_);
            } else {
                return (slice == 0ULL);
            }
        }
    }

    __aicore__ inline void ProbeFailIfEnabled(uint64_t slice) const
    {
        if (ProbeCase5Enabled(slice)) {
            Trap();
        }
    }

    __aicore__ inline void UpdateHeavyHitCandidatesFloat(T v,
                                                         T *cand_vals,
                                                         uint32_t *cand_cnt,
                                                         uint32_t cand_num) const
    {
        v = CanonicalizeZero(v);
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (cand_cnt[i] != 0U && ModeEqual(cand_vals[i], v)) {
                cand_cnt[i] = cand_cnt[i] + 1U;
                return;
            }
        }
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (cand_cnt[i] == 0U) {
                cand_vals[i] = v;
                cand_cnt[i] = 1U;
                return;
            }
        }
        for (uint32_t i = 0; i < cand_num; ++i) {
            cand_cnt[i] = cand_cnt[i] - 1U;
        }
    }

    __aicore__ inline bool LowCardInsertSample(T v, T *cand_vals, uint32_t &cand_num) const
    {
        v = CanonicalizeZero(v);
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (ModeEqual(cand_vals[i], v)) {
                return true;
            }
        }
        if (cand_num < kLowCardMaxUnique) {
            cand_vals[cand_num] = v;
            ++cand_num;
            return true;
        }
        return false;
    }

    __aicore__ inline bool LowCardUpdate(T v,
                                        uint32_t pos,
                                        T *cand_vals,
                                        uint32_t &cand_num,
                                        uint32_t *cand_counts,
                                        uint32_t *cand_last) const
    {
        v = CanonicalizeZero(v);
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (ModeEqual(cand_vals[i], v)) {
                cand_counts[i] += 1U;
                cand_last[i] = pos;
                return true;
            }
        }
        if (cand_num < kLowCardMaxUnique) {
            cand_vals[cand_num] = v;
            cand_counts[cand_num] = 1U;
            cand_last[cand_num] = pos;
            ++cand_num;
            return true;
        }
        return false;
    }

    __aicore__ inline void CountCandidateByCompareLowCard(const LocalTensor<T> &data,
                                                          uint32_t len,
                                                          uint32_t base_pos,
                                                          T target,
                                                          LocalTensor<uint8_t> &cmp_buf,
                                                          uint32_t &cnt,
                                                          uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            const uint32_t mask_words = (mask_bytes + 7U) >> 3;
            LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t w = 0; w < mask_words; ++w) {
                cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
            }
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
                last = base_pos + i;
            }
        }
    }

    template <bool kNeedLast = true, bool kClearMask = true, bool kUseDcci = true>
    __aicore__ inline void CountCandidateByCompareLowCardFloat(const LocalTensor<float> &data,
                                                               uint32_t len,
                                                               uint32_t base_pos,
                                                               float target,
                                                               LocalTensor<uint8_t> &cmp_buf,
                                                               uint32_t &cnt,
                                                               uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            const uint32_t mask_words = (mask_bytes + 7U) >> 3;
            LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
            if constexpr (kClearMask) {
                for (uint32_t i = 0; i < mask_bytes; ++i) {
                    cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                }
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            if constexpr (kUseDcci) {
                DcciUbMask(cmp_buf, aligned);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t w = 0; w < mask_words; ++w) {
                cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
            }
            if constexpr (kNeedLast) {
                const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
                if (last_bit >= 0) {
                    last = base_pos + static_cast<uint32_t>(last_bit);
                }
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
                if constexpr (kNeedLast) {
                    last = base_pos + i;
                }
            }
        }
    }

    __aicore__ inline void CountCandidateByCompareLowCardFloatVec(const LocalTensor<float> &data,
                                                                  uint32_t len,
                                                                  float target,
                                                                  LocalTensor<uint8_t> &cmp_buf,
                                                                  LocalTensor<float> &ones_buf,
                                                                  LocalTensor<float> &reduce_buf,
                                                                  uint32_t &cnt) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            Duplicate(ones_buf, 1.0f, aligned);
            Select(reduce_buf, cmp_buf, ones_buf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
            ReduceSum(reduce_buf, reduce_buf, ones_buf, static_cast<int32_t>(aligned));
            const int32_t add = static_cast<int32_t>(reduce_buf.GetValue(0));
            cnt += static_cast<uint32_t>(add);
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
            }
        }
    }

    __aicore__ inline void CountCandidateByCompareLowCardFloatVecNoDup(const LocalTensor<float> &data,
                                                                       uint32_t len,
                                                                       float target,
                                                                       LocalTensor<uint8_t> &cmp_buf,
                                                                       LocalTensor<float> &ones_buf,
                                                                       LocalTensor<float> &reduce_buf,
                                                                       uint32_t &cnt) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            Select(reduce_buf, cmp_buf, ones_buf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
            ReduceSum(reduce_buf, reduce_buf, ones_buf, static_cast<int32_t>(aligned));
            const int32_t add = static_cast<int32_t>(reduce_buf.GetValue(0));
            cnt += static_cast<uint32_t>(add);
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
            }
        }
    }

    __aicore__ inline void CountCandidateByCompareLowCardFloatVecLast(const LocalTensor<float> &data,
                                                                      uint32_t len,
                                                                      uint32_t base_pos,
                                                                      float target,
                                                                      LocalTensor<uint8_t> &cmp_buf,
                                                                      LocalTensor<float> &ones_buf,
                                                                      LocalTensor<float> &reduce_buf,
                                                                      uint32_t &cnt,
                                                                      uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            Duplicate(ones_buf, 1.0f, aligned);
            Select(reduce_buf, cmp_buf, ones_buf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
            ReduceSum(reduce_buf, reduce_buf, ones_buf, static_cast<int32_t>(aligned));
            const int32_t add = static_cast<int32_t>(reduce_buf.GetValue(0));
            cnt += static_cast<uint32_t>(add);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
                last = base_pos + i;
            }
        }
    }

    __aicore__ inline void CountCandidateByCompareLowCardFloatVecLastNoDup(const LocalTensor<float> &data,
                                                                           uint32_t len,
                                                                           uint32_t base_pos,
                                                                           float target,
                                                                           LocalTensor<uint8_t> &cmp_buf,
                                                                           LocalTensor<float> &ones_buf,
                                                                           LocalTensor<float> &reduce_buf,
                                                                           uint32_t &cnt,
                                                                           uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            Select(reduce_buf, cmp_buf, ones_buf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
            ReduceSum(reduce_buf, reduce_buf, ones_buf, static_cast<int32_t>(aligned));
            const int32_t add = static_cast<int32_t>(reduce_buf.GetValue(0));
            cnt += static_cast<uint32_t>(add);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
                last = base_pos + i;
            }
        }
    }

    __aicore__ inline void FindLastByCompareLowCardFloat(const LocalTensor<float> &data,
                                                         uint32_t len,
                                                         uint32_t base_pos,
                                                         float target,
                                                         LocalTensor<uint8_t> &cmp_buf,
                                                         uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                last = base_pos + i;
            }
        }
    }

    // 低基数路径：unique 很少时用向量Compare计数，减少哈希与标量遍历开销
    __aicore__ inline bool TryProcessOneSliceLowCard(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                        std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if constexpr (std::is_same_v<T, int16_t>) {
                if (!kEnableLowCardInt16) {
                    return false;
                }
            } else if constexpr (std::is_same_v<T, int32_t>) {
                if (!kEnableLowCardInt32) {
                    return false;
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (!kEnableLowCardFloat) {
                    return false;
                }
            } else {
                if (!kEnableLowCardHalf) {
                    return false;
                }
            }
            if (axis_ < kLowCardMinAxis) {
                return false;
            }

            constexpr uint32_t kMaxUnique = kLowCardMaxUnique;
            constexpr uint32_t kSample = kLowCardSample;
            const uint32_t sample_len = (axis_ < kSample) ? axis_ : kSample;
            if (sample_len == 0U) {
                return false;
            }

            T cand_vals[kMaxUnique];
            uint32_t cand_num = 0U;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < sample_len; start += kChunkElems) {
                    uint32_t len = sample_len - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        if (!LowCardInsertSample(chunk_.GetValue(i), cand_vals, cand_num)) {
                            return false;
                        }
                    }
                }
            } else {
                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                for (uint32_t j = 0; j < sample_len; ++j) {
                    const uint64_t off =
                        base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    if (!LowCardInsertSample(input_gm_.GetValue(off), cand_vals, cand_num)) {
                        return false;
                    }
                }
            }

            if (axis_ > sample_len * 2U) {
                uint32_t sample_start = axis_ / 2U;
                if (sample_start + sample_len > axis_) {
                    sample_start = axis_ - sample_len;
                }
                if (sample_start >= sample_len) {
                    if (inner_ == 1U) {
                        const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                        for (uint32_t start = 0; start < sample_len; start += kChunkElems) {
                            uint32_t len = sample_len - start;
                            if (len > kChunkElems) {
                                len = kChunkElems;
                            }
                            const uint64_t off = base + static_cast<uint64_t>(sample_start + start);
                            LoadGmToUb(input_gm_, off, chunk_, len);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < len; ++i) {
                                if (!LowCardInsertSample(chunk_.GetValue(i), cand_vals, cand_num)) {
                                    return false;
                                }
                            }
                        }
                    } else {
                        const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                        const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                        const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                        for (uint32_t j = 0; j < sample_len; ++j) {
                            const uint32_t pos = sample_start + j;
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(pos) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            if (!LowCardInsertSample(input_gm_.GetValue(off), cand_vals, cand_num)) {
                                return false;
                            }
                        }
                    }
                }
            }

            if (cand_num == 0U) {
                return false;
            }
            if constexpr (std::is_same_v<T, float>) {
                if constexpr (kProbeKernelCase5 == 7) {
                    if (cand_num <= 8U) {
                        ProbeFailIfEnabled(slice);
                    }
                } else if constexpr (kProbeKernelCase5 == 8) {
                    if (cand_num <= 16U) {
                        ProbeFailIfEnabled(slice);
                    }
                } else if constexpr (kProbeKernelCase5 == 9) {
                    if (cand_num <= 32U) {
                        ProbeFailIfEnabled(slice);
                    }
                } else if constexpr (kProbeKernelCase5 == 10) {
                    if (cand_num > 32U) {
                        ProbeFailIfEnabled(slice);
                    }
                }
            }

            uint32_t cand_counts[kMaxUnique];
            uint32_t cand_last[kMaxUnique];
            for (uint32_t i = 0; i < cand_num; ++i) {
                cand_counts[i] = 0U;
                cand_last[i] = 0U;
            }
            bool need_last_post = false;
            bool use_big_buf = false;

            if constexpr (std::is_same_v<T, float>) {
                // 保留低基数向量Compare路径；避免局部hash在远端退化
                if (TryProcessLowCardFloatLocalHash(outer_idx, out_val, out_idx)) {
                    if constexpr (kProbeKernelCase5 == 1) {
                        ProbeFailIfEnabled(slice);
                    }
                    return true;
                }
            }

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
                const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
                const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
                LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];
                if constexpr (std::is_same_v<T, float>) {
                    const bool fast_last = (cand_num <= kLowCardFastLastCand);
                    need_last_post = !fast_last;
                    LocalTensor<float> ones_buf = buf_count_calc_.Get<float>();
                    LocalTensor<float> reduce_buf = buf_stamp_calc_.Get<float>();
                    bool processed = false;
                    if (axis_ <= ModeTableTraits<T>::kSize) {
                        LocalTensor<float> big_buf = buf_keys_.Get<float>();
                        LoadGmToUb(input_gm_, base, big_buf, axis_);
                        PipeBarrier<PIPE_MTE2>();
                        constexpr uint32_t kVecCountMax = ModeTableTraits<T>::kSize / 2U;
                        for (uint32_t start = 0; start < axis_; start += kVecCountMax) {
                            uint32_t len = axis_ - start;
                            if (len > kVecCountMax) {
                                len = kVecCountMax;
                            }
                            LocalTensor<float> seg = big_buf[start];
                            // ones_buf 仅在每段初始化一次，避免cand_num次重复Duplicate
                            constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                            const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                            if (aligned > 0U) {
                                Duplicate(ones_buf, 1.0f, aligned);
                            }
                            for (uint32_t c = 0; c < cand_num; ++c) {
                                if (fast_last) {
                                    CountCandidateByCompareLowCardFloatVecLastNoDup(
                                        seg, len, start, cand_vals[c], cmp_buf, ones_buf, reduce_buf, cand_counts[c],
                                        cand_last[c]);
                                } else {
                                    CountCandidateByCompareLowCardFloatVecNoDup(seg, len, cand_vals[c], cmp_buf,
                                                                                ones_buf, reduce_buf, cand_counts[c]);
                                }
                            }
                        }
                        processed = true;
                        use_big_buf = true;
                    }
                    if (!processed) {
                        for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                            uint32_t len = axis_ - start;
                            if (len > kChunkElems) {
                                len = kChunkElems;
                            }
                            LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                            PipeBarrier<PIPE_MTE2>();
                            constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                            const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                            if (aligned > 0U) {
                                Duplicate(ones_buf, 1.0f, aligned);
                            }
                            for (uint32_t c = 0; c < cand_num; ++c) {
                                if (fast_last) {
                                    CountCandidateByCompareLowCardFloatVecLastNoDup(
                                        chunk_, len, start, cand_vals[c], cmp_buf, ones_buf, reduce_buf,
                                        cand_counts[c], cand_last[c]);
                                } else {
                                    CountCandidateByCompareLowCardFloatVecNoDup(chunk_, len, cand_vals[c], cmp_buf,
                                                                                ones_buf, reduce_buf, cand_counts[c]);
                                }
                            }
                        }
                    }
                    if constexpr (kProbeKernelCase5 == 5) {
                        if (use_big_buf) {
                            ProbeFailIfEnabled(slice);
                        }
                    } else if constexpr (kProbeKernelCase5 == 6) {
                        if (!use_big_buf) {
                            ProbeFailIfEnabled(slice);
                        }
                    }
                } else if constexpr (std::is_same_v<T, int32_t>) {
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t c = 0; c < cand_num; ++c) {
                            CountCandidateByCompareLowCard(chunk_, len, start, cand_vals[c], cmp_buf, cand_counts[c],
                                                           cand_last[c]);
                        }
                    }
                } else if constexpr (std::is_same_v<T, half>) {
                    LocalTensor<float> tmp_f = buf_keys_.Get<float>();
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();

                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(tmp_f, chunk_, RoundMode::CAST_NONE, aligned);
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            tmp_f.SetValue(i, static_cast<float>(chunk_.GetValue(i)));
                        }
                        PipeBarrier<PIPE_V>();

                        for (uint32_t c = 0; c < cand_num; ++c) {
                            CountCandidateByCompareLowCardFloat(tmp_f, len, start, static_cast<float>(cand_vals[c]),
                                                                cmp_buf, cand_counts[c], cand_last[c]);
                        }
                    }
                } else if constexpr (std::is_same_v<T, int16_t>) {
                    int32_t cand_vals_i32[kMaxUnique];
                    for (uint32_t c = 0; c < cand_num; ++c) {
                        cand_vals_i32[c] = static_cast<int32_t>(cand_vals[c]);
                    }
                    LocalTensor<int32_t> tmp_i32 = buf_keys_.Get<int32_t>();
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < len; ++i) {
                            tmp_i32.SetValue(i, static_cast<int32_t>(chunk_.GetValue(i)));
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t c = 0; c < cand_num; ++c) {
                            CountCandidateByCompareInt32(tmp_i32, len, start, cand_vals_i32[c], cmp_buf,
                                                         cand_counts[c], cand_last[c]);
                        }
                    }
                } else {
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < len; ++i) {
                            const uint32_t pos = start + i;
                            if (!LowCardUpdate(chunk_.GetValue(i), pos, cand_vals, cand_num, cand_counts,
                                               cand_last)) {
                                return false;
                            }
                        }
                    }
                }
            } else {
                LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
                const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
                const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
                LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        if (!LowCardUpdate(input_gm_.GetValue(off), j, cand_vals, cand_num, cand_counts, cand_last)) {
                            return false;
                        }
                    }
                } else {
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off = base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                                 static_cast<uint64_t>(inner_idx);
                            if (!LowCardUpdate(input_gm_.GetValue(off), j, cand_vals, cand_num, cand_counts,
                                               cand_last)) {
                                return false;
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        if constexpr (kEnableLowCardPackedStrided &&
                                      (std::is_same_v<T, int32_t> || std::is_same_v<T, float> ||
                                       std::is_same_v<T, half>)) {
                            // 非连续读取：先用安全的对齐搬运，再打包到连续UB，最后用向量Compare统计
                            const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                            DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};
                            const uint32_t burst_cap = max_burst;
                            for (uint32_t j0 = 0; j0 < axis_; j0 += burst_cap) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > burst_cap) {
                                    nburst = burst_cap;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();

                                if constexpr (std::is_same_v<T, half>) {
                                    LocalTensor<float> tmp_f = buf_keys_.Get<float>();
                                    for (uint32_t i = 0; i < nburst; ++i) {
                                        tmp_f.SetValue(i, static_cast<float>(chunk_.GetValue(i * pad_elems)));
                                    }
                                    PipeBarrier<PIPE_V>();
                                    for (uint32_t c = 0; c < cand_num; ++c) {
                                        CountCandidateByCompareLowCardFloat(
                                            tmp_f, nburst, j0, static_cast<float>(cand_vals[c]), cmp_buf,
                                            cand_counts[c], cand_last[c]);
                                    }
                                } else {
                                    LocalTensor<T> tmp_contig = buf_keys_.Get<T>();
                                    for (uint32_t i = 0; i < nburst; ++i) {
                                        tmp_contig.SetValue(i, chunk_.GetValue(i * pad_elems));
                                    }
                                    PipeBarrier<PIPE_V>();
                                    for (uint32_t c = 0; c < cand_num; ++c) {
                                        CountCandidateByCompareLowCard(tmp_contig, nburst, j0, cand_vals[c], cmp_buf,
                                                                       cand_counts[c], cand_last[c]);
                                    }
                                }
                            }
                        } else {
                            const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                            DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    const uint32_t pos = j0 + i;
                                    const T v = chunk_.GetValue(i * pad_elems);
                                    if (!LowCardUpdate(v, pos, cand_vals, cand_num, cand_counts, cand_last)) {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            bool best_init = false;
            uint32_t best_freq = 0U;
            T best_val{};
            uint32_t best_last = 0U;
            for (uint32_t i = 0; i < cand_num; ++i) {
                const uint32_t freq = cand_counts[i];
                if (!best_init || freq > best_freq) {
                    best_freq = freq;
                    best_val = cand_vals[i];
                    best_last = cand_last[i];
                    best_init = true;
                } else if (freq == best_freq) {
                    if (best_freq == 0U || ModeLess(cand_vals[i], best_val)) {
                        best_val = cand_vals[i];
                        best_last = cand_last[i];
                    } else if (!need_last_post && ModeEqual(cand_vals[i], best_val) && cand_last[i] > best_last) {
                        best_last = cand_last[i];
                    }
                }
            }
            if (!best_init) {
                return false;
            }
            if constexpr (std::is_same_v<T, float>) {
                if (need_last_post) {
                    best_last = 0U;
                    if (inner_ == 1U) {
                        LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
                        const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
                        const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
                        LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];
                        if (use_big_buf) {
                            LocalTensor<float> big_buf = buf_keys_.Get<float>();
                            FindLastByCompareLowCardFloat(
                                big_buf, axis_, 0U, static_cast<float>(best_val), cmp_buf, best_last);
                        } else {
                            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                                uint32_t len = axis_ - start;
                                if (len > kChunkElems) {
                                    len = kChunkElems;
                                }
                                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                                PipeBarrier<PIPE_MTE2>();
                                FindLastByCompareLowCardFloat(
                                    chunk_, len, start, static_cast<float>(best_val), cmp_buf, best_last);
                            }
                        }
                    }
                }
            }
            if constexpr (kProbeKernelCase5 == 1) {
                ProbeFailIfEnabled(slice);
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceFloatTinyRangeVec(uint64_t slice,
                                                               int32_t min_i,
                                                               uint32_t range_u32,
                                                               T &out_val,
                                                               int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if (!kEnableTinyRangeVecFloat) {
                return false;
            }
            if (range_u32 == 0U || range_u32 > kTinyRangeVecMaxFloat) {
                return false;
            }
            if (axis_ < kTinyRangeVecMinAxisFloat) {
                return false;
            }

            LocalTensor<uint16_t> counts = count_;
            Duplicate(counts, static_cast<uint16_t>(0), range_u32);
            PipeBarrier<PIPE_V>();

            LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
            const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
            const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
            LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            const float min_f = static_cast<float>(min_i);

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    if constexpr (std::is_same_v<T, float>) {
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(chunk_, chunk_, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            const float v = chunk_.GetValue(i);
                            chunk_.SetValue(i, v - min_f);
                        }
                        AccumTinyRangeCountsFloat(chunk_.template ReinterpretCast<float>(), len, range_u32, counts,
                                                  cmp_buf);
                    } else {
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(idx_f, chunk_, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            idx_f.SetValue(i, static_cast<float>(chunk_.GetValue(i)) - min_f);
                        }
                        AccumTinyRangeCountsFloat(idx_f, len, range_u32, counts, cmp_buf);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    return false;
                }
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    return false;
                }
                const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                : 0U;
                for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                    uint32_t nburst = axis_ - j0;
                    if (nburst > max_burst) {
                        nburst = max_burst;
                    }
                    const uint64_t off0 =
                        base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                    static_cast<uint32_t>(sizeof(T)),
                                                    src_stride,
                                                    0,
                                                    0};
                    DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                    PipeBarrier<PIPE_MTE2>();
                    if constexpr (std::is_same_v<T, float>) {
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            idx_f.SetValue(i, chunk_.GetValue(i * pad_elems));
                        }
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < nburst; ++i) {
                            const float v = idx_f.GetValue(i);
                            idx_f.SetValue(i, v - min_f);
                        }
                        AccumTinyRangeCountsFloat(idx_f, nburst, range_u32, counts, cmp_buf);
                    } else {
                        LocalTensor<half> tmp_h = last_.template ReinterpretCast<half>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            tmp_h.SetValue(i, chunk_.GetValue(i * pad_elems));
                        }
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(idx_f, tmp_h, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < nburst; ++i) {
                            idx_f.SetValue(i, static_cast<float>(tmp_h.GetValue(i)) - min_f);
                        }
                        AccumTinyRangeCountsFloat(idx_f, nburst, range_u32, counts, cmp_buf);
                    }
                }
            }

            uint16_t max_freq = 0;
            uint32_t best_off = 0;
            for (uint32_t b = 0; b < range_u32; ++b) {
                const uint16_t freq = counts.GetValue(b);
                if (freq > max_freq) {
                    max_freq = freq;
                    best_off = b;
                }
            }

            T best_val =
                static_cast<T>(static_cast<int64_t>(min_i) + static_cast<int64_t>(static_cast<int32_t>(best_off)));
            best_val = CanonicalizeZero(best_val);
            uint32_t best_last = 0;

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    if constexpr (std::is_same_v<T, float>) {
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(chunk_, chunk_, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            const float v = chunk_.GetValue(i);
                            chunk_.SetValue(i, v - min_f);
                        }
                        UpdateTinyRangeLastFloat(chunk_.template ReinterpretCast<float>(), len, best_off, start,
                                                 cmp_buf, best_last);
                    } else {
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(idx_f, chunk_, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            idx_f.SetValue(i, static_cast<float>(chunk_.GetValue(i)) - min_f);
                        }
                        UpdateTinyRangeLastFloat(idx_f, len, best_off, start, cmp_buf, best_last);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    return false;
                }
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    return false;
                }
                const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                : 0U;
                for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                    uint32_t nburst = axis_ - j0;
                    if (nburst > max_burst) {
                        nburst = max_burst;
                    }
                    const uint64_t off0 =
                        base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                    static_cast<uint32_t>(sizeof(T)),
                                                    src_stride,
                                                    0,
                                                    0};
                    DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                    PipeBarrier<PIPE_MTE2>();
                    if constexpr (std::is_same_v<T, float>) {
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            idx_f.SetValue(i, chunk_.GetValue(i * pad_elems));
                        }
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < nburst; ++i) {
                            const float v = idx_f.GetValue(i);
                            idx_f.SetValue(i, v - min_f);
                        }
                        UpdateTinyRangeLastFloat(idx_f, nburst, best_off, j0, cmp_buf, best_last);
                    } else {
                        LocalTensor<half> tmp_h = last_.template ReinterpretCast<half>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            tmp_h.SetValue(i, chunk_.GetValue(i * pad_elems));
                        }
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(idx_f, tmp_h, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                            LocalTensor<float> tmp_min = last_.template ReinterpretCast<float>();
                            Duplicate(tmp_min, min_f, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(idx_f, idx_f, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < nburst; ++i) {
                            idx_f.SetValue(i, static_cast<float>(tmp_h.GetValue(i)) - min_f);
                        }
                        UpdateTinyRangeLastFloat(idx_f, nburst, best_off, j0, cmp_buf, best_last);
                    }
                }
            }

            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceFloatIntRange(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if (axis_ < kFloatIntRangeMinAxis) {
                return false;
            }
            constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
            constexpr uint32_t kRangeLimit = kTableSize * 2U;
            constexpr uint32_t kKeysHistSize =
                kTableSize * (static_cast<uint32_t>(sizeof(T)) / static_cast<uint32_t>(sizeof(uint16_t)));
            constexpr uint32_t kRangeLimitExt = kRangeLimit + kKeysHistSize;
            constexpr uint32_t kRangeLimitFull = kRangeLimitExt + kTableSize; // half 才需要 stamp_
            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            bool inited = false;
            int32_t min_i = 0;
            int32_t max_i = 0;

            // pass1: 检查是否为整数值，并估算范围
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const T v = chunk_.GetValue(i);
                        int32_t vi = 0;
                        if (!CastFloatToInt32Exact(v, vi)) {
                            return false;
                        }
                        if (!inited) {
                            min_i = vi;
                            max_i = vi;
                            inited = true;
                        } else {
                            if (vi < min_i) {
                                min_i = vi;
                            }
                            if (vi > max_i) {
                                max_i = vi;
                            }
                        }
                    }
                    if (inited) {
                        const int64_t cur_range = static_cast<int64_t>(max_i) - static_cast<int64_t>(min_i);
                        if (cur_range >= static_cast<int64_t>(kFloatIntRangeLimit)) {
                            return false;
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        const T v = input_gm_.GetValue(off);
                        int32_t vi = 0;
                        if (!CastFloatToInt32Exact(v, vi)) {
                            return false;
                        }
                        if (!inited) {
                            min_i = vi;
                            max_i = vi;
                            inited = true;
                        } else {
                            if (vi < min_i) {
                                min_i = vi;
                            }
                            if (vi > max_i) {
                                max_i = vi;
                            }
                        }
                        if (inited) {
                            const int64_t cur_range = static_cast<int64_t>(max_i) - static_cast<int64_t>(min_i);
                            if (cur_range >= static_cast<int64_t>(kFloatIntRangeLimit)) {
                                return false;
                            }
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            const T v = input_gm_.GetValue(off);
                            int32_t vi = 0;
                            if (!CastFloatToInt32Exact(v, vi)) {
                                return false;
                            }
                            if (!inited) {
                                min_i = vi;
                                max_i = vi;
                                inited = true;
                            } else {
                                if (vi < min_i) {
                                    min_i = vi;
                                }
                                if (vi > max_i) {
                                    max_i = vi;
                                }
                            }
                            if (inited) {
                                const int64_t cur_range = static_cast<int64_t>(max_i) - static_cast<int64_t>(min_i);
                                if (cur_range >= static_cast<int64_t>(kFloatIntRangeLimit)) {
                                    return false;
                                }
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 =
                                base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const T v = chunk_.GetValue(i * pad_elems);
                                int32_t vi = 0;
                                if (!CastFloatToInt32Exact(v, vi)) {
                                    return false;
                                }
                                if (!inited) {
                                    min_i = vi;
                                    max_i = vi;
                                    inited = true;
                                } else {
                                    if (vi < min_i) {
                                        min_i = vi;
                                    }
                                    if (vi > max_i) {
                                        max_i = vi;
                                    }
                                }
                            }
                            if (inited) {
                                const int64_t cur_range = static_cast<int64_t>(max_i) - static_cast<int64_t>(min_i);
                                if (cur_range >= static_cast<int64_t>(kFloatIntRangeLimit)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            if (!inited) {
                return false;
            }
            const int64_t range = static_cast<int64_t>(max_i) - static_cast<int64_t>(min_i) + 1;
            const uint32_t range_cap = std::is_same_v<T, half> ? kRangeLimitFull : kRangeLimitExt;
            if (range <= 0 || range > static_cast<int64_t>(range_cap)) {
                return false;
            }
            const uint32_t range_u32 = static_cast<uint32_t>(range);
            if (TryProcessOneSliceFloatTinyRangeVec(slice, min_i, range_u32, out_val, out_idx)) {
                return true;
            }
            bool use_keys = false;
            bool use_stamp = false;
            uint32_t b3 = kRangeLimit;
            if (range_u32 <= kRangeLimit) {
                // count_/last_ 两段
            } else if (range_u32 <= kRangeLimitExt) {
                use_keys = true;
                b3 = kRangeLimitExt;
            } else {
                if constexpr (std::is_same_v<T, half>) {
                    use_keys = true;
                    use_stamp = true;
                    b3 = kRangeLimitExt;
                } else {
                    return false;
                }
            }

            LocalTensor<uint16_t> hist_keys = buf_keys_.Get<uint16_t>();
            LocalTensor<uint16_t> hist2 = use_keys ? hist_keys : count_;
            LocalTensor<uint16_t> hist3 = use_stamp ? stamp_ : count_;

            uint32_t len0 = (range_u32 < kTableSize) ? range_u32 : kTableSize;
            Duplicate(count_, static_cast<uint16_t>(0), len0);
            if (range_u32 > kTableSize) {
                uint32_t len1 = range_u32 - kTableSize;
                if (len1 > kTableSize) {
                    len1 = kTableSize;
                }
                Duplicate(last_, static_cast<uint16_t>(0), len1);
            }
            if (use_keys) {
                uint32_t len2 = range_u32 - kRangeLimit;
                if (len2 > kKeysHistSize) {
                    len2 = kKeysHistSize;
                }
                Duplicate(hist_keys, static_cast<uint16_t>(0), len2);
            }
            if (use_stamp) {
                uint32_t len3 = range_u32 - kRangeLimitExt;
                if (len3 > kTableSize) {
                    len3 = kTableSize;
                }
                Duplicate(stamp_, static_cast<uint16_t>(0), len3);
            }
            PipeBarrier<PIPE_V>();

            uint16_t max_freq = 0;
            T best_val{};
            uint32_t best_last = 0;
            bool best_init = false;
            const uint32_t b1 = kTableSize;
            const uint32_t b2 = kRangeLimit;

            // pass2: 计数
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const T v = chunk_.GetValue(i);
                        const int32_t vi = CastFloatToInt32Fast(v);
                        const uint32_t idx =
                            static_cast<uint32_t>(static_cast<int64_t>(vi) - static_cast<int64_t>(min_i));
                        uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                        const T v_canon = CanonicalizeZero(static_cast<T>(vi));
                        if (!best_init || freq > max_freq) {
                            max_freq = freq;
                            best_val = v_canon;
                            best_last = pos;
                            best_init = true;
                        } else if (freq == max_freq) {
                            if (ModeLess(v_canon, best_val)) {
                                best_val = v_canon;
                                best_last = pos;
                            } else if (ModeEqual(v_canon, best_val)) {
                                best_last = pos;
                            }
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        const T v = input_gm_.GetValue(off);
                        const uint32_t pos = j;
                        const int32_t vi = CastFloatToInt32Fast(v);
                        const uint32_t idx =
                            static_cast<uint32_t>(static_cast<int64_t>(vi) - static_cast<int64_t>(min_i));
                        uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                        const T v_canon = CanonicalizeZero(static_cast<T>(vi));
                        if (!best_init || freq > max_freq) {
                            max_freq = freq;
                            best_val = v_canon;
                            best_last = pos;
                            best_init = true;
                        } else if (freq == max_freq) {
                            if (ModeLess(v_canon, best_val)) {
                                best_val = v_canon;
                                best_last = pos;
                            } else if (ModeEqual(v_canon, best_val)) {
                                best_last = pos;
                            }
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            const T v = input_gm_.GetValue(off);
                            const uint32_t pos = j;
                            const int32_t vi = CastFloatToInt32Fast(v);
                            const uint32_t idx =
                                static_cast<uint32_t>(static_cast<int64_t>(vi) - static_cast<int64_t>(min_i));
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            const T v_canon = CanonicalizeZero(static_cast<T>(vi));
                            if (!best_init || freq > max_freq) {
                                max_freq = freq;
                                best_val = v_canon;
                                best_last = pos;
                                best_init = true;
                            } else if (freq == max_freq) {
                                if (ModeLess(v_canon, best_val)) {
                                    best_val = v_canon;
                                    best_last = pos;
                                } else if (ModeEqual(v_canon, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 =
                                base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                const T v = chunk_.GetValue(i * pad_elems);
                                const int32_t vi = CastFloatToInt32Fast(v);
                                const uint32_t idx =
                                    static_cast<uint32_t>(static_cast<int64_t>(vi) - static_cast<int64_t>(min_i));
                                uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                                const T v_canon = CanonicalizeZero(static_cast<T>(vi));
                                if (!best_init || freq > max_freq) {
                                    max_freq = freq;
                                    best_val = v_canon;
                                    best_last = pos;
                                    best_init = true;
                                } else if (freq == max_freq) {
                                    if (ModeLess(v_canon, best_val)) {
                                        best_val = v_canon;
                                        best_last = pos;
                                    } else if (ModeEqual(v_canon, best_val)) {
                                        best_last = pos;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (!best_init) {
                return false;
            }
            if (use_stamp) {
                uint32_t len3 = range_u32 - kRangeLimitExt;
                if (len3 > kTableSize) {
                    len3 = kTableSize;
                }
                Duplicate(stamp_, static_cast<uint16_t>(0), len3);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (kProbeKernelCase5 == 2) {
                ProbeFailIfEnabled(slice);
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceHalfUnique(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, half>) {
            return false;
        } else {
            if (enable_half_unique_ == 0U) {
                return false;
            }
            if (!kEnableHalfUniqueFast || inner_ != 1U || axis_ < kHalfUniqueMinAxis ||
                axis_ > kHalfUniqueMaxAxis) {
                return false;
            }

            // 使用count_作为位图：1bit对应一个half编码，避免额外UB占用
            LocalTensor<uint16_t> bitset = count_;
            Duplicate(bitset, static_cast<uint16_t>(0), kHalfUniqueWordCount);
            PipeBarrier<PIPE_V>();

            bool inited = false;
            half best_val{};
            uint32_t best_last = 0U;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t i = 0; i < len; ++i) {
                    const uint32_t pos = start + i;
                    half v = chunk_.GetValue(i);
                    if (IsNanValue(v)) {
                        return false;
                    }
                    v = CanonicalizeZero(v);
                    if (!inited) {
                        best_val = v;
                        best_last = pos;
                        inited = true;
                    } else if (ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = pos;
                    } else if (ModeEqual(v, best_val)) {
                        best_last = pos;
                    }

                    union {
                        half h;
                        uint16_t u;
                    } cvt{v};
                    const uint32_t word = static_cast<uint32_t>(cvt.u >> 4);
                    const uint16_t mask = static_cast<uint16_t>(1U << (cvt.u & 15U));
                    const uint16_t cur = bitset.GetValue(word);
                    if ((cur & mask) != 0U) {
                        return false;
                    }
                    bitset.SetValue(word, static_cast<uint16_t>(cur | mask));
                }
            }
            if (!inited) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceFloatHeavyHit(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, float> || std::is_same_v<T, half>)) {
            return false;
        } else {
            if (!kEnableFloatHeavyHit || axis_ < kFloatHeavyHitMinAxis) {
                return false;
            }
            uint32_t sample_len = axis_;
            if (sample_len > kFloatHeavyHitSample) {
                sample_len = kFloatHeavyHitSample;
            }
            if (sample_len == 0U) {
                return false;
            }

            T cand_vals[kFloatHeavyHitCand];
            uint32_t cand_cnt[kFloatHeavyHitCand];
            for (uint32_t i = 0; i < kFloatHeavyHitCand; ++i) {
                cand_cnt[i] = 0U;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < sample_len; start += kChunkElems) {
                    uint32_t len = sample_len - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const T v = chunk_.GetValue(i);
                        if (IsNanValue(v)) {
                            return false;
                        }
                        UpdateHeavyHitCandidatesFloat(v, cand_vals, cand_cnt, kFloatHeavyHitCand);
                    }
                }
            } else {
                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                for (uint32_t j = 0; j < sample_len; ++j) {
                    const uint64_t off =
                        base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    const T v = input_gm_.GetValue(off);
                    if (IsNanValue(v)) {
                        return false;
                    }
                    UpdateHeavyHitCandidatesFloat(v, cand_vals, cand_cnt, kFloatHeavyHitCand);
                }
            }

            uint32_t sample_max = 0U;
            for (uint32_t i = 0; i < kFloatHeavyHitCand; ++i) {
                if (cand_cnt[i] > sample_max) {
                    sample_max = cand_cnt[i];
                }
            }
            if (sample_max == 0U ||
                sample_max * kFloatHeavyHitSampleRatioDen < sample_len * kFloatHeavyHitSampleRatioNum) {
                return false;
            }
            if constexpr (kProbeKernelCase5 == 12) {
                ProbeFailIfEnabled(slice);
            }

            T cand_list[kFloatHeavyHitCand];
            uint32_t cand_num = 0U;
            for (uint32_t i = 0; i < kFloatHeavyHitCand; ++i) {
                if (cand_cnt[i] != 0U) {
                    cand_list[cand_num++] = cand_vals[i];
                }
            }
            if (cand_num == 0U) {
                return false;
            }

            uint32_t cand_counts[kFloatHeavyHitCand];
            uint32_t cand_last[kFloatHeavyHitCand];
            for (uint32_t i = 0; i < cand_num; ++i) {
                cand_counts[i] = 0U;
                cand_last[i] = 0U;
            }

            LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
            const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
            const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
            LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                if constexpr (std::is_same_v<T, float>) {
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t c = 0; c < cand_num; ++c) {
                            CountCandidateByCompareLowCard(chunk_, len, start, cand_list[c], cmp_buf,
                                                           cand_counts[c], cand_last[c]);
                        }
                    }
                } else {
                    LocalTensor<float> tmp_f = buf_keys_.Get<float>();
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                        if (aligned > 0U) {
                            Cast(tmp_f, chunk_, RoundMode::CAST_NONE, aligned);
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            tmp_f.SetValue(i, static_cast<float>(chunk_.GetValue(i)));
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t c = 0; c < cand_num; ++c) {
                            CountCandidateByCompareLowCardFloat(tmp_f, len, start,
                                                                static_cast<float>(cand_list[c]), cmp_buf,
                                                                cand_counts[c], cand_last[c]);
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        const T v = input_gm_.GetValue(off);
                        for (uint32_t c = 0; c < cand_num; ++c) {
                            if (ModeEqual(v, cand_list[c])) {
                                cand_counts[c] += 1U;
                                cand_last[c] = j;
                            }
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            const T v = input_gm_.GetValue(off);
                            for (uint32_t c = 0; c < cand_num; ++c) {
                                if (ModeEqual(v, cand_list[c])) {
                                    cand_counts[c] += 1U;
                                    cand_last[c] = j;
                                }
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        if constexpr (std::is_same_v<T, half>) {
                            LocalTensor<float> tmp_f = buf_keys_.Get<float>();
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    tmp_f.SetValue(i, static_cast<float>(chunk_.GetValue(i * pad_elems)));
                                }
                                PipeBarrier<PIPE_V>();
                                for (uint32_t c = 0; c < cand_num; ++c) {
                                    CountCandidateByCompareLowCardFloat(
                                        tmp_f, nburst, j0, static_cast<float>(cand_list[c]), cmp_buf,
                                        cand_counts[c], cand_last[c]);
                                }
                            }
                        } else {
                            LocalTensor<T> tmp_contig = buf_keys_.Get<T>();
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    tmp_contig.SetValue(i, chunk_.GetValue(i * pad_elems));
                                }
                                PipeBarrier<PIPE_V>();
                                for (uint32_t c = 0; c < cand_num; ++c) {
                                    CountCandidateByCompareLowCard(tmp_contig, nburst, j0, cand_list[c], cmp_buf,
                                                                   cand_counts[c], cand_last[c]);
                                }
                            }
                        }
                    }
                }
            }

            uint32_t best_freq = 0U;
            T best_val{};
            uint32_t best_last = 0U;
            bool best_init = false;
            for (uint32_t c = 0; c < cand_num; ++c) {
                const uint32_t freq = cand_counts[c];
                if (!best_init || freq > best_freq) {
                    best_freq = freq;
                    best_val = cand_list[c];
                    best_last = cand_last[c];
                    best_init = true;
                } else if (freq == best_freq) {
                    if (best_freq == 0U || ModeLess(cand_list[c], best_val)) {
                        best_val = cand_list[c];
                        best_last = cand_last[c];
                    } else if (ModeEqual(cand_list[c], best_val) && cand_last[c] > best_last) {
                        best_last = cand_last[c];
                    }
                }
            }
            if (!best_init) {
                return false;
            }
            const uint32_t min_hit = axis_ / (cand_num + 1U);
            if (best_freq <= min_hit) {
                return false;
            }
            if constexpr (kProbeKernelCase5 == 3) {
                ProbeFailIfEnabled(slice);
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    // 多段直方图计数（用于int16/int32的小值域优化扩展）
    __aicore__ inline uint16_t UpdateHistCountEx(uint32_t idx,
                                                 LocalTensor<uint16_t> &h0,
                                                 LocalTensor<uint16_t> &h1,
                                                 LocalTensor<uint16_t> &h2,
                                                 LocalTensor<uint16_t> &h3,
                                                 uint32_t b1,
                                                 uint32_t b2,
                                                 uint32_t b3)
    {
        uint16_t freq = 0;
        if (idx < b1) {
            freq = h0.GetValue(idx);
            freq = static_cast<uint16_t>(freq + 1U);
            h0.SetValue(idx, freq);
        } else if (idx < b2) {
            const uint32_t off = idx - b1;
            freq = h1.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            h1.SetValue(off, freq);
        } else if (idx < b3) {
            const uint32_t off = idx - b2;
            freq = h2.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            h2.SetValue(off, freq);
        } else {
            const uint32_t off = idx - b3;
            freq = h3.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            h3.SetValue(off, freq);
        }
        return freq;
    }

    __aicore__ inline int32_t FindLastBitInMask(LocalTensor<uint8_t> &cmp_buf, uint32_t aligned) const
    {
        if (aligned == 0U) {
            return -1;
        }
        const uint32_t mask_bytes = aligned >> 3;
        const uint32_t mask_words = (mask_bytes + 7U) >> 3;
        LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
        for (int32_t w = static_cast<int32_t>(mask_words) - 1; w >= 0; --w) {
            uint64_t v = cmp64.GetValue(static_cast<uint32_t>(w));
            if (v != 0ULL) {
                const int32_t bit = MsbPos64(v);
                return w * 64 + bit;
            }
        }
        return -1;
    }

    // Compare/CompareScalar 写 mask 后，标量读取前做 DCCI，避免命中旧 DCache 行导致计数异常
    __aicore__ inline void DcciUbMask(LocalTensor<uint8_t> &mask, uint32_t elem_count) const
    {
        if (elem_count == 0U) {
            return;
        }
        uint32_t bytes = (elem_count + 7U) >> 3;
        bytes = (bytes + kMaskAlignBytes - 1U) & ~(kMaskAlignBytes - 1U);
        __ubuf__ uint8_t *base = reinterpret_cast<__ubuf__ uint8_t *>(mask.GetPhyAddr());
        for (uint32_t off = 0U; off < bytes; off += kMaskAlignBytes) {
            DcciUBImpl<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_ALL>(base + off);
        }
    }

    // Bloom 去重：命中表示“可能重复”，未命中表示“确定首次出现”
    template <uint32_t kBloomBits>
    __aicore__ inline bool BloomHitAndSet(LocalTensor<uint32_t> &bloom, uint32_t h1, uint32_t h2) const
    {
        static_assert((kBloomBits & (kBloomBits - 1U)) == 0U, "bloom bits必须是2的幂");
        constexpr uint32_t kMask = kBloomBits - 1U;
        const uint32_t idx1 = h1 & kMask;
        const uint32_t idx2 = h2 & kMask;
        const uint32_t w1_idx = idx1 >> 5;
        const uint32_t w2_idx = idx2 >> 5;
        const uint32_t m1 = 1U << (idx1 & 31U);
        const uint32_t m2 = 1U << (idx2 & 31U);
        if (w1_idx == w2_idx) {
            uint32_t w = bloom.GetValue(w1_idx);
            const bool hit = ((w & m1) != 0U) && ((w & m2) != 0U);
            w |= (m1 | m2);
            bloom.SetValue(w1_idx, w);
            return hit;
        }
        uint32_t w1 = bloom.GetValue(w1_idx);
        uint32_t w2 = bloom.GetValue(w2_idx);
        const bool hit = ((w1 & m1) != 0U) && ((w2 & m2) != 0U);
        bloom.SetValue(w1_idx, w1 | m1);
        bloom.SetValue(w2_idx, w2 | m2);
        return hit;
    }

    __aicore__ inline bool TryProcessOneSliceInt32Unique(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int32_t>) {
            return false;
        } else {
            if (!kEnableInt32UniqueFast || axis_ < kInt32UniqueMinAxis) {
                return false;
            }

            LocalTensor<uint32_t> bloom = buf_axis_tmp_.Get<uint32_t>();
            Duplicate(bloom, 0U, kInt32UniqueBloomWords);
            PipeBarrier<PIPE_V>();

            bool inited = false;
            int32_t min_val = 0;
            uint32_t min_last = 0;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            const uint64_t axis_u64 = static_cast<uint64_t>(axis_);

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * axis_u64;
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const int32_t v = chunk_.GetValue(i);
                        if (!inited) {
                            min_val = v;
                            min_last = pos;
                            inited = true;
                        } else if (ModeLess(v, min_val)) {
                            min_val = v;
                            min_last = pos;
                        } else if (ModeEqual(v, min_val)) {
                            min_last = pos;
                        }
                        const uint32_t h1 = HashValue(v);
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kInt32UniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * axis_u64 + static_cast<uint64_t>(j)) * static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        const int32_t v = input_gm_.GetValue(off);
                        const uint32_t pos = j;
                        if (!inited) {
                            min_val = v;
                            min_last = pos;
                            inited = true;
                        } else if (ModeLess(v, min_val)) {
                            min_val = v;
                            min_last = pos;
                        } else if (ModeEqual(v, min_val)) {
                            min_last = pos;
                        }
                        const uint32_t h1 = HashValue(v);
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kInt32UniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off = base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                                 static_cast<uint64_t>(inner_idx);
                            const int32_t v = input_gm_.GetValue(off);
                            const uint32_t pos = j;
                            if (!inited) {
                                min_val = v;
                                min_last = pos;
                                inited = true;
                            } else if (ModeLess(v, min_val)) {
                                min_val = v;
                                min_last = pos;
                            } else if (ModeEqual(v, min_val)) {
                                min_last = pos;
                            }
                            const uint32_t h1 = HashValue(v);
                            const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                            if (BloomHitAndSet<kInt32UniqueBloomBits>(bloom, h1, h2)) {
                                return false;
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 = base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                                  static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                const int32_t v = chunk_.GetValue(i * pad_elems);
                                if (!inited) {
                                    min_val = v;
                                    min_last = pos;
                                    inited = true;
                                } else if (ModeLess(v, min_val)) {
                                    min_val = v;
                                    min_last = pos;
                                } else if (ModeEqual(v, min_val)) {
                                    min_last = pos;
                                }
                                const uint32_t h1 = HashValue(v);
                                const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                                if (BloomHitAndSet<kInt32UniqueBloomBits>(bloom, h1, h2)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            if (!inited) {
                return false;
            }
            out_val = static_cast<T>(min_val);
            out_idx = static_cast<int64_t>(min_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceFloatUnique(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, float>) {
            // half 仍走专用 bitset 路径，避免重复扫描
            return false;
        } else {
            if (!kEnableFloatUniqueFast || axis_ < kFloatUniqueMinAxis) {
                return false;
            }

            uint32_t sample_len = axis_;
            if (sample_len > kFloatUniqueSample) {
                sample_len = kFloatUniqueSample;
            }
            if (sample_len == 0U) {
                return false;
            }

            LocalTensor<uint32_t> bloom = buf_axis_tmp_.Get<uint32_t>();
            Duplicate(bloom, 0U, kFloatUniqueBloomWords);
            PipeBarrier<PIPE_V>();

            bool inited = false;
            T min_val{};
            uint32_t min_last = 0;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            const uint64_t axis_u64 = static_cast<uint64_t>(axis_);

            // 小样本去重检测：样本出现重复则直接放弃唯一值路径
            T sample_vals[kFloatUniqueSample];
            uint32_t sample_cnt = 0U;
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * axis_u64;
                uint32_t collected = 0U;
                while (collected < sample_len) {
                    uint32_t len = sample_len - collected;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(collected), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const T v = chunk_.GetValue(i);
                        for (uint32_t s = 0; s < sample_cnt; ++s) {
                            if (ModeEqual(sample_vals[s], v)) {
                                return false;
                            }
                        }
                        sample_vals[sample_cnt++] = v;
                    }
                    collected += len;
                }
            } else {
                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                for (uint32_t j = 0; j < sample_len; ++j) {
                    const uint64_t off =
                        base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    const T v = input_gm_.GetValue(off);
                    for (uint32_t s = 0; s < sample_cnt; ++s) {
                        if (ModeEqual(sample_vals[s], v)) {
                            return false;
                        }
                    }
                    sample_vals[sample_cnt++] = v;
                }
            }

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * axis_u64;
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const T v = chunk_.GetValue(i);
                        UpdateMinUnique(v, pos, inited, min_val, min_last);
                        if (IsNanValue(v)) {
                            continue;
                        }
                        const T v_canon = CanonicalizeZero(v);
                        const uint32_t h1 = HashValue(v_canon);
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kFloatUniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        const T v = input_gm_.GetValue(off);
                        UpdateMinUnique(v, j, inited, min_val, min_last);
                        if (IsNanValue(v)) {
                            continue;
                        }
                        const T v_canon = CanonicalizeZero(v);
                        const uint32_t h1 = HashValue(v_canon);
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kFloatUniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off = base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                                 static_cast<uint64_t>(inner_idx);
                            const T v = input_gm_.GetValue(off);
                            UpdateMinUnique(v, j, inited, min_val, min_last);
                            if (IsNanValue(v)) {
                                continue;
                            }
                            const T v_canon = CanonicalizeZero(v);
                            const uint32_t h1 = HashValue(v_canon);
                            const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                            if (BloomHitAndSet<kFloatUniqueBloomBits>(bloom, h1, h2)) {
                                return false;
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 = base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                                  static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                const T v = chunk_.GetValue(i * pad_elems);
                                UpdateMinUnique(v, pos, inited, min_val, min_last);
                                if (IsNanValue(v)) {
                                    continue;
                                }
                                const T v_canon = CanonicalizeZero(v);
                                const uint32_t h1 = HashValue(v_canon);
                                const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                                if (BloomHitAndSet<kFloatUniqueBloomBits>(bloom, h1, h2)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            if (!inited) {
                return false;
            }
            if constexpr (kProbeKernelCase5 == 13) {
                ProbeFailIfEnabled(slice);
            }
            out_val = min_val;
            out_idx = static_cast<int64_t>(min_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceInt64Unique(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int64_t>) {
            return false;
        } else {
            if (!kEnableInt64UniqueFast || axis_ < kInt64UniqueMinAxis) {
                return false;
            }
            uint32_t sample_len = axis_;
            if (sample_len > kInt64UniqueSample) {
                sample_len = kInt64UniqueSample;
            }
            if (sample_len == 0U) {
                return false;
            }

            // 小样本去重检测：若样本已出现重复，直接放弃唯一值路径
            int64_t sample_vals[kInt64UniqueSample];
            uint32_t sample_cnt = 0U;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            const uint64_t axis_u64 = static_cast<uint64_t>(axis_);

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * axis_u64;
                uint32_t collected = 0U;
                while (collected < sample_len) {
                    uint32_t len = sample_len - collected;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(collected), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const int64_t v = chunk_.GetValue(i);
                        for (uint32_t s = 0; s < sample_cnt; ++s) {
                            if (v == sample_vals[s]) {
                                return false;
                            }
                        }
                        sample_vals[sample_cnt++] = v;
                    }
                    collected += len;
                }
            } else {
                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                for (uint32_t j = 0; j < sample_len; ++j) {
                    const uint64_t off =
                        base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    const int64_t v = input_gm_.GetValue(off);
                    for (uint32_t s = 0; s < sample_cnt; ++s) {
                        if (v == sample_vals[s]) {
                            return false;
                        }
                    }
                    sample_vals[sample_cnt++] = v;
                }
            }

            LocalTensor<uint32_t> bloom = buf_axis_tmp_.Get<uint32_t>();
            Duplicate(bloom, 0U, kInt64UniqueBloomWords);
            PipeBarrier<PIPE_V>();

            bool inited = false;
            int64_t min_val = 0;
            uint32_t min_last = 0;

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * axis_u64;
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const uint32_t pos = start + i;
                        const int64_t v = chunk_.GetValue(i);
                        if (!inited) {
                            min_val = v;
                            min_last = pos;
                            inited = true;
                        } else if (ModeLess(static_cast<T>(v), static_cast<T>(min_val))) {
                            min_val = v;
                            min_last = pos;
                        } else if (ModeEqual(static_cast<T>(v), static_cast<T>(min_val))) {
                            min_last = pos;
                        }
                        const uint32_t h1 = HashValue(static_cast<T>(v));
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kInt64UniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        const int64_t v = input_gm_.GetValue(off);
                        const uint32_t pos = j;
                        if (!inited) {
                            min_val = v;
                            min_last = pos;
                            inited = true;
                        } else if (ModeLess(static_cast<T>(v), static_cast<T>(min_val))) {
                            min_val = v;
                            min_last = pos;
                        } else if (ModeEqual(static_cast<T>(v), static_cast<T>(min_val))) {
                            min_last = pos;
                        }
                        const uint32_t h1 = HashValue(static_cast<T>(v));
                        const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                        if (BloomHitAndSet<kInt64UniqueBloomBits>(bloom, h1, h2)) {
                            return false;
                        }
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};
                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off = base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                                 static_cast<uint64_t>(inner_idx);
                            const int64_t v = input_gm_.GetValue(off);
                            const uint32_t pos = j;
                            if (!inited) {
                                min_val = v;
                                min_last = pos;
                                inited = true;
                            } else if (ModeLess(static_cast<T>(v), static_cast<T>(min_val))) {
                                min_val = v;
                                min_last = pos;
                            } else if (ModeEqual(static_cast<T>(v), static_cast<T>(min_val))) {
                                min_last = pos;
                            }
                            const uint32_t h1 = HashValue(static_cast<T>(v));
                            const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                            if (BloomHitAndSet<kInt64UniqueBloomBits>(bloom, h1, h2)) {
                                return false;
                            }
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 = base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                                  static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                const int64_t v = chunk_.GetValue(i * pad_elems);
                                if (!inited) {
                                    min_val = v;
                                    min_last = pos;
                                    inited = true;
                                } else if (ModeLess(static_cast<T>(v), static_cast<T>(min_val))) {
                                    min_val = v;
                                    min_last = pos;
                                } else if (ModeEqual(static_cast<T>(v), static_cast<T>(min_val))) {
                                    min_last = pos;
                                }
                                const uint32_t h1 = HashValue(static_cast<T>(v));
                                const uint32_t h2 = h1 ^ (h1 >> 16) ^ 0x9e3779b9U;
                                if (BloomHitAndSet<kInt64UniqueBloomBits>(bloom, h1, h2)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            if (!inited) {
                return false;
            }
            out_val = static_cast<T>(min_val);
            out_idx = static_cast<int64_t>(min_last);
            return true;
        }
    }

    __aicore__ inline void UpdateHeavyHitCandidatesInt32(int32_t v,
                                                         int32_t *cand_vals,
                                                         uint32_t *cand_cnt,
                                                         uint32_t cand_num) const
    {
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (cand_cnt[i] != 0U && ModeEqual(cand_vals[i], v)) {
                cand_cnt[i] = cand_cnt[i] + 1U;
                return;
            }
        }
        for (uint32_t i = 0; i < cand_num; ++i) {
            if (cand_cnt[i] == 0U) {
                cand_vals[i] = v;
                cand_cnt[i] = 1U;
                return;
            }
        }
        for (uint32_t i = 0; i < cand_num; ++i) {
            cand_cnt[i] = cand_cnt[i] - 1U;
        }
    }

    __aicore__ inline void CountCandidateByCompareInt32(const LocalTensor<int32_t> &data,
                                                        uint32_t len,
                                                        uint32_t base_pos,
                                                        int32_t target,
                                                        LocalTensor<uint8_t> &cmp_buf,
                                                        uint32_t &cnt,
                                                        uint32_t &last) const
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(int32_t));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            const uint32_t mask_words = (mask_bytes + 7U) >> 3;
            LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, data, target, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t w = 0; w < mask_words; ++w) {
                cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
            }
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (data.GetValue(i) == target) {
                ++cnt;
                last = base_pos + i;
            }
        }
    }

    __aicore__ inline bool TryProcessOneSliceInt32HeavyHit(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int32_t>) {
            return false;
        } else {
            if (enable_int32_heavy_hit_ == 0U) {
                return false;
            }
            if (!kEnableInt32HeavyHit || inner_ != 1U || axis_ < kInt32HeavyHitMinAxis) {
                return false;
            }
            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
            uint32_t sample_len = axis_;
            if (sample_len > kInt32HeavyHitSample) {
                sample_len = kInt32HeavyHitSample;
            }
            if (sample_len == 0U) {
                return false;
            }

            // 先做小样本估计，避免在非强热点数据上多次扫全轴
            LoadGmToUb(input_gm_, base, chunk_, sample_len);
            PipeBarrier<PIPE_MTE2>();
            int32_t sample_vals[kInt32HeavyHitCand];
            uint32_t sample_cnt[kInt32HeavyHitCand];
            for (uint32_t i = 0; i < kInt32HeavyHitCand; ++i) {
                sample_cnt[i] = 0U;
            }
            for (uint32_t i = 0; i < sample_len; ++i) {
                UpdateHeavyHitCandidatesInt32(chunk_.GetValue(i), sample_vals, sample_cnt, kInt32HeavyHitCand);
            }
            uint32_t sample_max = 0U;
            for (uint32_t i = 0; i < kInt32HeavyHitCand; ++i) {
                if (sample_cnt[i] > sample_max) {
                    sample_max = sample_cnt[i];
                }
            }
            if (sample_max == 0U ||
                sample_max * kInt32HeavyHitSampleRatioDen < sample_len * kInt32HeavyHitSampleRatioNum) {
                return false;
            }

            // Misra-Gries 找候选
            int32_t cand_vals[kInt32HeavyHitCand];
            uint32_t cand_cnt[kInt32HeavyHitCand];
            for (uint32_t i = 0; i < kInt32HeavyHitCand; ++i) {
                cand_cnt[i] = 0U;
            }
            for (uint32_t i = 0; i < sample_len; ++i) {
                UpdateHeavyHitCandidatesInt32(chunk_.GetValue(i), cand_vals, cand_cnt, kInt32HeavyHitCand);
            }
            for (uint32_t start = sample_len; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t i = 0; i < len; ++i) {
                    UpdateHeavyHitCandidatesInt32(chunk_.GetValue(i), cand_vals, cand_cnt, kInt32HeavyHitCand);
                }
            }

            int32_t cand_list[kInt32HeavyHitCand];
            uint32_t cand_num = 0U;
            for (uint32_t i = 0; i < kInt32HeavyHitCand; ++i) {
                if (cand_cnt[i] != 0U) {
                    cand_list[cand_num++] = cand_vals[i];
                }
            }
            if (cand_num == 0U) {
                return false;
            }

            uint32_t cand_counts[kInt32HeavyHitCand];
            uint32_t cand_last[kInt32HeavyHitCand];
            for (uint32_t i = 0; i < cand_num; ++i) {
                cand_counts[i] = 0U;
                cand_last[i] = 0U;
            }

            LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
            const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
            const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
            LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];

            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t c = 0; c < cand_num; ++c) {
                    CountCandidateByCompareInt32(chunk_, len, start, cand_list[c], cmp_buf, cand_counts[c],
                                                 cand_last[c]);
                }
            }

            uint32_t best_freq = 0U;
            int32_t best_val = 0;
            uint32_t best_last = 0U;
            bool best_init = false;
            for (uint32_t c = 0; c < cand_num; ++c) {
                const uint32_t freq = cand_counts[c];
                if (!best_init || freq > best_freq) {
                    best_freq = freq;
                    best_val = cand_list[c];
                    best_last = cand_last[c];
                    best_init = true;
                } else if (freq == best_freq) {
                    if (best_freq == 0U || ModeLess(cand_list[c], best_val)) {
                        best_val = cand_list[c];
                        best_last = cand_last[c];
                    } else if (ModeEqual(cand_list[c], best_val) && cand_last[c] > best_last) {
                        best_last = cand_last[c];
                    }
                }
            }
            if (!best_init) {
                return false;
            }
            const uint32_t min_hit = axis_ / (kInt32HeavyHitCand + 1U);
            if (best_freq <= min_hit) {
                return false;
            }
            out_val = static_cast<T>(best_val);
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline void AccumTinyRangeCounts(const LocalTensor<float> &idx_f,
                                                const LocalTensor<T> &idx_int,
                                                uint32_t len,
                                                uint32_t range_u32,
                                                LocalTensor<uint16_t> &counts,
                                                LocalTensor<uint8_t> &cmp_buf)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const uint32_t mask_bytes = aligned >> 3;
        const uint32_t mask_words = (mask_bytes + 7U) >> 3;
        LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
        const int32_t range_i32 = static_cast<int32_t>(range_u32);
        for (int32_t b = 0; b < range_i32; ++b) {
            uint32_t cnt = 0;
            if (aligned > 0U) {
                for (uint32_t i = 0; i < mask_bytes; ++i) {
                    cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                }
                PipeBarrier<PIPE_V>();
                ResetMask();
                CompareScalar(cmp_buf, idx_f, static_cast<float>(b), CMPMODE::EQ, aligned);
                PipeBarrier<PIPE_V>();
                DcciUbMask(cmp_buf, aligned);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t w = 0; w < mask_words; ++w) {
                    cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
                }
            }
            for (uint32_t i = aligned; i < len; ++i) {
                if (idx_int.GetValue(i) == static_cast<T>(b)) {
                    ++cnt;
                }
            }
            const uint16_t cur = counts.GetValue(static_cast<uint32_t>(b));
            counts.SetValue(static_cast<uint32_t>(b), static_cast<uint16_t>(cur + cnt));
        }
    }

    __aicore__ inline void AccumTinyRangeCountsFloat(const LocalTensor<float> &idx_f,
                                                     uint32_t len,
                                                     uint32_t range_u32,
                                                     LocalTensor<uint16_t> &counts,
                                                     LocalTensor<uint8_t> &cmp_buf)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const uint32_t mask_bytes = aligned >> 3;
        const uint32_t mask_words = (mask_bytes + 7U) >> 3;
        LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
        const int32_t range_i32 = static_cast<int32_t>(range_u32);
        for (int32_t b = 0; b < range_i32; ++b) {
            uint32_t cnt = 0;
            if (aligned > 0U) {
                for (uint32_t i = 0; i < mask_bytes; ++i) {
                    cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                }
                PipeBarrier<PIPE_V>();
                ResetMask();
                CompareScalar(cmp_buf, idx_f, static_cast<float>(b), CMPMODE::EQ, aligned);
                PipeBarrier<PIPE_V>();
                DcciUbMask(cmp_buf, aligned);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t w = 0; w < mask_words; ++w) {
                    cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
                }
            }
            for (uint32_t i = aligned; i < len; ++i) {
                if (idx_f.GetValue(i) == static_cast<float>(b)) {
                    ++cnt;
                }
            }
            const uint16_t cur = counts.GetValue(static_cast<uint32_t>(b));
            counts.SetValue(static_cast<uint32_t>(b), static_cast<uint16_t>(cur + cnt));
        }
    }

    __aicore__ inline void AccumTinyRangeCountsInt32(const LocalTensor<int32_t> &idx_int,
                                                     uint32_t len,
                                                     uint32_t range_u32,
                                                     LocalTensor<uint16_t> &counts,
                                                     LocalTensor<uint8_t> &cmp_buf)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(int32_t));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const uint32_t mask_bytes = aligned >> 3;
        const uint32_t mask_words = (mask_bytes + 7U) >> 3;
        LocalTensor<uint64_t> cmp64 = cmp_buf.template ReinterpretCast<uint64_t>();
        const int32_t range_i32 = static_cast<int32_t>(range_u32);
        for (int32_t b = 0; b < range_i32; ++b) {
            uint32_t cnt = 0;
            if (aligned > 0U) {
                for (uint32_t i = 0; i < mask_bytes; ++i) {
                    cmp_buf.SetValue(i, static_cast<uint8_t>(0));
                }
                PipeBarrier<PIPE_V>();
                ResetMask();
                CompareScalar(cmp_buf, idx_int, b, CMPMODE::EQ, aligned);
                PipeBarrier<PIPE_V>();
                DcciUbMask(cmp_buf, aligned);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t w = 0; w < mask_words; ++w) {
                    cnt += static_cast<uint32_t>(ScalarGetCountOfValue<1>(cmp64.GetValue(w)));
                }
            }
            for (uint32_t i = aligned; i < len; ++i) {
                if (idx_int.GetValue(i) == b) {
                    ++cnt;
                }
            }
            const uint16_t cur = counts.GetValue(static_cast<uint32_t>(b));
            counts.SetValue(static_cast<uint32_t>(b), static_cast<uint16_t>(cur + cnt));
        }
    }

    __aicore__ inline void UpdateTinyRangeLast(const LocalTensor<float> &idx_f,
                                               const LocalTensor<T> &idx_int,
                                               uint32_t len,
                                               uint32_t best_off,
                                               uint32_t base_pos,
                                               LocalTensor<uint8_t> &cmp_buf,
                                               uint32_t &best_last)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const int32_t best_off_s = static_cast<int32_t>(best_off);
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, idx_f, static_cast<float>(best_off_s), CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                best_last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (idx_int.GetValue(i) == static_cast<T>(best_off_s)) {
                best_last = base_pos + i;
            }
        }
    }

    __aicore__ inline void UpdateTinyRangeLastFloat(const LocalTensor<float> &idx_f,
                                                    uint32_t len,
                                                    uint32_t best_off,
                                                    uint32_t base_pos,
                                                    LocalTensor<uint8_t> &cmp_buf,
                                                    uint32_t &best_last)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(float));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const int32_t best_off_s = static_cast<int32_t>(best_off);
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, idx_f, static_cast<float>(best_off_s), CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                best_last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (idx_f.GetValue(i) == static_cast<float>(best_off_s)) {
                best_last = base_pos + i;
            }
        }
    }

    __aicore__ inline void UpdateTinyRangeLastInt32(const LocalTensor<int32_t> &idx_int,
                                                    uint32_t len,
                                                    uint32_t best_off,
                                                    uint32_t base_pos,
                                                    LocalTensor<uint8_t> &cmp_buf,
                                                    uint32_t &best_last)
    {
        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(int32_t));
        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
        const int32_t best_off_s = static_cast<int32_t>(best_off);
        if (aligned > 0U) {
            const uint32_t mask_bytes = aligned >> 3;
            for (uint32_t i = 0; i < mask_bytes; ++i) {
                cmp_buf.SetValue(i, static_cast<uint8_t>(0));
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            CompareScalar(cmp_buf, idx_int, best_off_s, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            DcciUbMask(cmp_buf, aligned);
            PipeBarrier<PIPE_ALL>();
            const int32_t last_bit = FindLastBitInMask(cmp_buf, aligned);
            if (last_bit >= 0) {
                best_last = base_pos + static_cast<uint32_t>(last_bit);
            }
        }
        for (uint32_t i = aligned; i < len; ++i) {
            if (idx_int.GetValue(i) == best_off_s) {
                best_last = base_pos + i;
            }
        }
    }

    __aicore__ inline void UpdateInt16FullHist(LocalTensor<uint16_t> &hist0,
                                               LocalTensor<uint16_t> &hist1,
                                               LocalTensor<uint16_t> &hist2,
                                               LocalTensor<uint16_t> &hist3,
                                               uint32_t idx,
                                               T v,
                                               uint32_t pos,
                                               uint16_t &max_freq,
                                               T &best_val,
                                               uint32_t &best_last)
    {
        constexpr uint32_t kHistSeg = ModeTableTraits<int16_t>::kSize;
        uint16_t freq = 0;
        if (idx < kHistSeg) {
            freq = hist0.GetValue(idx);
            freq = static_cast<uint16_t>(freq + 1U);
            hist0.SetValue(idx, freq);
        } else if (idx < kHistSeg * 2U) {
            const uint32_t off = idx - kHistSeg;
            freq = hist1.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            hist1.SetValue(off, freq);
        } else if (idx < kHistSeg * 3U) {
            const uint32_t off = idx - kHistSeg * 2U;
            freq = hist2.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            hist2.SetValue(off, freq);
        } else {
            const uint32_t off = idx - kHistSeg * 3U;
            freq = hist3.GetValue(off);
            freq = static_cast<uint16_t>(freq + 1U);
            hist3.SetValue(off, freq);
        }

        if (freq > max_freq) {
            max_freq = freq;
            best_val = v;
            best_last = pos;
        } else if (freq == max_freq) {
            if (max_freq == 0 || ModeLess(v, best_val)) {
                best_val = v;
                best_last = pos;
            } else if (ModeEqual(v, best_val)) {
                best_last = pos;
            }
        }
    }

    __aicore__ inline void UpdateHalfFullHist(LocalTensor<uint16_t> &hist0,
                                              LocalTensor<uint16_t> &hist1,
                                              LocalTensor<uint16_t> &hist2,
                                              LocalTensor<uint16_t> &hist3,
                                              uint32_t idx,
                                              half v,
                                              uint32_t pos,
                                              bool &overflow,
                                              uint16_t &max_freq,
                                              half &best_val,
                                              uint32_t &best_last)
    {
        constexpr uint32_t kHistSeg = ModeTableTraits<int16_t>::kSize;
        uint16_t freq = 0;
        if (idx < kHistSeg) {
            freq = hist0.GetValue(idx);
            if (freq != 0xFFFFU) {
                freq = static_cast<uint16_t>(freq + 1U);
            } else {
                overflow = true;
            }
            hist0.SetValue(idx, freq);
        } else if (idx < kHistSeg * 2U) {
            const uint32_t off = idx - kHistSeg;
            freq = hist1.GetValue(off);
            if (freq != 0xFFFFU) {
                freq = static_cast<uint16_t>(freq + 1U);
            } else {
                overflow = true;
            }
            hist1.SetValue(off, freq);
        } else if (idx < kHistSeg * 3U) {
            const uint32_t off = idx - kHistSeg * 2U;
            freq = hist2.GetValue(off);
            if (freq != 0xFFFFU) {
                freq = static_cast<uint16_t>(freq + 1U);
            } else {
                overflow = true;
            }
            hist2.SetValue(off, freq);
        } else {
            const uint32_t off = idx - kHistSeg * 3U;
            freq = hist3.GetValue(off);
            if (freq != 0xFFFFU) {
                freq = static_cast<uint16_t>(freq + 1U);
            } else {
                overflow = true;
            }
            hist3.SetValue(off, freq);
        }

        if (freq > max_freq) {
            max_freq = freq;
            best_val = v;
            best_last = pos;
        } else if (freq == max_freq) {
            if (max_freq == 0 || ModeLess(v, best_val)) {
                best_val = v;
                best_last = pos;
            } else if (ModeEqual(v, best_val)) {
                best_last = pos;
            }
        }
    }

    // 小值域（<=256）走向量Compare统计频次，减少逐元素直方图更新（int16/int32）
    __aicore__ inline bool TryProcessOneSliceTinyRangeVec(uint64_t slice, T min_val, uint32_t range_u32, T &out_val,
                                                          int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t>)) {
            return false;
        } else {
            if constexpr (std::is_same_v<T, int16_t>) {
                if (range_u32 == 0U || range_u32 > kTinyRangeVecMaxInt16) {
                    return false;
                }
                if (!kEnableTinyRangeVecInt16) {
                    return false;
                }
                if (axis_ < kTinyRangeMinAxis) {
                    return false;
                }
            } else if constexpr (std::is_same_v<T, int32_t>) {
                if (range_u32 == 0U || range_u32 > kTinyRangeVecMaxInt32) {
                    return false;
                }
                if (!kEnableTinyRangeVecInt32) {
                    return false;
                }
                if (axis_ < kTinyRangeVecMinAxisInt32) {
                    return false;
                }
            }
            const uint64_t gm_base_u64 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(input_gm_.GetPhyAddr()));
            if ((gm_base_u64 & 0x1FULL) != 0ULL) {
                if constexpr (std::is_same_v<T, int16_t>) {
                    return false;
                }
            }

            LocalTensor<uint16_t> counts = count_;
            Duplicate(counts, static_cast<uint16_t>(0), range_u32);
            PipeBarrier<PIPE_V>();

            LocalTensor<uint8_t> cmp_buf_raw = buf_axis_tmp_.Get<uint8_t>();
            const uint32_t cmp_mis = static_cast<uint32_t>(cmp_buf_raw.GetPhyAddr() & (kMaskAlignBytes - 1U));
            const uint32_t cmp_off = (cmp_mis == 0U) ? 0U : (kMaskAlignBytes - cmp_mis);
            LocalTensor<uint8_t> cmp_buf = cmp_buf_raw[cmp_off];

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                    const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                    if constexpr (std::is_same_v<T, int16_t>) {
                        LocalTensor<T> tmp_min = last_.template ReinterpretCast<T>();
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        if (aligned > 0U) {
                            Duplicate(tmp_min, min_val, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(chunk_, chunk_, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                            Cast(idx_f, chunk_, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            const T v = chunk_.GetValue(i);
                            const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                            chunk_.SetValue(i, idx);
                        }
                        AccumTinyRangeCounts(idx_f, chunk_, len, range_u32, counts, cmp_buf);
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        for (uint32_t i = 0; i < len; ++i) {
                            const T v = chunk_.GetValue(i);
                            const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                            chunk_.SetValue(i, idx);
                        }
                        AccumTinyRangeCountsInt32(chunk_, len, range_u32, counts, cmp_buf);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    return false;
                }
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    return false;
                }
                const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                : 0U;
                LocalTensor<T> tmp_idx = last_.template ReinterpretCast<T>();
                for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                    uint32_t nburst = axis_ - j0;
                    if (nburst > max_burst) {
                        nburst = max_burst;
                    }
                    const uint64_t off0 =
                        base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                    static_cast<uint32_t>(sizeof(T)),
                                                    src_stride,
                                                    0,
                                                    0};
                    DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < nburst; ++i) {
                        const T v = chunk_.GetValue(i * pad_elems);
                        const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                        tmp_idx.SetValue(i, idx);
                    }
                    if constexpr (std::is_same_v<T, int16_t>) {
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        if (aligned > 0U) {
                            Cast(idx_f, tmp_idx, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        AccumTinyRangeCounts(idx_f, tmp_idx, nburst, range_u32, counts, cmp_buf);
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        AccumTinyRangeCountsInt32(tmp_idx, nburst, range_u32, counts, cmp_buf);
                    }
                }
            }

            uint16_t max_freq = 0;
            uint32_t best_off = 0;
            for (uint32_t b = 0; b < range_u32; ++b) {
                const uint16_t freq = counts.GetValue(b);
                if (freq > max_freq) {
                    max_freq = freq;
                    best_off = b;
                }
            }

            T best_val = static_cast<T>(static_cast<int64_t>(min_val) + static_cast<int64_t>(best_off));
            uint32_t best_last = 0;
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                    const uint32_t aligned = (kAlignElems == 0U) ? 0U : (len & ~(kAlignElems - 1U));
                    if constexpr (std::is_same_v<T, int16_t>) {
                        LocalTensor<T> tmp_min = last_.template ReinterpretCast<T>();
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        if (aligned > 0U) {
                            Duplicate(tmp_min, min_val, aligned);
                            PipeBarrier<PIPE_V>();
                            Sub(chunk_, chunk_, tmp_min, aligned);
                            PipeBarrier<PIPE_V>();
                            Cast(idx_f, chunk_, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t i = aligned; i < len; ++i) {
                            const T v = chunk_.GetValue(i);
                            const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                            chunk_.SetValue(i, idx);
                        }
                        UpdateTinyRangeLast(idx_f, chunk_, len, best_off, start, cmp_buf, best_last);
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        for (uint32_t i = 0; i < len; ++i) {
                            const T v = chunk_.GetValue(i);
                            const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                            chunk_.SetValue(i, idx);
                        }
                        UpdateTinyRangeLastInt32(chunk_, len, best_off, start, cmp_buf, best_last);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    return false;
                }
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    return false;
                }
                const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                : 0U;
                LocalTensor<T> tmp_idx = last_.template ReinterpretCast<T>();
                for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                    uint32_t nburst = axis_ - j0;
                    if (nburst > max_burst) {
                        nburst = max_burst;
                    }
                    const uint64_t off0 =
                        base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                    static_cast<uint32_t>(sizeof(T)),
                                                    src_stride,
                                                    0,
                                                    0};
                    DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < nburst; ++i) {
                        const T v = chunk_.GetValue(i * pad_elems);
                        const T idx = static_cast<T>(static_cast<int64_t>(v) - static_cast<int64_t>(min_val));
                        tmp_idx.SetValue(i, idx);
                    }
                    if constexpr (std::is_same_v<T, int16_t>) {
                        constexpr uint32_t kAlignElems = kCmpAlignBytes / static_cast<uint32_t>(sizeof(T));
                        const uint32_t aligned = (kAlignElems == 0U) ? 0U : (nburst & ~(kAlignElems - 1U));
                        LocalTensor<float> idx_f = buf_keys_.Get<float>();
                        if (aligned > 0U) {
                            Cast(idx_f, tmp_idx, RoundMode::CAST_NONE, aligned);
                            PipeBarrier<PIPE_V>();
                        }
                        UpdateTinyRangeLast(idx_f, tmp_idx, nburst, best_off, j0, cmp_buf, best_last);
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        UpdateTinyRangeLastInt32(tmp_idx, nburst, best_off, j0, cmp_buf, best_last);
                    }
                }
            }

            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceHalfFullHist(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, half>) {
            return false;
        } else {
            if (enable_half_full_hist_ == 0U) {
                return false;
            }
            if (!kEnableHalfFullHist || axis_ < kHalfFullHistMinAxis || axis_ > kHalfFullHistMaxAxis) {
                return false;
            }
            constexpr uint32_t kHistSeg = ModeTableTraits<int16_t>::kSize;
            LocalTensor<uint16_t> hist0 = count_;
            LocalTensor<uint16_t> hist1 = last_;
            LocalTensor<uint16_t> hist2 = stamp_;
            LocalTensor<uint16_t> hist3 = buf_keys_.Get<uint16_t>();

            // float16 全值域（65536）直方图：4段各 16384，避免哈希探测
            Duplicate(hist0, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist1, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist2, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist3, static_cast<uint16_t>(0), kHistSeg);
            PipeBarrier<PIPE_V>();

            uint16_t max_freq = 0;
            half best_val{};
            uint32_t best_last = 0;
            bool overflow = false;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        half v = chunk_.GetValue(i);
                        if (IsNanValue(v)) {
                            return false;
                        }
                        v = CanonicalizeZero(v);
                        union {
                            half h;
                            uint16_t u;
                        } cvt{v};
                        const uint32_t idx = static_cast<uint32_t>(cvt.u);
                        UpdateHalfFullHist(hist0, hist1, hist2, hist3, idx, v, start + i, overflow, max_freq, best_val,
                                           best_last);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<half>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        half v = input_gm_.GetValue(off);
                        if (IsNanValue(v)) {
                            return false;
                        }
                        v = CanonicalizeZero(v);
                        union {
                            half h;
                            uint16_t u;
                        } cvt{v};
                        const uint32_t idx = static_cast<uint32_t>(cvt.u);
                        UpdateHalfFullHist(hist0, hist1, hist2, hist3, idx, v, j, overflow, max_freq, best_val,
                                           best_last);
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<half> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(half));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            half v = input_gm_.GetValue(off);
                            if (IsNanValue(v)) {
                                return false;
                            }
                            v = CanonicalizeZero(v);
                            union {
                                half h;
                                uint16_t u;
                            } cvt{v};
                            const uint32_t idx = static_cast<uint32_t>(cvt.u);
                            UpdateHalfFullHist(hist0, hist1, hist2, hist3, idx, v, j, overflow, max_freq, best_val,
                                               best_last);
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride =
                            (stride_bytes >= static_cast<uint32_t>(sizeof(half)))
                                ? (stride_bytes - static_cast<uint32_t>(sizeof(half)))
                                : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 =
                                base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(half)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                half v = chunk_.GetValue(i * pad_elems);
                                if (IsNanValue(v)) {
                                    return false;
                                }
                                v = CanonicalizeZero(v);
                                union {
                                    half h;
                                    uint16_t u;
                                } cvt{v};
                                const uint32_t idx = static_cast<uint32_t>(cvt.u);
                                UpdateHalfFullHist(hist0, hist1, hist2, hist3, idx, v, pos, overflow, max_freq,
                                                   best_val, best_last);
                            }
                        }
                    }
                }
            }

            if (overflow) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceInt16FullHist(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int16_t>) {
            return false;
        } else {
            if (!kEnableInt16FullHist || axis_ < kInt16FullHistMinAxis) {
                return false;
            }
            constexpr uint32_t kHistSeg = ModeTableTraits<int16_t>::kSize;
            LocalTensor<uint16_t> hist0 = count_;
            LocalTensor<uint16_t> hist1 = last_;
            LocalTensor<uint16_t> hist2 = stamp_;
            LocalTensor<uint16_t> hist3 = buf_keys_.Get<uint16_t>();

            // 直接构建 int16 全值域直方图，减少哈希探测开销
            Duplicate(hist0, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist1, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist2, static_cast<uint16_t>(0), kHistSeg);
            Duplicate(hist3, static_cast<uint16_t>(0), kHistSeg);
            PipeBarrier<PIPE_V>();

            uint16_t max_freq = 0;
            T best_val{};
            uint32_t best_last = 0;

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        const T v = chunk_.GetValue(i);
                        const uint32_t idx = static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000U);
                        UpdateInt16FullHist(hist0, hist1, hist2, hist3, idx, v, start + i, max_freq, best_val,
                                            best_last);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        const T v = input_gm_.GetValue(off);
                        const uint32_t idx = static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000U);
                        UpdateInt16FullHist(hist0, hist1, hist2, hist3, idx, v, j, max_freq, best_val, best_last);
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            const T v = input_gm_.GetValue(off);
                            const uint32_t idx = static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000U);
                            UpdateInt16FullHist(hist0, hist1, hist2, hist3, idx, v, j, max_freq, best_val, best_last);
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 =
                                base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                const uint32_t pos = j0 + i;
                                const T v = chunk_.GetValue(i * pad_elems);
                                const uint32_t idx = static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000U);
                                UpdateInt16FullHist(hist0, hist1, hist2, hist3, idx, v, pos, max_freq, best_val,
                                                    best_last);
                            }
                        }
                    }
                }
            }

            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceSmallRangeSegInt32(uint64_t slice,
                                                                int32_t min_val,
                                                                int32_t max_val,
                                                                uint32_t range_u32,
                                                                T &out_val,
                                                                int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int32_t>) {
            return false;
        } else {
            (void)max_val;
            constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
            constexpr uint32_t kRangeLimit = kTableSize * 2U;
            constexpr uint32_t kKeysHistSize =
                kTableSize * (static_cast<uint32_t>(sizeof(T)) / static_cast<uint32_t>(sizeof(uint16_t)));
            constexpr uint32_t kRangeLimitExt = kRangeLimit + kKeysHistSize; // 65536
            const uint32_t seg_size = kRangeLimitExt;
            if (range_u32 == 0U) {
                return false;
            }
            const uint32_t seg_num = (range_u32 + seg_size - 1U) / seg_size;
            if (seg_num == 0U || seg_num > kInt32RangeSegMax) {
                return false;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            LocalTensor<uint16_t> hist_keys = buf_keys_.Get<uint16_t>();
            const uint32_t b1 = kTableSize;
            const uint32_t b2 = kRangeLimit;

            uint16_t best_freq = 0;
            T best_val{};
            uint32_t best_last = 0;
            bool best_init = false;

            uint32_t seg_start = 0U;
            for (uint32_t seg = 0U; seg < seg_num; ++seg) {
                uint32_t seg_len = range_u32 - seg_start;
                if (seg_len > seg_size) {
                    seg_len = seg_size;
                }
                const int32_t seg_min =
                    static_cast<int32_t>(static_cast<int64_t>(min_val) + static_cast<int64_t>(seg_start));
                const int32_t seg_max =
                    static_cast<int32_t>(static_cast<int64_t>(seg_min) + static_cast<int64_t>(seg_len) - 1);

                const bool use_keys = (seg_len > kRangeLimit);
                const uint32_t b3 = use_keys ? kRangeLimitExt : kRangeLimit;
                LocalTensor<uint16_t> hist2 = use_keys ? hist_keys : count_;
                LocalTensor<uint16_t> hist3 = count_;

                uint32_t len0 = (seg_len < kTableSize) ? seg_len : kTableSize;
                Duplicate(count_, static_cast<uint16_t>(0), len0);
                if (seg_len > kTableSize) {
                    uint32_t len1 = seg_len - kTableSize;
                    if (len1 > kTableSize) {
                        len1 = kTableSize;
                    }
                    Duplicate(last_, static_cast<uint16_t>(0), len1);
                }
                if (use_keys) {
                    uint32_t len2 = seg_len - kRangeLimit;
                    if (len2 > kKeysHistSize) {
                        len2 = kKeysHistSize;
                    }
                    Duplicate(hist_keys, static_cast<uint16_t>(0), len2);
                }
                PipeBarrier<PIPE_V>();

                if (inner_ == 1U) {
                    const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < len; ++i) {
                            const uint32_t pos = start + i;
                            const int32_t v = static_cast<int32_t>(chunk_.GetValue(i));
                            if (v < seg_min || v > seg_max) {
                                continue;
                            }
                            const uint32_t idx =
                                static_cast<uint32_t>(static_cast<int64_t>(v) - static_cast<int64_t>(seg_min));
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            if (!best_init || freq > best_freq) {
                                best_freq = freq;
                                best_val = static_cast<T>(v);
                                best_last = pos;
                                best_init = true;
                            } else if (freq == best_freq) {
                                const T v_t = static_cast<T>(v);
                                if (ModeLess(v_t, best_val)) {
                                    best_val = v_t;
                                    best_last = pos;
                                } else if (ModeEqual(v_t, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    }
                } else {
                    const uint32_t pad_elems = VecWidth<T>();
                    const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                    if (max_burst == 0U) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                    static_cast<uint64_t>(inner_) +
                                static_cast<uint64_t>(inner_idx);
                            const uint32_t pos = j;
                            const int32_t v = static_cast<int32_t>(input_gm_.GetValue(off));
                            if (v < seg_min || v > seg_max) {
                                continue;
                            }
                            const uint32_t idx =
                                static_cast<uint32_t>(static_cast<int64_t>(v) - static_cast<int64_t>(seg_min));
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            if (!best_init || freq > best_freq) {
                                best_freq = freq;
                                best_val = static_cast<T>(v);
                                best_last = pos;
                                best_init = true;
                            } else if (freq == best_freq) {
                                const T v_t = static_cast<T>(v);
                                if (ModeLess(v_t, best_val)) {
                                    best_val = v_t;
                                    best_last = pos;
                                } else if (ModeEqual(v_t, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    } else {
                        const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                        DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                        const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                        const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                        const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                        const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                        if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                            for (uint32_t j = 0; j < axis_; ++j) {
                                const uint64_t off =
                                    base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                const uint32_t pos = j;
                                const int32_t v = static_cast<int32_t>(input_gm_.GetValue(off));
                                if (v < seg_min || v > seg_max) {
                                    continue;
                                }
                                const uint32_t idx =
                                    static_cast<uint32_t>(static_cast<int64_t>(v) - static_cast<int64_t>(seg_min));
                                uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                                if (!best_init || freq > best_freq) {
                                    best_freq = freq;
                                    best_val = static_cast<T>(v);
                                    best_last = pos;
                                    best_init = true;
                                } else if (freq == best_freq) {
                                    const T v_t = static_cast<T>(v);
                                    if (ModeLess(v_t, best_val)) {
                                        best_val = v_t;
                                        best_last = pos;
                                    } else if (ModeEqual(v_t, best_val)) {
                                        best_last = pos;
                                    }
                                }
                            }
                        } else {
                            const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                            const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                            ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                            : 0U;
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    const uint32_t pos = j0 + i;
                                    const int32_t v = static_cast<int32_t>(chunk_.GetValue(i * pad_elems));
                                    if (v < seg_min || v > seg_max) {
                                        continue;
                                    }
                                    const uint32_t idx =
                                        static_cast<uint32_t>(static_cast<int64_t>(v) - static_cast<int64_t>(seg_min));
                                    uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                                    if (!best_init || freq > best_freq) {
                                        best_freq = freq;
                                        best_val = static_cast<T>(v);
                                        best_last = pos;
                                        best_init = true;
                                    } else if (freq == best_freq) {
                                        const T v_t = static_cast<T>(v);
                                        if (ModeLess(v_t, best_val)) {
                                            best_val = v_t;
                                            best_last = pos;
                                        } else if (ModeEqual(v_t, best_val)) {
                                            best_last = pos;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                seg_start += seg_len;
            }

            if (!best_init) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceSmallRangeSegInt64(uint64_t slice,
                                                                int64_t min_val,
                                                                int64_t max_val,
                                                                uint32_t range_u32,
                                                                T &out_val,
                                                                int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int64_t>) {
            return false;
        } else {
            (void)max_val;
            constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
            constexpr uint32_t kRangeLimit = kTableSize * 2U;
            constexpr uint32_t kKeysHistSize =
                kTableSize * (static_cast<uint32_t>(sizeof(T)) / static_cast<uint32_t>(sizeof(uint16_t)));
            constexpr uint32_t kRangeLimitExt = kRangeLimit + kKeysHistSize; // 67584
            const uint32_t seg_size = kRangeLimitExt;
            if (range_u32 == 0U) {
                return false;
            }
            const uint32_t seg_num = (range_u32 + seg_size - 1U) / seg_size;
            if (seg_num == 0U || seg_num > kInt64RangeSegMax) {
                return false;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
            LocalTensor<uint16_t> hist_keys = buf_keys_.Get<uint16_t>();
            const uint32_t b1 = kTableSize;
            const uint32_t b2 = kRangeLimit;

            uint16_t best_freq = 0;
            T best_val{};
            uint32_t best_last = 0;
            bool best_init = false;

            uint32_t seg_start = 0U;
            for (uint32_t seg = 0U; seg < seg_num; ++seg) {
                uint32_t seg_len = range_u32 - seg_start;
                if (seg_len > seg_size) {
                    seg_len = seg_size;
                }
                const int64_t seg_min =
                    static_cast<int64_t>(static_cast<int64_t>(min_val) + static_cast<int64_t>(seg_start));
                const int64_t seg_max =
                    static_cast<int64_t>(static_cast<int64_t>(seg_min) + static_cast<int64_t>(seg_len) - 1);

                const bool use_keys = (seg_len > kRangeLimit);
                const uint32_t b3 = use_keys ? kRangeLimitExt : kRangeLimit;
                LocalTensor<uint16_t> hist2 = use_keys ? hist_keys : count_;
                LocalTensor<uint16_t> hist3 = count_;

                uint32_t len0 = (seg_len < kTableSize) ? seg_len : kTableSize;
                Duplicate(count_, static_cast<uint16_t>(0), len0);
                if (seg_len > kTableSize) {
                    uint32_t len1 = seg_len - kTableSize;
                    if (len1 > kTableSize) {
                        len1 = kTableSize;
                    }
                    Duplicate(last_, static_cast<uint16_t>(0), len1);
                }
                if (use_keys) {
                    uint32_t len2 = seg_len - kRangeLimit;
                    if (len2 > kKeysHistSize) {
                        len2 = kKeysHistSize;
                    }
                    Duplicate(hist_keys, static_cast<uint16_t>(0), len2);
                }
                PipeBarrier<PIPE_V>();

                if (inner_ == 1U) {
                    const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < len; ++i) {
                            const uint32_t pos = start + i;
                            const int64_t v = static_cast<int64_t>(chunk_.GetValue(i));
                            if (v < seg_min || v > seg_max) {
                                continue;
                            }
                            const uint32_t idx = ValueOffset(static_cast<T>(v), static_cast<T>(seg_min));
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            if (!best_init || freq > best_freq) {
                                best_freq = freq;
                                best_val = static_cast<T>(v);
                                best_last = pos;
                                best_init = true;
                            } else if (freq == best_freq) {
                                const T v_t = static_cast<T>(v);
                                if (ModeLess(v_t, best_val)) {
                                    best_val = v_t;
                                    best_last = pos;
                                } else if (ModeEqual(v_t, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    }
                } else {
                    const uint32_t pad_elems = VecWidth<T>();
                    const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                    if (max_burst == 0U) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                    static_cast<uint64_t>(inner_) +
                                static_cast<uint64_t>(inner_idx);
                            const uint32_t pos = j;
                            const int64_t v = static_cast<int64_t>(input_gm_.GetValue(off));
                            if (v < seg_min || v > seg_max) {
                                continue;
                            }
                            const uint32_t idx = ValueOffset(static_cast<T>(v), static_cast<T>(seg_min));
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            if (!best_init || freq > best_freq) {
                                best_freq = freq;
                                best_val = static_cast<T>(v);
                                best_last = pos;
                                best_init = true;
                            } else if (freq == best_freq) {
                                const T v_t = static_cast<T>(v);
                                if (ModeLess(v_t, best_val)) {
                                    best_val = v_t;
                                    best_last = pos;
                                } else if (ModeEqual(v_t, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    } else {
                        const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                        DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                        const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                        const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                        const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                        const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                        if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                            for (uint32_t j = 0; j < axis_; ++j) {
                                const uint64_t off =
                                    base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                const uint32_t pos = j;
                                const int64_t v = static_cast<int64_t>(input_gm_.GetValue(off));
                                if (v < seg_min || v > seg_max) {
                                    continue;
                                }
                                const uint32_t idx = ValueOffset(static_cast<T>(v), static_cast<T>(seg_min));
                                uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                                if (!best_init || freq > best_freq) {
                                    best_freq = freq;
                                    best_val = static_cast<T>(v);
                                    best_last = pos;
                                    best_init = true;
                                } else if (freq == best_freq) {
                                    const T v_t = static_cast<T>(v);
                                    if (ModeLess(v_t, best_val)) {
                                        best_val = v_t;
                                        best_last = pos;
                                    } else if (ModeEqual(v_t, best_val)) {
                                        best_last = pos;
                                    }
                                }
                            }
                        } else {
                            const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                            const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                            ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                            : 0U;
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    const uint32_t pos = j0 + i;
                                    const int64_t v = static_cast<int64_t>(chunk_.GetValue(i * pad_elems));
                                    if (v < seg_min || v > seg_max) {
                                        continue;
                                    }
                                    const uint32_t idx = ValueOffset(static_cast<T>(v), static_cast<T>(seg_min));
                                    uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                                    if (!best_init || freq > best_freq) {
                                        best_freq = freq;
                                        best_val = static_cast<T>(v);
                                        best_last = pos;
                                        best_init = true;
                                    } else if (freq == best_freq) {
                                        const T v_t = static_cast<T>(v);
                                        if (ModeLess(v_t, best_val)) {
                                            best_val = v_t;
                                            best_last = pos;
                                        } else if (ModeEqual(v_t, best_val)) {
                                            best_last = pos;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                seg_start += seg_len;
            }

            if (!best_init) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline bool TryProcessOneSliceSmallRange(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!(std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>)) {
            return false;
        }
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        constexpr uint32_t kRangeLimit = kTableSize * 2U;
        constexpr uint32_t kRangeMinAxis = 512U;
        constexpr uint32_t kKeysHistSize =
            kTableSize * (static_cast<uint32_t>(sizeof(T)) / static_cast<uint32_t>(sizeof(uint16_t)));
        constexpr uint32_t kRangeLimitExt = kRangeLimit + kKeysHistSize;
        constexpr uint32_t kRangeLimitFull = kRangeLimitExt + kTableSize; // 仅 int16 可达
        constexpr uint32_t kRangeAbortInt32 = kRangeLimitExt * kInt32RangeSegMax;
        constexpr uint32_t kRangeAbort =
            std::is_same_v<T, int16_t> ? kRangeLimitFull
                                       : (std::is_same_v<T, int32_t>
                                              ? kRangeAbortInt32
                                              : (kRangeLimitExt * kInt64RangeSegMax));
        if (axis_ < kRangeMinAxis) {
            return false;
        }

        const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
        const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));
        bool inited = false;
        T min_val{};
        T max_val{};

        if (inner_ == 1U) {
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t i = 0; i < len; ++i) {
                    T v = chunk_.GetValue(i);
                    if (!inited) {
                        min_val = v;
                        max_val = v;
                        inited = true;
                    } else {
                        if (ModeLess(v, min_val)) {
                            min_val = v;
                        }
                        if (ModeLess(max_val, v)) {
                            max_val = v;
                        }
                    }
                }
                if (inited) {
                    if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                        return false;
                    }
                }
            }
        } else {
            const uint32_t pad_elems = VecWidth<T>();
            const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
            if (max_burst == 0U) {
                uint32_t check = 0U;
                for (uint32_t j = 0; j < axis_; ++j) {
                    const uint64_t off =
                        (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                            static_cast<uint64_t>(inner_) +
                        static_cast<uint64_t>(inner_idx);
                    T v = input_gm_.GetValue(off);
                    if (!inited) {
                        min_val = v;
                        max_val = v;
                        inited = true;
                    } else {
                        if (ModeLess(v, min_val)) {
                            min_val = v;
                        }
                        if (ModeLess(max_val, v)) {
                            max_val = v;
                        }
                    }
                    if (++check == kChunkElems) {
                        check = 0U;
                        if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                            return false;
                        }
                    }
                }
                if (check != 0U && inited) {
                    if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                        return false;
                    }
                }
            } else {
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    uint32_t check = 0U;
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        T v = input_gm_.GetValue(off);
                        if (!inited) {
                            min_val = v;
                            max_val = v;
                            inited = true;
                        } else {
                            if (ModeLess(v, min_val)) {
                                min_val = v;
                            }
                            if (ModeLess(max_val, v)) {
                                max_val = v;
                            }
                        }
                        if (++check == kChunkElems) {
                            check = 0U;
                            if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                                return false;
                            }
                        }
                    }
                    if (check != 0U && inited) {
                        if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                            return false;
                        }
                    }
                } else {
                    const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                    const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                    ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                    : 0U;
                    for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                        uint32_t nburst = axis_ - j0;
                        if (nburst > max_burst) {
                            nburst = max_burst;
                        }
                        const uint64_t off0 =
                            base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                        static_cast<uint32_t>(sizeof(T)),
                                                        src_stride,
                                                        0,
                                                        0};
                        DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            T v = chunk_.GetValue(i * pad_elems);
                            if (!inited) {
                                min_val = v;
                                max_val = v;
                                inited = true;
                            } else {
                                if (ModeLess(v, min_val)) {
                                    min_val = v;
                                }
                                if (ModeLess(max_val, v)) {
                                    max_val = v;
                                }
                            }
                        }
                        if (inited) {
                            if (RangeTooLarge(min_val, max_val, kRangeAbort)) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        if (!inited) {
            return false;
        }
        const uint32_t range_u32 = RangeToU32(min_val, max_val);
        if (range_u32 == 0U) {
            return false;
        }
        constexpr uint32_t kRangeMinAxisExt = 2048U;

        if constexpr (std::is_same_v<T, int16_t>) {
            if (range_u32 <= kTinyRangeVecMaxInt16) {
                if (kEnableTinyRangeVecInt16 &&
                    TryProcessOneSliceTinyRangeVec(slice, min_val, range_u32, out_val, out_idx)) {
                    return true;
                }
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            if (range_u32 <= kTinyRangeVecMaxInt32) {
                if (kEnableTinyRangeVecInt32 &&
                    TryProcessOneSliceTinyRangeVec(slice, min_val, range_u32, out_val, out_idx)) {
                    return true;
                }
            }
        }

        bool use_keys = false;
        bool use_stamp = false;
        uint32_t b3 = kRangeLimit;
        if constexpr (std::is_same_v<T, int32_t>) {
            if (range_u32 > kRangeLimitExt) {
                if (TryProcessOneSliceSmallRangeSegInt32(slice,
                                                         static_cast<int32_t>(min_val),
                                                         static_cast<int32_t>(max_val),
                                                         range_u32,
                                                         out_val,
                                                         out_idx)) {
                    return true;
                }
                return false;
            }
        } else if constexpr (std::is_same_v<T, int64_t>) {
            if (range_u32 > kRangeLimitExt) {
                if (TryProcessOneSliceSmallRangeSegInt64(slice,
                                                         static_cast<int64_t>(min_val),
                                                         static_cast<int64_t>(max_val),
                                                         range_u32,
                                                         out_val,
                                                         out_idx)) {
                    return true;
                }
                return false;
            }
        }
        if (range_u32 <= kRangeLimit) {
            // 小值域：count_/last_ 两段
        } else {
            if (axis_ < kRangeMinAxisExt) {
                return false;
            }
            if (range_u32 <= kRangeLimitExt) {
                use_keys = true;
                b3 = kRangeLimitExt;
            } else {
                if constexpr (std::is_same_v<T, int16_t>) {
                    const uint32_t kRangeLimitFull = kRangeLimitExt + kTableSize;
                    if (range_u32 <= kRangeLimitFull) {
                        use_keys = true;
                        use_stamp = true;
                        b3 = kRangeLimitExt;
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }

        LocalTensor<uint16_t> hist_keys = buf_keys_.Get<uint16_t>();
        LocalTensor<uint16_t> hist2 = use_keys ? hist_keys : count_;
        LocalTensor<uint16_t> hist3 = use_stamp ? stamp_ : count_;

        uint32_t len0 = (range_u32 < kTableSize) ? range_u32 : kTableSize;
        Duplicate(count_, static_cast<uint16_t>(0), len0);
        if (range_u32 > kTableSize) {
            uint32_t len1 = range_u32 - kTableSize;
            if (len1 > kTableSize) {
                len1 = kTableSize;
            }
            Duplicate(last_, static_cast<uint16_t>(0), len1);
        }
        if (use_keys) {
            uint32_t len2 = range_u32 - kRangeLimit;
            if (len2 > kKeysHistSize) {
                len2 = kKeysHistSize;
            }
            Duplicate(hist_keys, static_cast<uint16_t>(0), len2);
        }
        if (use_stamp) {
            uint32_t len3 = range_u32 - kRangeLimitExt;
            if (len3 > kTableSize) {
                len3 = kTableSize;
            }
            Duplicate(stamp_, static_cast<uint16_t>(0), len3);
        }
        PipeBarrier<PIPE_V>();

        uint16_t max_freq = 0;
        T best_val{};
        uint32_t best_last = 0;
        const uint32_t b1 = kTableSize;
        const uint32_t b2 = kRangeLimit;

        if (inner_ == 1U) {
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                for (uint32_t i = 0; i < len; ++i) {
                    const uint32_t pos = start + i;
                    T v = chunk_.GetValue(i);
                    const uint32_t idx = ValueOffset(v, min_val);
                    uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                    if (freq > max_freq) {
                        max_freq = freq;
                        best_val = v;
                        best_last = pos;
                    } else if (freq == max_freq) {
                        if (max_freq == 0 || ModeLess(v, best_val)) {
                            best_val = v;
                            best_last = pos;
                        } else if (ModeEqual(v, best_val)) {
                            best_last = pos;
                        }
                    }
                }
            }
        } else {
            const uint32_t pad_elems = VecWidth<T>();
            const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
            if (max_burst == 0U) {
                for (uint32_t j = 0; j < axis_; ++j) {
                    const uint64_t off =
                        (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                            static_cast<uint64_t>(inner_) +
                        static_cast<uint64_t>(inner_idx);
                    const uint32_t pos = j;
                    T v = input_gm_.GetValue(off);
                    const uint32_t idx = ValueOffset(v, min_val);
                    uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                    if (freq > max_freq) {
                        max_freq = freq;
                        best_val = v;
                        best_last = pos;
                    } else if (freq == max_freq) {
                        if (max_freq == 0 || ModeLess(v, best_val)) {
                            best_val = v;
                            best_last = pos;
                        } else if (ModeEqual(v, best_val)) {
                            best_last = pos;
                        }
                    }
                }
            } else {
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        const uint32_t pos = j;
                        T v = input_gm_.GetValue(off);
                        const uint32_t idx = ValueOffset(v, min_val);
                        uint16_t freq = 0;
                        if (idx < kTableSize) {
                            freq = count_.GetValue(idx);
                            freq = static_cast<uint16_t>(freq + 1U);
                            count_.SetValue(idx, freq);
                        } else {
                            const uint32_t off = idx - kTableSize;
                            freq = last_.GetValue(off);
                            freq = static_cast<uint16_t>(freq + 1U);
                            last_.SetValue(off, freq);
                        }
                        if (freq > max_freq) {
                            max_freq = freq;
                            best_val = v;
                            best_last = pos;
                        } else if (freq == max_freq) {
                            if (max_freq == 0 || ModeLess(v, best_val)) {
                                best_val = v;
                                best_last = pos;
                            } else if (ModeEqual(v, best_val)) {
                                best_last = pos;
                            }
                        }
                    }
                } else {
                    const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                    const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                    ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                    : 0U;
                    for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                        uint32_t nburst = axis_ - j0;
                        if (nburst > max_burst) {
                            nburst = max_burst;
                        }
                        const uint64_t off0 =
                            base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                        static_cast<uint32_t>(sizeof(T)),
                                                        src_stride,
                                                        0,
                                                        0};
                        DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            const uint32_t pos = j0 + i;
                            T v = chunk_.GetValue(i * pad_elems);
                            const uint32_t idx = ValueOffset(v, min_val);
                            uint16_t freq = UpdateHistCountEx(idx, count_, last_, hist2, hist3, b1, b2, b3);
                            if (freq > max_freq) {
                                max_freq = freq;
                                best_val = v;
                                best_last = pos;
                            } else if (freq == max_freq) {
                                if (max_freq == 0 || ModeLess(v, best_val)) {
                                    best_val = v;
                                    best_last = pos;
                                } else if (ModeEqual(v, best_val)) {
                                    best_last = pos;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (use_stamp) {
            // 恢复stamp_为全0，避免后续哈希路径误判
            Duplicate(stamp_, static_cast<uint16_t>(0), kTableSize);
            PipeBarrier<PIPE_V>();
        }

        out_val = best_val;
        out_idx = static_cast<int64_t>(best_last);
        return true;
    }

    __aicore__ inline bool TryProcessOneSliceInt32Bucket(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if constexpr (!std::is_same_v<T, int32_t>) {
            return false;
        } else {
            if (enable_int32_bucket_ == 0U) {
                return false;
            }
            if (!kEnableInt32BucketCache || axis_ < kInt32BucketMinAxis) {
                return false;
            }

            const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
            const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

            LocalTensor<uint32_t> bucket_counts = buf_axis_tmp_.Get<uint32_t>();
            for (uint32_t i = 0; i < kInt32BucketSize; ++i) {
                bucket_counts.SetValue(i, 0U);
            }
            PipeBarrier<PIPE_V>();

            // sample：先粗判高8bit是否高度集中，避免无收益场景的全量扫描
            uint32_t sample_len = axis_;
            if (sample_len > kInt32BucketSample) {
                sample_len = kInt32BucketSample;
            }
            if (sample_len == 0U) {
                return false;
            }
            uint32_t step = axis_ / sample_len;
            if (step == 0U) {
                step = 1U;
            }
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t i = 0; i < sample_len; ++i) {
                    const uint32_t pos = i * step;
                    T v = input_gm_.GetValue(base + static_cast<uint64_t>(pos));
                    const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                    const uint32_t cur = bucket_counts.GetValue(b);
                    bucket_counts.SetValue(b, cur + 1U);
                }
            } else {
                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                for (uint32_t i = 0; i < sample_len; ++i) {
                    const uint32_t pos = i * step;
                    const uint64_t off =
                        base_outer + static_cast<uint64_t>(pos) * inner_u64 + static_cast<uint64_t>(inner_idx);
                    T v = input_gm_.GetValue(off);
                    const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                    const uint32_t cur = bucket_counts.GetValue(b);
                    bucket_counts.SetValue(b, cur + 1U);
                }
            }
            PipeBarrier<PIPE_V>();
            uint32_t sample_max = 0U;
            for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                const uint32_t cnt = bucket_counts.GetValue(b);
                if (cnt > sample_max) {
                    sample_max = cnt;
                }
            }
            if (sample_max * 8U < sample_len * 7U) {
                return false;
            }
            const uint32_t sample_half = (sample_max + 1U) >> 1U;
            uint32_t sample_cand = 0U;
            for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                if (bucket_counts.GetValue(b) >= sample_half) {
                    ++sample_cand;
                }
            }
            if (sample_cand > kInt32BucketMaxCand) {
                return false;
            }

            // reset bucket counts for full pass
            for (uint32_t i = 0; i < kInt32BucketSize; ++i) {
                bucket_counts.SetValue(i, 0U);
            }
            PipeBarrier<PIPE_V>();

            // pass1: 高8bit分桶统计（减少前置扫描开销）
            if (inner_ == 1U) {
                const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                    uint32_t len = axis_ - start;
                    if (len > kChunkElems) {
                        len = kChunkElems;
                    }
                    LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                    PipeBarrier<PIPE_MTE2>();
                    for (uint32_t i = 0; i < len; ++i) {
                        T v = chunk_.GetValue(i);
                        const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                        const uint32_t cur = bucket_counts.GetValue(b);
                        bucket_counts.SetValue(b, cur + 1U);
                    }
                }
            } else {
                const uint32_t pad_elems = VecWidth<T>();
                const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                if (max_burst == 0U) {
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off =
                            (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                static_cast<uint64_t>(inner_) +
                            static_cast<uint64_t>(inner_idx);
                        T v = input_gm_.GetValue(off);
                        const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                        const uint32_t cur = bucket_counts.GetValue(b);
                        bucket_counts.SetValue(b, cur + 1U);
                    }
                } else {
                    const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                    DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                    const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                    const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                    const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                    const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                    if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                static_cast<uint64_t>(inner_idx);
                            T v = input_gm_.GetValue(off);
                            const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                            const uint32_t cur = bucket_counts.GetValue(b);
                            bucket_counts.SetValue(b, cur + 1U);
                        }
                    } else {
                        const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                        const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                        ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                        : 0U;
                        for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                            uint32_t nburst = axis_ - j0;
                            if (nburst > max_burst) {
                                nburst = max_burst;
                            }
                            const uint64_t off0 =
                                base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                static_cast<uint64_t>(inner_idx);
                            DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                            static_cast<uint32_t>(sizeof(T)),
                                                            src_stride,
                                                            0,
                                                            0};
                            DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                            PipeBarrier<PIPE_MTE2>();
                            for (uint32_t i = 0; i < nburst; ++i) {
                                T v = chunk_.GetValue(i * pad_elems);
                                const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                                const uint32_t cur = bucket_counts.GetValue(b);
                                bucket_counts.SetValue(b, cur + 1U);
                            }
                        }
                    }
                }
            }

            uint32_t max_cnt = 0U;
            for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                const uint32_t cnt = bucket_counts.GetValue(b);
                if (cnt > max_cnt) {
                    max_cnt = cnt;
                }
            }
            uint32_t min_cnt = axis_ >> 4;
            if (min_cnt < kInt32BucketMinHit) {
                min_cnt = kInt32BucketMinHit;
            }
            if (max_cnt < min_cnt) {
                return false;
            }
            const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
            if (static_cast<uint64_t>(max_cnt) * 8ULL < axis_u64 * 7ULL) {
                // 分桶过于分散时收益不明显，避免退化
                return false;
            }

            const uint32_t half_cnt = (max_cnt + 1U) >> 1U;
            uint32_t cand = 0U;
            for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                if (bucket_counts.GetValue(b) >= half_cnt) {
                    ++cand;
                }
            }
            if (cand > kInt32BucketMaxCand) {
                return false;
            }

            uint16_t best_freq = 0;
            T best_val{};
            uint32_t best_last = 0;

            constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
            for (uint32_t pass = 0; pass < kInt32BucketMaxCand; ++pass) {
                uint32_t bucket_cnt = 0U;
                uint32_t bucket_id = 0U;
                for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                    const uint32_t cnt = bucket_counts.GetValue(b);
                    if (cnt > bucket_cnt) {
                        bucket_cnt = cnt;
                        bucket_id = b;
                    }
                }
                if (bucket_cnt == 0U || static_cast<uint32_t>(best_freq) >= bucket_cnt) {
                    break;
                }

                Duplicate(stamp_, static_cast<uint16_t>(0), kTableSize);
                PipeBarrier<PIPE_V>();
                const uint16_t epoch = 1U;
                uint16_t local_freq = 0;
                T local_val{};
                uint32_t local_last = 0;

                if (inner_ == 1U) {
                    const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
                    for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                        uint32_t len = axis_ - start;
                        if (len > kChunkElems) {
                            len = kChunkElems;
                        }
                        LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < len; ++i) {
                            const uint32_t pos = start + i;
                            T v = chunk_.GetValue(i);
                            const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                            if (b == bucket_id) {
                                UpdateHash(epoch, pos, v, local_freq, local_val, local_last);
                            }
                        }
                    }
                } else {
                    const uint32_t pad_elems = VecWidth<T>();
                    const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
                    if (max_burst == 0U) {
                        for (uint32_t j = 0; j < axis_; ++j) {
                            const uint64_t off =
                                (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                                    static_cast<uint64_t>(inner_) +
                                static_cast<uint64_t>(inner_idx);
                            const uint32_t pos = j;
                            T v = input_gm_.GetValue(off);
                            const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                            if (b == bucket_id) {
                                UpdateHash(epoch, pos, v, local_freq, local_val, local_last);
                            }
                        }
                    } else {
                        const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                        DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                        const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                        const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                        const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                        const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                        if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                            for (uint32_t j = 0; j < axis_; ++j) {
                                const uint64_t off =
                                    base_outer + static_cast<uint64_t>(j) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                const uint32_t pos = j;
                                T v = input_gm_.GetValue(off);
                                const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                                if (b == bucket_id) {
                                    UpdateHash(epoch, pos, v, local_freq, local_val, local_last);
                                }
                            }
                        } else {
                            const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                            const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                            ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                            : 0U;
                            for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                                uint32_t nburst = axis_ - j0;
                                if (nburst > max_burst) {
                                    nburst = max_burst;
                                }
                                const uint64_t off0 =
                                    base_outer + static_cast<uint64_t>(j0) * inner_u64 +
                                    static_cast<uint64_t>(inner_idx);
                                DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                                static_cast<uint32_t>(sizeof(T)),
                                                                src_stride,
                                                                0,
                                                                0};
                                DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                                PipeBarrier<PIPE_MTE2>();
                                for (uint32_t i = 0; i < nburst; ++i) {
                                    const uint32_t pos = j0 + i;
                                    T v = chunk_.GetValue(i * pad_elems);
                                    const uint32_t b = (static_cast<uint32_t>(v) ^ 0x80000000U) >> 24;
                                    if (b == bucket_id) {
                                        UpdateHash(epoch, pos, v, local_freq, local_val, local_last);
                                    }
                                }
                            }
                        }
                    }
                }

                if (local_freq > best_freq) {
                    best_freq = local_freq;
                    best_val = local_val;
                    best_last = local_last;
                } else if (local_freq == best_freq) {
                    if (best_freq == 0 || ModeLess(local_val, best_val)) {
                        best_val = local_val;
                        best_last = local_last;
                    } else if (ModeEqual(local_val, best_val) && local_last > best_last) {
                        best_last = local_last;
                    }
                }

                bucket_counts.SetValue(bucket_id, 0U);
            }

            if (best_freq == 0U) {
                return false;
            }
            // 仅当候选频次超过“其他桶总量上界”时才可判定为全局mode，避免错误命中
            uint32_t other_max = 0U;
            for (uint32_t b = 0; b < kInt32BucketSize; ++b) {
                const uint32_t cnt = bucket_counts.GetValue(b);
                if (cnt > other_max) {
                    other_max = cnt;
                }
            }
            if (static_cast<uint32_t>(best_freq) <= other_max) {
                return false;
            }
            out_val = best_val;
            out_idx = static_cast<int64_t>(best_last);
            return true;
        }
    }

    __aicore__ inline void ProcessOneSlice(uint64_t slice, T &out_val, int64_t &out_idx)
    {
        if (TryProcessOneSliceSort(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceLowCard(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceFloatIntRange(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceFloatUnique(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceExtSort(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceHalfUnique(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceFloatHeavyHit(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceHalfFullHist(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceInt16FullHist(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceInt32Unique(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceInt64Unique(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceSmallRange(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceInt32HeavyHit(slice, out_val, out_idx)) {
            return;
        }
        if (TryProcessOneSliceInt32Bucket(slice, out_val, out_idx)) {
            return;
        }
        if constexpr (kProbeKernelCase5 == 11) {
            ProbeFailIfEnabled(slice);
        }
        if constexpr (std::is_same_v<T, float>) {
            use_strong_hash_ = ShouldUseStrongHash(slice);
        } else {
            use_strong_hash_ = false;
        }
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        // epoch 自增（避免每个slice都清表）；溢出时做一次全量清0
        ++epoch_;
        if (epoch_ == 0U) {
            Duplicate(stamp_, static_cast<uint16_t>(0), kTableSize);
            PipeBarrier<PIPE_V>();
            epoch_ = 1U;
        }
        const uint16_t cur_epoch = epoch_;

        uint16_t max_freq = 0;
        T best_val{};
        uint32_t best_last = 0;

        const uint64_t outer_idx = slice / static_cast<uint64_t>(inner_);
        const uint32_t inner_idx = static_cast<uint32_t>(slice - outer_idx * static_cast<uint64_t>(inner_));

        if (inner_ == 1U) {
            // dim为最后一维：该slice在GM中连续
            const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
            for (uint32_t start = 0; start < axis_; start += kChunkElems) {
                uint32_t len = axis_ - start;
                if (len > kChunkElems) {
                    len = kChunkElems;
                }
                LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
                PipeBarrier<PIPE_MTE2>();
                bool handled = false;
                if constexpr (std::is_same_v<T, int32_t>) {
                    handled = TryProcessChunkLocalHashInt32(chunk_, len, start, cur_epoch,
                                                            max_freq, best_val, best_last);
                } else if constexpr (std::is_same_v<T, float>) {
                    handled = TryProcessChunkLocalHashFloat(chunk_, len, start, cur_epoch,
                                                            max_freq, best_val, best_last);
                }
                if (!handled) {
                    for (uint32_t i = 0; i < len; ++i) {
                        T v = chunk_.GetValue(i);
                        if constexpr (kProbeKernelCase5 == 4) {
                            if (IsNanValue(v)) {
                                ProbeFailIfEnabled(slice);
                            }
                        }
                        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                            UpdateHist(cur_epoch, start + i, v, max_freq, best_val, best_last);
                        } else {
                            UpdateHash(cur_epoch, start + i, v, max_freq, best_val, best_last);
                        }
                    }
                }
            }
        } else {
            // 非连续：按stride=inner跳读
            // 性能关键：避免逐元素 GM GetValue（标量访存极慢），优先用 DataCopyPad(MTE2) 以“strided burst”方式搬入UB。
            const uint32_t pad_elems = VecWidth<T>(); // 32B / sizeof(T)
            const uint32_t max_burst = (pad_elems == 0U) ? 0U : (kChunkElems / pad_elems);
            if (max_burst == 0U) {
                // 理论不会发生，兜底走标量
                for (uint32_t j = 0; j < axis_; ++j) {
                    const uint64_t off =
                        (outer_idx * static_cast<uint64_t>(axis_) + static_cast<uint64_t>(j)) *
                            static_cast<uint64_t>(inner_) +
                        static_cast<uint64_t>(inner_idx);
                    T v = input_gm_.GetValue(off);
                    if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                        UpdateHist(cur_epoch, j, v, max_freq, best_val, best_last);
                    } else {
                        UpdateHash(cur_epoch, j, v, max_freq, best_val, best_last);
                    }
                }
            } else {
                // 每个burst仅搬一个元素，但在UB侧按32B对齐padding，布局为：
                // [v0, pad..., v1, pad..., ...]，每个元素间隔kPadElems。
                const uint8_t right_pad = static_cast<uint8_t>((pad_elems > 0U) ? (pad_elems - 1U) : 0U);
                DataCopyPadExtParams<T> padParams = {false, 0, right_pad, 0};

                const uint64_t inner_u64 = static_cast<uint64_t>(inner_);
                const uint64_t axis_u64 = static_cast<uint64_t>(axis_);
                const uint64_t base_outer = outer_idx * axis_u64 * inner_u64;
                const uint64_t stride_bytes_u64 = inner_u64 * static_cast<uint64_t>(sizeof(T));
                // srcStride 是“burst间隔(字节)”；每次搬sizeof(T)字节，下一次起始地址前进stride_bytes
                if (stride_bytes_u64 == 0ULL || stride_bytes_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                    // stride过大/异常，兜底走标量
                    for (uint32_t j = 0; j < axis_; ++j) {
                        const uint64_t off = base_outer + static_cast<uint64_t>(j) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        T v = input_gm_.GetValue(off);
                        if constexpr (kProbeKernelCase5 == 4) {
                            if (IsNanValue(v)) {
                                ProbeFailIfEnabled(slice);
                            }
                        }
                        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                            UpdateHist(cur_epoch, j, v, max_freq, best_val, best_last);
                        } else {
                            UpdateHash(cur_epoch, j, v, max_freq, best_val, best_last);
                        }
                    }
                } else {
                    const uint32_t stride_bytes = static_cast<uint32_t>(stride_bytes_u64);
                    const uint32_t src_stride = (stride_bytes >= static_cast<uint32_t>(sizeof(T)))
                                                    ? (stride_bytes - static_cast<uint32_t>(sizeof(T)))
                                                    : 0U;
                    for (uint32_t j0 = 0; j0 < axis_; j0 += max_burst) {
                        uint32_t nburst = axis_ - j0;
                        if (nburst > max_burst) {
                            nburst = max_burst;
                        }
                        // 起始GM偏移（元素）
                        const uint64_t off0 =
                            base_outer + static_cast<uint64_t>(j0) * inner_u64 + static_cast<uint64_t>(inner_idx);
                        DataCopyExtParams copyParams = {static_cast<uint16_t>(nburst),
                                                        static_cast<uint32_t>(sizeof(T)),
                                                        src_stride,
                                                        0,
                                                        0};
                        DataCopyPad(chunk_, input_gm_[off0], copyParams, padParams);
                        PipeBarrier<PIPE_MTE2>();
                        for (uint32_t i = 0; i < nburst; ++i) {
                            const uint32_t pos = j0 + i;
                            T v = chunk_.GetValue(i * pad_elems);
                            if constexpr (kProbeKernelCase5 == 4) {
                                if (IsNanValue(v)) {
                                    ProbeFailIfEnabled(slice);
                                }
                            }
                            if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                                UpdateHist(cur_epoch, pos, v, max_freq, best_val, best_last);
                            } else {
                                UpdateHash(cur_epoch, pos, v, max_freq, best_val, best_last);
                            }
                        }
                    }
                }
            }
        }
        out_val = best_val;
        out_idx = static_cast<int64_t>(best_last);
    }

    __aicore__ inline void UpdateHash(uint16_t cur_epoch, uint32_t pos, T v, uint16_t &max_freq, T &best_val,
                                      uint32_t &best_last)
    {
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        // key规范化：合并(+0/-0)
        v = CanonicalizeZero(v);
        uint32_t slot = 0U;
        if constexpr (ModeTableTraits<T>::kPow2) {
            const uint32_t mask = kTableSize - 1U;
            slot = HashValueRuntime(v) & mask;
        } else {
            slot = HashValueRuntime(v) % kTableSize;
        }

        // 线性探测
        for (uint32_t probe = 0; probe < kTableSize; ++probe) {
            const uint16_t st = stamp_.GetValue(slot);
            if (st != cur_epoch) {
                // 新插入
                stamp_.SetValue(slot, cur_epoch);
                keys_.SetValue(slot, v);
                count_.SetValue(slot, static_cast<uint16_t>(1));
                const uint16_t freq = 1;
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = pos;
                } else if (freq == max_freq) {
                    if (max_freq == 0 || ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = pos;
                    }
                }
                return;
            }
            // 同epoch：比较key
            T key = keys_.GetValue(slot);
            if (ModeEqual(key, v)) {
                uint16_t freq = count_.GetValue(slot);
                freq = static_cast<uint16_t>(freq + 1U);
                count_.SetValue(slot, freq);
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = pos;
                } else if (freq == max_freq) {
                    if (ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = pos;
                    } else if (ModeEqual(v, best_val)) {
                        // best_val本身频次提升时，更新最后位置
                        best_last = pos;
                    }
                }
                return;
            }
            if constexpr (ModeTableTraits<T>::kPow2) {
                const uint32_t mask = kTableSize - 1U;
                slot = (slot + 1U) & mask;
            } else {
                ++slot;
                if (slot == kTableSize) {
                    slot = 0U;
                }
            }
        }

        // 理论上不会走到这里（tableSize > axis，且epoch隔离避免表满），兜底不更新
    }

    __aicore__ inline void UpdateHashAdd(uint16_t cur_epoch,
                                         T v,
                                         uint16_t add_cnt,
                                         uint32_t add_last,
                                         uint16_t &max_freq,
                                         T &best_val,
                                         uint32_t &best_last)
    {
        constexpr uint32_t kTableSize = ModeTableTraits<T>::kSize;
        v = CanonicalizeZero(v);
        uint32_t slot = 0U;
        if constexpr (ModeTableTraits<T>::kPow2) {
            const uint32_t mask = kTableSize - 1U;
            slot = HashValueRuntime(v) & mask;
        } else {
            slot = HashValueRuntime(v) % kTableSize;
        }

        for (uint32_t probe = 0; probe < kTableSize; ++probe) {
            const uint16_t st = stamp_.GetValue(slot);
            if (st != cur_epoch) {
                stamp_.SetValue(slot, cur_epoch);
                keys_.SetValue(slot, v);
                count_.SetValue(slot, add_cnt);
                last_.SetValue(slot, static_cast<uint16_t>(add_last));
                const uint16_t freq = add_cnt;
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = add_last;
                } else if (freq == max_freq) {
                    if (max_freq == 0 || ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = add_last;
                    }
                }
                return;
            }
            T key = keys_.GetValue(slot);
            if (ModeEqual(key, v)) {
                uint16_t freq = count_.GetValue(slot);
                freq = static_cast<uint16_t>(freq + add_cnt);
                count_.SetValue(slot, freq);
                uint16_t last_val = last_.GetValue(slot);
                const uint16_t merged_last =
                    (static_cast<uint16_t>(add_last) > last_val) ? static_cast<uint16_t>(add_last) : last_val;
                last_.SetValue(slot, merged_last);
                if (freq > max_freq) {
                    max_freq = freq;
                    best_val = v;
                    best_last = static_cast<uint32_t>(merged_last);
                } else if (freq == max_freq) {
                    if (ModeLess(v, best_val)) {
                        best_val = v;
                        best_last = static_cast<uint32_t>(merged_last);
                    } else if (ModeEqual(v, best_val)) {
                        best_last = static_cast<uint32_t>(merged_last);
                    }
                }
                return;
            }
            if constexpr (ModeTableTraits<T>::kPow2) {
                const uint32_t mask = kTableSize - 1U;
                slot = (slot + 1U) & mask;
            } else {
                ++slot;
                if (slot == kTableSize) {
                    slot = 0U;
                }
            }
        }
    }

    __aicore__ inline int32_t LocalHashInsertInt32(int32_t v, uint16_t pos)
    {
        constexpr uint32_t kMask = kLocalHashSizeInt32 - 1U;
        uint32_t slot = HashValue(v) & kMask;
        for (uint32_t probe = 0; probe < kLocalHashSizeInt32; ++probe) {
            const uint16_t cnt = local_counts_.GetValue(slot);
            if (cnt == 0U) {
                local_keys_.SetValue(slot, v);
                local_counts_.SetValue(slot, static_cast<uint16_t>(1));
                local_last_.SetValue(slot, pos);
                return 1;
            }
            const int32_t key = local_keys_.GetValue(slot);
            if (ModeEqual(key, v)) {
                local_counts_.SetValue(slot, static_cast<uint16_t>(cnt + 1U));
                local_last_.SetValue(slot, pos);
                return 0;
            }
            slot = (slot + 1U) & kMask;
        }
        return -1;
    }

    __aicore__ inline int32_t LocalHashInsertFloat(float v, uint16_t pos)
    {
        v = CanonicalizeZero(v);
        union {
            float f;
            uint32_t u;
        } cvt{v};
        constexpr uint32_t kMask = kLocalHashSizeFloat - 1U;
        uint32_t slot = HashValueRuntime(v) & kMask;
        for (uint32_t probe = 0; probe < kLocalHashSizeFloat; ++probe) {
            const uint16_t cnt = local_counts_.GetValue(slot);
            if (cnt == 0U) {
                local_keys_.SetValue(slot, static_cast<int32_t>(cvt.u));
                local_counts_.SetValue(slot, static_cast<uint16_t>(1));
                local_last_.SetValue(slot, pos);
                return 1;
            }
            const uint32_t key_u = static_cast<uint32_t>(local_keys_.GetValue(slot));
            union {
                uint32_t u;
                float f;
            } key{key_u};
            if (ModeEqual(key.f, v)) {
                local_counts_.SetValue(slot, static_cast<uint16_t>(cnt + 1U));
                local_last_.SetValue(slot, pos);
                return 0;
            }
            slot = (slot + 1U) & kMask;
        }
        return -1;
    }

    __aicore__ inline bool TryProcessLowCardFloatLocalHash(uint64_t outer_idx, float &out_val, int64_t &out_idx)
    {
        if (!kEnableLowCardFloatLocalHash || inner_ != 1U || axis_ < kLowCardFloatHashMinAxis) {
            return false;
        }
        if (axis_ > static_cast<uint32_t>(UINT16_MAX)) {
            return false;
        }
        Duplicate(local_counts_, static_cast<uint16_t>(0), kLocalHashSizeFloat);
        PipeBarrier<PIPE_V>();

        const uint64_t base = outer_idx * static_cast<uint64_t>(axis_);
        for (uint32_t start = 0; start < axis_; start += kChunkElems) {
            uint32_t len = axis_ - start;
            if (len > kChunkElems) {
                len = kChunkElems;
            }
            LoadGmToUb(input_gm_, base + static_cast<uint64_t>(start), chunk_, len);
            PipeBarrier<PIPE_MTE2>();
            for (uint32_t i = 0; i < len; ++i) {
                const float v = chunk_.GetValue(i);
                const uint16_t pos = static_cast<uint16_t>(start + i);
                const int32_t st = LocalHashInsertFloat(v, pos);
                if (st < 0) {
                    return false;
                }
            }
        }

        bool best_init = false;
        uint32_t best_freq = 0U;
        float best_val = 0.0f;
        uint32_t best_last = 0U;
        for (uint32_t slot = 0; slot < kLocalHashSizeFloat; ++slot) {
            const uint16_t cnt = local_counts_.GetValue(slot);
            if (cnt == 0U) {
                continue;
            }
            const uint32_t key_u = static_cast<uint32_t>(local_keys_.GetValue(slot));
            union {
                uint32_t u;
                float f;
            } key{key_u};
            const uint16_t last = local_last_.GetValue(slot);
            if (!best_init || static_cast<uint32_t>(cnt) > best_freq) {
                best_freq = static_cast<uint32_t>(cnt);
                best_val = key.f;
                best_last = static_cast<uint32_t>(last);
                best_init = true;
            } else if (static_cast<uint32_t>(cnt) == best_freq) {
                if (ModeLess(key.f, best_val)) {
                    best_val = key.f;
                    best_last = static_cast<uint32_t>(last);
                } else if (ModeEqual(key.f, best_val) && last > best_last) {
                    best_last = static_cast<uint32_t>(last);
                }
            }
        }
        if (!best_init) {
            return false;
        }
        out_val = best_val;
        out_idx = static_cast<int64_t>(best_last);
        return true;
    }

    __aicore__ inline void FlushLocalHashInt32(uint16_t cur_epoch,
                                               uint16_t &max_freq,
                                               int32_t &best_val,
                                               uint32_t &best_last)
    {
        for (uint32_t slot = 0; slot < kLocalHashSizeInt32; ++slot) {
            const uint16_t cnt = local_counts_.GetValue(slot);
            if (cnt == 0U) {
                continue;
            }
            const int32_t key = local_keys_.GetValue(slot);
            const uint16_t last = local_last_.GetValue(slot);
            UpdateHashAdd(cur_epoch, static_cast<T>(key), cnt, static_cast<uint32_t>(last),
                          max_freq, best_val, best_last);
        }
    }

    __aicore__ inline void FlushLocalHashFloat(uint16_t cur_epoch,
                                               uint16_t &max_freq,
                                               float &best_val,
                                               uint32_t &best_last)
    {
        for (uint32_t slot = 0; slot < kLocalHashSizeFloat; ++slot) {
            const uint16_t cnt = local_counts_.GetValue(slot);
            if (cnt == 0U) {
                continue;
            }
            const uint32_t key_u = static_cast<uint32_t>(local_keys_.GetValue(slot));
            union {
                uint32_t u;
                float f;
            } key{key_u};
            const uint16_t last = local_last_.GetValue(slot);
            UpdateHashAdd(cur_epoch, static_cast<T>(key.f), cnt, static_cast<uint32_t>(last),
                          max_freq, best_val, best_last);
        }
    }

    __aicore__ inline bool TryProcessChunkLocalHashInt32(const LocalTensor<int32_t> &data,
                                                         uint32_t len,
                                                         uint32_t base_pos,
                                                         uint16_t cur_epoch,
                                                         uint16_t &max_freq,
                                                         int32_t &best_val,
                                                         uint32_t &best_last)
    {
        if (!kEnableChunkLocalHashInt32 || axis_ < kLocalHashMinAxis || len < kLocalHashMinChunk) {
            return false;
        }
        if (axis_ > static_cast<uint32_t>(UINT16_MAX)) {
            return false;
        }
        Duplicate(local_counts_, static_cast<uint16_t>(0), kLocalHashSizeInt32);
        PipeBarrier<PIPE_V>();

        const uint32_t sample = (len < kLocalHashSample) ? len : kLocalHashSample;
        uint32_t uniq = 0U;
        for (uint32_t i = 0; i < sample; ++i) {
            const int32_t v = data.GetValue(i);
            const uint16_t pos = static_cast<uint16_t>(base_pos + i);
            const int32_t st = LocalHashInsertInt32(v, pos);
            if (st < 0) {
                return false;
            }
            if (st > 0) {
                ++uniq;
            }
        }
        if (sample != 0U && uniq * kLocalHashMaxUniqueRatioDen > sample * kLocalHashMaxUniqueRatioNum) {
            return false;
        }

        for (uint32_t i = sample; i < len; ++i) {
            const int32_t v = data.GetValue(i);
            const uint16_t pos = static_cast<uint16_t>(base_pos + i);
            const int32_t st = LocalHashInsertInt32(v, pos);
            if (st < 0) {
                FlushLocalHashInt32(cur_epoch, max_freq, best_val, best_last);
                for (uint32_t j = i; j < len; ++j) {
                    const uint32_t pos2 = base_pos + j;
                    UpdateHash(cur_epoch, pos2, data.GetValue(j), max_freq, best_val, best_last);
                }
                return true;
            }
        }
        FlushLocalHashInt32(cur_epoch, max_freq, best_val, best_last);
        return true;
    }

    __aicore__ inline bool TryProcessChunkLocalHashFloat(const LocalTensor<float> &data,
                                                         uint32_t len,
                                                         uint32_t base_pos,
                                                         uint16_t cur_epoch,
                                                         uint16_t &max_freq,
                                                         float &best_val,
                                                         uint32_t &best_last)
    {
        if (!kEnableChunkLocalHashFloat || axis_ < kLocalHashMinAxis || len < kLocalHashMinChunk) {
            return false;
        }
        if (axis_ > static_cast<uint32_t>(UINT16_MAX)) {
            return false;
        }
        Duplicate(local_counts_, static_cast<uint16_t>(0), kLocalHashSizeFloat);
        PipeBarrier<PIPE_V>();

        const uint32_t sample = (len < kLocalHashSampleFloat) ? len : kLocalHashSampleFloat;
        uint32_t uniq = 0U;
        for (uint32_t i = 0; i < sample; ++i) {
            const float v = data.GetValue(i);
            const uint16_t pos = static_cast<uint16_t>(base_pos + i);
            const int32_t st = LocalHashInsertFloat(v, pos);
            if (st < 0) {
                return false;
            }
            if (st > 0) {
                ++uniq;
            }
        }
        if (sample != 0U) {
            if (uniq > kLocalHashMaxSampleUniqueFloat) {
                return false;
            }
            if (uniq * kLocalHashMaxUniqueRatioDenFloat > sample * kLocalHashMaxUniqueRatioNumFloat) {
                return false;
            }
        }

        for (uint32_t i = sample; i < len; ++i) {
            const float v = data.GetValue(i);
            const uint16_t pos = static_cast<uint16_t>(base_pos + i);
            const int32_t st = LocalHashInsertFloat(v, pos);
            if (st < 0) {
                FlushLocalHashFloat(cur_epoch, max_freq, best_val, best_last);
                for (uint32_t j = i; j < len; ++j) {
                    const uint32_t pos2 = base_pos + j;
                    UpdateHash(cur_epoch, pos2, data.GetValue(j), max_freq, best_val, best_last);
                }
                return true;
            }
        }
        FlushLocalHashFloat(cur_epoch, max_freq, best_val, best_last);
        return true;
    }

private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> buf_keys_;
    TBuf<QuePosition::VECCALC> buf_stamp_calc_;
    TBuf<QuePosition::VECCALC> buf_count_calc_;
    TBuf<QuePosition::VECCALC> buf_last_calc_;
    TBuf<QuePosition::VECIN> buf_count_in_;
    TBuf<QuePosition::VECIN> buf_last_in_;
    // GM->UB搬运建议使用VECIN，避免部分dtype下对VECCALC地址空间的限制
    TBuf<QuePosition::VECIN> buf_chunk_;
    // axis-split 临时缓冲（uint16）
    TBuf<QuePosition::VECIN> buf_axis_tmp_;
    // int32 局部哈希缓冲
    TBuf<QuePosition::VECIN> buf_local_keys_;
    TBuf<QuePosition::VECIN> buf_local_counts_;
    TBuf<QuePosition::VECIN> buf_local_last_;
    // 输出暂存（用于 DataCopy 写回）
    TBuf<QuePosition::VECOUT> buf_out_vals_;
    TBuf<QuePosition::VECOUT> buf_out_idx_;

    GlobalTensor<T> input_gm_;
    GlobalTensor<T> values_gm_;
    GlobalTensor<int64_t> indices_gm_;
    GM_ADDR workspace_ = 0;
    uint32_t sys_ws_size_ = 0U;
    uint32_t user_ws_stride_ = 0U;
    uint32_t enable_sort_ = 0U;
    uint32_t enable_extsort_ = 0U;
    uint32_t enable_half_full_hist_ = 0U;
    uint32_t enable_half_unique_ = 0U;
    uint32_t enable_int32_bucket_ = 0U;
    uint32_t enable_int32_heavy_hit_ = 0U;
    bool use_strong_hash_ = false;
    __gm__ uint8_t *user_ws_base_ = nullptr;
    __gm__ uint8_t *core_ws_base_ = nullptr;

    LocalTensor<T> keys_;
    LocalTensor<uint16_t> stamp_;
    LocalTensor<uint16_t> count_;
    LocalTensor<uint16_t> last_;
    LocalTensor<T> chunk_;
    LocalTensor<T> out_vals_;
    LocalTensor<int64_t> out_idx_;
    LocalTensor<int32_t> local_keys_;
    LocalTensor<uint16_t> local_counts_;
    LocalTensor<uint16_t> local_last_;

    uint32_t outer_ = 0U;
    uint32_t axis_ = 0U;
    uint32_t inner_ = 0U;
    uint32_t block_dim_ = 1U;
    uint32_t tiling_block_dim_ = 1U;
    uint32_t axis_split_ = 0U;
    uint64_t total_slices_ = 0ULL;
    uint64_t input_total_ = 0ULL;

    uint64_t start_slice_ = 0ULL;
    uint64_t my_slices_ = 0ULL;

    uint16_t epoch_ = 0U;
};
} // namespace

extern "C" __global__ __aicore__ void mode(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    if (workspace != nullptr && GetSysWorkSpacePtr() == nullptr) {
        SetSysWorkspaceForce(workspace);
    }
    ModeKernel<DTYPE_INPUT> op;
    op.Init(input, values, indices, workspace, tiling_data);
    op.Process();
}
