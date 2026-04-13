#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include <type_traits>

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;   // 双缓冲
constexpr int32_t MAX_DIM_NUM = 64; // 与tiling保持一致
constexpr uint32_t BLOCK_SIZE = 32;

class KernelL1Loss {
public:
    __aicore__ inline KernelL1Loss() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR workspace, int mode, uint32_t totalLength,
                                uint32_t tileNum, uint32_t tileDataNum, uint32_t tailDataNum,
                                uint32_t xLength, uint32_t targetLength, int64_t numDims, uint16_t totalLengthBf16Bits,
                                const int64_t* xShape, const int64_t* targetShape, const int64_t* outShape)
    {
        this->mode = mode;
        this->totalLength = totalLength;
        this->totalLengthBf16Bits = totalLengthBf16Bits;
        this->tileNum = tileNum;
        this->tileDataNum = tileDataNum;
        this->tailDataNum = tailDataNum;
        this->xLength = xLength;
        this->targetLength = targetLength;
        this->numDims = numDims;

        for (int i = 0; i < MAX_DIM_NUM; i++) {
            this->xShape[i] = xShape[i];
            this->targetShape[i] = targetShape[i];
            this->outShape[i] = outShape[i];
        }
        CalcStrides();

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, this->xLength);
        targetGm.SetGlobalBuffer((__gm__ DTYPE_TARGET*)target, this->targetLength);
        // reduction=mean/sum 输出标量；none 输出与广播后shape一致
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y, (this->mode == 3) ? this->totalLength : 1);
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t>) {
            // m310上bf16矢量算子/CAST支持受限：用uint16视图做读写，避免把bf16按fp16解释
            xGmU16.SetGlobalBuffer((__gm__ uint16_t*)x, this->xLength);
            targetGmU16.SetGlobalBuffer((__gm__ uint16_t*)target, this->targetLength);
        }
        if constexpr (std::is_same_v<DTYPE_Y, bfloat16_t>) {
            yGmU16.SetGlobalBuffer((__gm__ uint16_t*)y, (this->mode == 3) ? this->totalLength : 1);
        }
        if constexpr (std::is_same_v<DTYPE_Y, half>) {
            yGmFp16U16.SetGlobalBuffer((__gm__ uint16_t*)y, (this->mode == 3) ? this->totalLength : 1);
        }
        if (this->mode != 3) {
            uint32_t blockNum = GetBlockNum();
            if (blockNum == 0) {
                blockNum = 1;
            }
            GM_ADDR userWS = GetUserWorkspace(workspace);
            if (userWS != nullptr) {
                workspaceGm.SetGlobalBuffer((__gm__ float*)userWS, blockNum);
                hasWorkspace = true;
            }
        }

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_TARGET));
        if (this->mode == 3) {
            pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_Y));
        }
        // 用于bf16路径做Cast的临时buffer（很小，tiling侧已留余量）
        pipe.InitBuffer(scalarBuf, 128);
        // bf16在m310上不支持直接Sub/Abs/ReduceSum，也无法可靠Cast：使用float中间计算 + 位级bf16转换
        // fp16 sum/mean 为了对齐 torch CPU 的 sum 行为（CPU对half/bf16 sum 内部用float累加并做两段reduce），也需要float临时buffer
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t>) {
            pipe.InitBuffer(castBuf, this->tileDataNum * 2 * sizeof(float));
        } else if constexpr (std::is_same_v<DTYPE_X, half>) {
            if (this->mode != 3) { // sum/mean
                pipe.InitBuffer(castBuf, this->tileDataNum * 2 * sizeof(float));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (this->totalLength == 0) {
            if (this->mode != 3) {
                // torch 行为：sum(empty)=0；mean(empty)=nan
                if (GetBlockIdx() == 0 && this->mode == 1) {
                    union {
                        uint32_t u;
                        float f;
                    } pun;
                    pun.u = 0x7FC00000U; // quiet NaN
                    StoreScalarFromFloat(pun.f);
                } else if (GetBlockIdx() == 0) {
                    StoreScalarFromFloat(0.0f);
                }
            }
            return;
        }

        const uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        if (blockNum == 0) {
            blockNum = 1;
        }
        const uint32_t base = this->totalLength / blockNum;
        const uint32_t rem = this->totalLength - base * blockNum;
        const uint32_t coreLength = base + ((blockIdx < rem) ? 1U : 0U);
        const uint32_t coreStart = base * blockIdx + ((blockIdx < rem) ? blockIdx : rem);

        if (this->mode == 3) {
            // none：逐元素 abs(x-target)
            if (coreLength == 0) {
                return;
            }
            const uint32_t end = coreStart + coreLength;
            // 三段流水（CopyIn/MTE2 -> Compute/VEC -> CopyOut/MTE3）：
            // 利用双缓冲把 MTE2/MTE3 与 VEC 尽量重叠，降低大shape下的纯串行开销。
            uint32_t offset = coreStart;
            uint32_t curLen = CalcTileLenAligned(offset, end);
            uint32_t curOffset = offset;
            CopyIn(curOffset, curLen);
            offset += curLen;

            uint32_t prevOutOffset = 0;
            uint32_t prevOutLen = 0;
            bool hasPrevOut = false;

            while (true) {
                const bool hasNext = (offset < end);
                uint32_t nextLen = 0;
                if (hasNext) {
                    nextLen = CalcTileLenAligned(offset, end);
                    CopyIn(offset, nextLen);
                }

                ComputeNone(curLen);
                if (hasPrevOut) {
                    CopyOut(prevOutOffset, prevOutLen);
                }

                prevOutOffset = curOffset;
                prevOutLen = curLen;
                hasPrevOut = true;

                if (!hasNext) {
                    break;
                }
                curOffset = offset;
                curLen = nextLen;
                offset += nextLen;
            }
            // drain：补齐最后一个输出
            CopyOut(prevOutOffset, prevOutLen);
        } else {
            // sum/mean：对 abs(x-target) 做规约
            // 单核/无workspace场景直接走原逻辑，避免 SyncAll/workspace 相关的额外约束与开销
            if (blockNum == 1 || !hasWorkspace) {
                float acc = ComputeSumFloatRange(0, this->totalLength);
                if (this->mode == 1) {
                    acc /= static_cast<float>(static_cast<int32_t>(this->totalLength));
                }
                StoreScalarFromFloat(acc);
                return;
            }

            float partial = 0.0f;
            if (coreLength != 0) {
                partial = ComputeSumFloatRange(coreStart, coreStart + coreLength);
            }
            workspaceGm.SetValue(blockIdx, partial);
            SyncAll();

            if (blockIdx == 0) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < blockNum; i++) {
                    acc += workspaceGm.GetValue(i);
                }
                if (this->mode == 1) {
                    // aicore限制：不允许 unsigned int 直接 cast 到 float，这里先转成 int32 再转 float
                    acc /= static_cast<float>(static_cast<int32_t>(this->totalLength));
                }
                StoreScalarFromFloat(acc);
            }
            return;
        }
    }

private:
    __aicore__ inline uint32_t CalcTileLenAligned(uint32_t offset, uint32_t end) const
    {
        uint32_t len = end - offset;
        if (len > this->tileDataNum) {
            len = this->tileDataNum;
        }
        // DataCopy 对 src/dst 起始地址有 32B 对齐要求；offset 可能不对齐时，用小tile先把 offset 对齐
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(DTYPE_X);
        if constexpr (ALIGN_NUM > 1) {
            const uint32_t mis = offset % ALIGN_NUM;
            if (mis != 0U && len >= ALIGN_NUM) {
                const uint32_t prologue = ALIGN_NUM - mis;
                if (prologue < len) {
                    len = prologue;
                }
            }
        }
        return len;
    }

    __aicore__ inline bool IsPrefixBroadcast(const int64_t* inShape) const
    {
        // 仅优化“前缀维度广播”的常见场景：
        // inShape 形如 [1,1,...,Dk,...] 且从第一个非1维开始与 outShape 完全一致。
        // 在该场景下：inIdx = outIdx % inLength，可用顺序DataCopy替代逐元素GetBroadcastIndex。
        const int dims = static_cast<int>(this->numDims);
        bool seenNonOne = false;
        for (int i = 0; i < dims; i++) {
            if (!seenNonOne) {
                if (inShape[i] == 1) {
                    continue;
                }
                seenNonOne = true;
            }
            if (inShape[i] != this->outShape[i]) {
                return false;
            }
        }
        return true;
    }

    template <typename T>
    __aicore__ inline void FillInputPrefixBroadcast(LocalTensor<T>& dst, GlobalTensor<T>& src, uint32_t srcLength,
                                                    uint32_t offset, uint32_t len)
    {
        // 前缀广播：dst[i] = src[(offset+i) % srcLength]，尽量用DataCopy成段搬运
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(T);
        uint32_t dstPos = 0;
        uint32_t cur = (srcLength == 0) ? 0U : (offset % srcLength);
        while (dstPos < len) {
            // 先把dst对齐到32B，保证后续DataCopy合法
            if constexpr (ALIGN_NUM > 1) {
                const uint32_t misDst = dstPos % ALIGN_NUM;
                if (misDst != 0U) {
                    uint32_t fix = ALIGN_NUM - misDst;
                    if (fix > (len - dstPos)) {
                        fix = len - dstPos;
                    }
                    for (uint32_t i = 0; i < fix; i++) {
                        uint32_t idx = cur + i;
                        while (idx >= srcLength) {
                            idx -= srcLength;
                        }
                        dst.SetValue(dstPos + i, src.GetValue(idx));
                    }
                    dstPos += fix;
                    cur += fix;
                    while (cur >= srcLength) {
                        cur -= srcLength;
                    }
                    continue;
                }
            }

            uint32_t remain = len - dstPos;
            uint32_t chunk = srcLength - cur;
            if (chunk > remain) {
                chunk = remain;
            }

            uint32_t aligned = 0;
            if constexpr (ALIGN_NUM > 1) {
                if ((cur % ALIGN_NUM) == 0U) {
                    aligned = (chunk / ALIGN_NUM) * ALIGN_NUM;
                    if (aligned > 0) {
                        DataCopy(dst[dstPos], src[cur], aligned);
                    }
                }
            } else {
                aligned = chunk;
                if (aligned > 0) {
                    DataCopy(dst[dstPos], src[cur], aligned);
                }
            }

            for (uint32_t i = aligned; i < chunk; i++) {
                dst.SetValue(dstPos + i, src.GetValue(cur + i));
            }
            dstPos += chunk;
            cur += chunk;
            if (cur >= srcLength) {
                cur = 0;
            }
        }
    }

    __aicore__ inline void CalcStrides()
    {
        // 预计算连续存储下的stride，减少广播寻址开销
        for (int i = 0; i < MAX_DIM_NUM; i++) {
            xStride[i] = 1;
            targetStride[i] = 1;
            outStride[i] = 1;
        }
        int dims = static_cast<int>(this->numDims);
        if (dims <= 1) {
            return;
        }
        for (int i = dims - 2; i >= 0; --i) {
            xStride[i] = xStride[i + 1] * xShape[i + 1];
            targetStride[i] = targetStride[i + 1] * targetShape[i + 1];
            outStride[i] = outStride[i + 1] * outShape[i + 1];
        }
    }

    __aicore__ inline uint32_t GetBroadcastIndex(uint32_t outIndex, const int64_t* inShape, const int64_t* inStride)
    {
        // outIndex为广播后扁平索引，计算对应输入的扁平索引
        int dims = static_cast<int>(this->numDims);
        int64_t tmp = static_cast<int64_t>(outIndex);
        int64_t inIdx = 0;
        for (int i = 0; i < dims; i++) {
            const int64_t stride = outStride[i];
            const int64_t coord = (stride == 0) ? 0 : (tmp / stride);
            tmp -= coord * stride;
            if (inShape[i] != 1) {
                inIdx += coord * inStride[i];
            }
        }
        return static_cast<uint32_t>(inIdx);
    }

    __aicore__ inline float Bf16BitsToFloat(uint16_t bits) const
    {
        union {
            uint32_t u;
            float f;
        } pun;
        pun.u = static_cast<uint32_t>(bits) << 16;
        return pun.f;
    }

    __aicore__ inline uint16_t FloatToBf16Bits(float v) const
    {
        union {
            float f;
            uint32_t u;
        } pun;
        pun.f = v;
        uint32_t u = pun.u;
        const uint32_t lsb = (u >> 16) & 1U;
        u += 0x7FFFU + lsb;
        return static_cast<uint16_t>(u >> 16);
    }

    __aicore__ inline float Fp16BitsToFloat(uint16_t bits) const
    {
        // fp16 bits -> float32（用于sum two-pass的最终reduce）
        const uint32_t h = bits;
        const uint32_t sign = (h & 0x8000U) << 16;
        uint32_t exp = (h >> 10) & 0x1FU;
        uint32_t mant = h & 0x03FFU;

        uint32_t fBits = 0;
        if (exp == 0) {
            if (mant == 0) {
                fBits = sign;
            } else {
                // subnormal
                while ((mant & 0x0400U) == 0) {
                    mant <<= 1;
                    exp -= 1;
                }
                exp += 1;
                mant &= 0x03FFU;
                const uint32_t fExp = (exp + (127 - 15)) << 23;
                const uint32_t fMant = mant << 13;
                fBits = sign | fExp | fMant;
            }
        } else if (exp == 0x1FU) {
            // inf / NaN
            fBits = sign | 0x7F800000U | (mant << 13);
        } else {
            const uint32_t fExp = (exp + (127 - 15)) << 23;
            const uint32_t fMant = mant << 13;
            fBits = sign | fExp | fMant;
        }

        union {
            uint32_t u;
            float f;
        } pun;
        pun.u = fBits;
        return pun.f;
    }

    __aicore__ inline uint32_t FloorPow2(uint32_t v) const
    {
        // 返回 <= v 的最大 2^k（v==0返回0）
        if (v == 0) {
            return 0;
        }
        uint32_t p = 1;
        while ((p << 1) != 0 && (p << 1) <= v) {
            p <<= 1;
        }
        return p;
    }

    __aicore__ inline uint16_t FloatToFp16Bits(float v) const
    {
        // float32 -> fp16 bits，round-to-nearest-even，溢出到 inf（与 torch CPU 行为一致）
        union {
            float f;
            uint32_t u;
        } pun;
        pun.f = v;
        const uint32_t f = pun.u;

        const uint32_t sign = (f >> 16) & 0x8000U;
        const uint32_t exp = (f >> 23) & 0xFFU;
        uint32_t mant = f & 0x7FFFFFU;

        // NaN / Inf
        if (exp == 0xFFU) {
            if (mant != 0U) {
                // quiet NaN：保留部分payload，避免mant=0
                uint16_t payload = static_cast<uint16_t>(mant >> 13);
                if (payload == 0) {
                    payload = 1;
                }
                return static_cast<uint16_t>(sign | 0x7C00U | payload);
            }
            return static_cast<uint16_t>(sign | 0x7C00U);
        }

        // 计算 fp16 的指数（可能为负）
        int32_t halfExp = static_cast<int32_t>(exp) - 127 + 15;
        if (halfExp >= 31) {
            // overflow -> inf
            return static_cast<uint16_t>(sign | 0x7C00U);
        }

        if (halfExp <= 0) {
            // subnormal / underflow
            if (halfExp < -10) {
                return static_cast<uint16_t>(sign);
            }
            mant |= 0x800000U;
            const int32_t shift = 1 - halfExp; // 1..10
            uint32_t mantShifted = mant >> shift;
            const uint32_t lsb = (mantShifted >> 13) & 1U;
            mantShifted += 0x0FFFU + lsb;
            const uint16_t halfMant = static_cast<uint16_t>(mantShifted >> 13);
            // rounding 可能把 subnormal 推到最小normal（0x0400）
            if (halfMant == 0x0400U) {
                return static_cast<uint16_t>(sign | 0x0400U);
            }
            return static_cast<uint16_t>(sign | halfMant);
        }

        // normal
        const uint32_t lsb = (mant >> 13) & 1U;
        mant += 0x0FFFU + lsb;
        if ((mant & 0x00800000U) != 0U) {
            // mantissa overflow，指数+1
            mant = 0;
            halfExp += 1;
            if (halfExp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00U);
            }
        }
        const uint16_t halfMant = static_cast<uint16_t>(mant >> 13);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(halfExp) << 10) | halfMant);
    }

    __aicore__ inline void StoreScalarFromFloat(float v)
    {
        if constexpr (std::is_same_v<DTYPE_Y, bfloat16_t>) {
            yGmU16.SetValue(0, FloatToBf16Bits(v));
        } else if constexpr (std::is_same_v<DTYPE_Y, half>) {
            yGmFp16U16.SetValue(0, FloatToFp16Bits(v));
        } else {
            yGm.SetValue(0, static_cast<DTYPE_Y>(v));
        }
    }

    __aicore__ inline float ComputeSumFloatRange(uint32_t begin, uint32_t end)
    {
        float acc = 0.0f;
        uint32_t offset = begin;
        if (offset >= end) {
            return acc;
        }

        // 两段流水（CopyIn/MTE2 -> Compute/VEC）：双缓冲把搬运与计算尽量重叠
        uint32_t curLen = CalcTileLenAligned(offset, end);
        CopyIn(offset, curLen);
        offset += curLen;
        uint32_t prevLen = curLen;

        while (offset < end) {
            const uint32_t nextLen = CalcTileLenAligned(offset, end);
            CopyIn(offset, nextLen);
            acc += ComputeSumFloat(prevLen);
            prevLen = nextLen;
            offset += nextLen;
        }
        acc += ComputeSumFloat(prevLen);
        return acc;
    }

    template <typename TX, typename TT>
    __aicore__ inline float ComputeSumFloatImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t len,
                                               std::false_type)
    {
        if constexpr (std::is_same_v<TX, half>) {
            // 先在fp16里做abs diff（与torch一致），再cast到float做sum
            Sub(xLocal, xLocal, targetLocal, len);
            Abs(xLocal, xLocal, len);

            LocalTensor<float> floatBuf = castBuf.Get<float>();
            LocalTensor<float> xF = floatBuf;
            LocalTensor<float> tmp = floatBuf[this->tileDataNum];
            Cast(xF, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(len));
            ReduceSum(xF, xF, tmp, len);
            return xF.GetValue(0);
        } else {
            // float32: 直接float计算
            Sub(xLocal, xLocal, targetLocal, len);
            Abs(xLocal, xLocal, len);
            ReduceSum(xLocal, xLocal, targetLocal, len);
            return static_cast<float>(xLocal.GetValue(0));
        }
    }

    template <typename TX, typename TT>
    __aicore__ inline float ComputeSumFloatImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t len,
                                               std::true_type)
    {
        static_assert(std::is_same_v<TX, bfloat16_t>, "ComputeSumFloatImpl bf16: TX must be bfloat16_t");
        static_assert(std::is_same_v<TT, bfloat16_t>, "ComputeSumFloatImpl bf16: TT must be bfloat16_t");

        // bf16 mean：使用官方 Cast 转 float，在 float 中完成 abs + ReduceSum（最终输出仍按 bf16 存储），
        // 实测与 PyTorch CPU(mean) 对齐，且比手写 bit unpack + 双 ReduceSum 更快。
        // bf16 sum：不同平台/版本上精度语义差异更大，保留原先更“保守”的路径，避免引入新的WA风险。
        if (this->mode != 2) { // mean
            LocalTensor<float> floatBuf = castBuf.Get<float>();
            LocalTensor<float> xF = floatBuf;
            LocalTensor<float> tF = floatBuf[this->tileDataNum];

            Cast(xF, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(len));
            Cast(tF, targetLocal, RoundMode::CAST_NONE, static_cast<int32_t>(len));
            Sub(xF, xF, tF, len);
            Abs(xF, xF, len);
            ReduceSum(xF, xF, tF, len);
            return xF.GetValue(0);
        }

        uint32_t pairCount = len >> 1;
        // UB对齐要求严格：仅当pairCount为8的倍数时走矢量化（保证float分段起始32B对齐）
        // 这里先向下取8的倍数做矢量化，剩余部分走标量兜底，兼顾性能与健壮性。
        uint32_t alignedPair = pairCount & (~7U);
        if (alignedPair == 0) {
            float acc = 0.0f;
            LocalTensor<uint16_t> xU16 = xLocal.template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 = targetLocal.template ReinterpretCast<uint16_t>();
            for (uint32_t i = 0; i < len; i++) {
                const float xv = Bf16BitsToFloat(xU16.GetValue(i));
                const float tv = Bf16BitsToFloat(tU16.GetValue(i));
                const float dv = (xv > tv) ? (xv - tv) : (tv - xv);
                // round到bf16再回float，保持与torch一致
                acc += Bf16BitsToFloat(FloatToBf16Bits(dv));
            }
            return acc;
        }

        LocalTensor<float> floatBuf = castBuf.Get<float>();
        LocalTensor<float> xEven = floatBuf;
        LocalTensor<float> tEven = floatBuf[alignedPair];
        LocalTensor<float> xOdd = floatBuf[alignedPair * 2];
        LocalTensor<float> tOdd = floatBuf[alignedPair * 3];

        // bf16 -> float（按pair拆 even/odd），随后在float中做 abs diff
        ConvertBf16ToFloat2(xEven, tEven, xOdd, tOdd, xLocal, targetLocal, alignedPair * 2);
        Sub(xEven, xEven, tEven, alignedPair);
        Abs(xEven, xEven, alignedPair);
        Sub(xOdd, xOdd, tOdd, alignedPair);
        Abs(xOdd, xOdd, alignedPair);

        // sum：在 float 中做 “round到bf16再回float”（贴近 sum 的精度行为）
        RoundFloatToBf16InPlace(xEven, tEven, alignedPair);
        RoundFloatToBf16InPlace(xOdd, tOdd, alignedPair);

        // 将 even/odd 合并后只做一次归约：sum(xEven)+sum(xOdd) == sum(xEven+xOdd)
        Add(xEven, xEven, xOdd, alignedPair);
        ReduceSum(xEven, xEven, tEven, alignedPair);
        float acc = xEven.GetValue(0);

        // tail：pairCount不是8倍数/len为奇数的部分走标量兜底
        if (alignedPair * 2 < len) {
            LocalTensor<uint16_t> xU16 = xLocal.template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 = targetLocal.template ReinterpretCast<uint16_t>();
            for (uint32_t i = alignedPair * 2; i < len; i++) {
                const float xv = Bf16BitsToFloat(xU16.GetValue(i));
                const float tv = Bf16BitsToFloat(tU16.GetValue(i));
                const float dv = (xv > tv) ? (xv - tv) : (tv - xv);
                // sum：round到bf16再回float，保持与sum路径一致
                acc += Bf16BitsToFloat(FloatToBf16Bits(dv));
            }
        }
        return acc;
    }

    __aicore__ inline float ComputeSumFloat(uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_TARGET> targetLocal = inQueueTarget.DeQue<DTYPE_TARGET>();

        float partial = ComputeSumFloatImpl(xLocal, targetLocal, len, std::is_same<DTYPE_X, bfloat16_t> {});

        inQueueX.FreeTensor(xLocal);
        inQueueTarget.FreeTensor(targetLocal);
        return partial;
    }

    __aicore__ inline void ConvertBf16ToFloat2(LocalTensor<float>& xEven, LocalTensor<float>& tEven,
                                               LocalTensor<float>& xOdd, LocalTensor<float>& tOdd,
                                               const LocalTensor<bfloat16_t>& xLocal,
                                               const LocalTensor<bfloat16_t>& tLocal, uint32_t len)
    {
        // 将bf16按(bit<<16)映射为float32；按pair处理：每个uint32包含2个bf16
        uint32_t pairCount = len >> 1; // floor(len/2)
        if (pairCount == 0) {
            return;
        }

        LocalTensor<uint32_t> xPacked = xLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> tPacked = tLocal.template ReinterpretCast<uint32_t>();

        LocalTensor<uint32_t> xEvenBits = xEven.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> tEvenBits = tEven.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> xOddBits = xOdd.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> tOddBits = tOdd.template ReinterpretCast<uint32_t>();

        // even: bf16_0 在低16位 => <<16
        ShiftLeft(xEvenBits, xPacked, static_cast<uint32_t>(16), pairCount);
        ShiftLeft(tEvenBits, tPacked, static_cast<uint32_t>(16), pairCount);

        // odd: bf16_1 在高16位 => (>>16)<<16（逻辑右移）
        ShiftRight(xOddBits, xPacked, static_cast<uint32_t>(16), pairCount);
        ShiftLeft(xOddBits, xOddBits, static_cast<uint32_t>(16), pairCount);

        ShiftRight(tOddBits, tPacked, static_cast<uint32_t>(16), pairCount);
        ShiftLeft(tOddBits, tOddBits, static_cast<uint32_t>(16), pairCount);
    }

    __aicore__ inline void ConvertFloat2ToBf16(LocalTensor<bfloat16_t>& yLocal,
                                               LocalTensor<float>& xEven, LocalTensor<float>& xOdd,
                                               LocalTensor<float>& scratchEven, LocalTensor<float>& scratchOdd,
                                               uint32_t len)
    {
        // 将float32结果转换为bf16并写回yLocal；按pair打包为uint32写入
        uint32_t pairCount = len >> 1;
        if (pairCount == 0) {
            return;
        }

        // scratchEven/scratchOdd 复用为u32临时：先算lsb，再产出bf16 bits
        LocalTensor<uint32_t> evenTmpU32 = scratchEven.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> evenTmpI32 = scratchEven.template ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> oddTmpU32 = scratchOdd.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> oddTmpI32 = scratchOdd.template ReinterpretCast<int32_t>();

        LocalTensor<uint32_t> evenBitsU32 = xEven.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> evenBitsI32 = xEven.template ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> oddBitsU32 = xOdd.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> oddBitsI32 = xOdd.template ReinterpretCast<int32_t>();

        // even: u += 0x7FFF + lsb，然后bf16 = u >> 16
        ShiftRight(evenTmpU32, evenBitsU32, static_cast<uint32_t>(16), pairCount); // hi
        ShiftLeft(evenTmpU32, evenTmpU32, static_cast<uint32_t>(31), pairCount);
        ShiftRight(evenTmpU32, evenTmpU32, static_cast<uint32_t>(31), pairCount); // lsb
        Adds(evenBitsI32, evenBitsI32, static_cast<int32_t>(0x7FFF), pairCount);
        Add(evenBitsI32, evenBitsI32, evenTmpI32, pairCount);
        ShiftRight(evenTmpU32, evenBitsU32, static_cast<uint32_t>(16), pairCount); // bf16 bits

        // odd
        ShiftRight(oddTmpU32, oddBitsU32, static_cast<uint32_t>(16), pairCount); // hi
        ShiftLeft(oddTmpU32, oddTmpU32, static_cast<uint32_t>(31), pairCount);
        ShiftRight(oddTmpU32, oddTmpU32, static_cast<uint32_t>(31), pairCount); // lsb
        Adds(oddBitsI32, oddBitsI32, static_cast<int32_t>(0x7FFF), pairCount);
        Add(oddBitsI32, oddBitsI32, oddTmpI32, pairCount);
        ShiftRight(oddTmpU32, oddBitsU32, static_cast<uint32_t>(16), pairCount); // bf16 bits

        // pack: (odd<<16) + even
        ShiftLeft(oddTmpU32, oddTmpU32, static_cast<uint32_t>(16), pairCount);
        LocalTensor<int32_t> yPackedI32 = yLocal.template ReinterpretCast<int32_t>();
        Add(yPackedI32, oddTmpU32.template ReinterpretCast<int32_t>(),
            evenTmpU32.template ReinterpretCast<int32_t>(), pairCount);
    }

    __aicore__ inline void RoundFloatToBf16InPlace(LocalTensor<float>& v, LocalTensor<float>& scratch, uint32_t len)
    {
        // 将 float32 按 bf16 round-to-nearest-even 后再扩展回 float32：
        // 等价于 Bf16BitsToFloat(FloatToBf16Bits(v))，用于对齐 torch 在 bf16 张量上的舍入行为。
        if (len == 0) {
            return;
        }

        LocalTensor<uint32_t> vU32 = v.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> vI32 = v.template ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> tmpU32 = scratch.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> tmpI32 = scratch.template ReinterpretCast<int32_t>();

        // lsb = (u >> 16) & 1
        ShiftRight(tmpU32, vU32, static_cast<uint32_t>(16), len);
        ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(31), len);
        ShiftRight(tmpU32, tmpU32, static_cast<uint32_t>(31), len);

        // u += 0x7FFF + lsb
        Adds(vI32, vI32, static_cast<int32_t>(0x7FFF), len);
        Add(vI32, vI32, tmpI32, len);

        // 保留高16位（bf16 bits），低16位清零
        ShiftRight(tmpU32, vU32, static_cast<uint32_t>(16), len);
        ShiftLeft(vU32, tmpU32, static_cast<uint32_t>(16), len);
    }

    template <typename T>
    __aicore__ inline void FillInput(LocalTensor<T>& dst, GlobalTensor<T>& src, uint32_t srcLength,
                                     const int64_t* inShape, const int64_t* inStride, uint32_t offset, uint32_t len)
    {
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(T);
        uint32_t aligned = (len / ALIGN_NUM) * ALIGN_NUM;

        // 不需要广播：直接搬运
        if (srcLength == this->totalLength) {
            if (aligned > 0) {
                DataCopy(dst, src[offset], aligned);
            }
            for (uint32_t i = aligned; i < len; i++) {
                dst.SetValue(i, src.GetValue(offset + i));
            }
            return;
        }
        // 标量广播：duplicate
        if (srcLength == 1) {
            T v = src.GetValue(0);
            // bfloat16_t 的 Duplicate/矢量填充在部分环境支持不完整，这里仅对非bf16走矢量Duplicate提速
            if constexpr (!std::is_same_v<T, bfloat16_t>) {
                Duplicate(dst, v, static_cast<int32_t>(len));
            } else {
                for (uint32_t i = 0; i < len; i++) {
                    dst.SetValue(i, v);
                }
            }
            return;
        }
        // 常见广播：前缀维度广播（inIdx = outIdx % inLength），用DataCopy替代逐元素索引
        if (IsPrefixBroadcast(inShape)) {
            FillInputPrefixBroadcast(dst, src, srcLength, offset, len);
            return;
        }
        // 通用广播：逐元素取值（性能较差，但保证正确性）
        for (uint32_t i = 0; i < len; i++) {
            uint32_t outIdx = offset + i;
            uint32_t inIdx = GetBroadcastIndex(outIdx, inShape, inStride);
            dst.SetValue(i, src.GetValue(inIdx));
        }
    }

    __aicore__ inline void FillInputBf16(LocalTensor<bfloat16_t>& dst, GlobalTensor<uint16_t>& srcU16,
                                         uint32_t srcLength, const int64_t* inShape, const int64_t* inStride,
                                         uint32_t offset, uint32_t len)
    {
        // bf16在m310上只能按bit搬运：使用uint16视图读写
        LocalTensor<uint16_t> dstU16 = dst.template ReinterpretCast<uint16_t>();
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(uint16_t);
        uint32_t aligned = (len / ALIGN_NUM) * ALIGN_NUM;

        if (srcLength == this->totalLength) {
            if (aligned > 0) {
                DataCopy(dstU16, srcU16[offset], aligned);
            }
            for (uint32_t i = aligned; i < len; i++) {
                dstU16.SetValue(i, srcU16.GetValue(offset + i));
            }
            return;
        }
        if (srcLength == 1) {
            uint16_t v = srcU16.GetValue(0);
            for (uint32_t i = 0; i < len; i++) {
                dstU16.SetValue(i, v);
            }
            return;
        }
        if (IsPrefixBroadcast(inShape)) {
            // 复用前缀广播逻辑：用uint16视图做顺序搬运
            FillInputPrefixBroadcast(dstU16, srcU16, srcLength, offset, len);
            return;
        }
        for (uint32_t i = 0; i < len; i++) {
            uint32_t outIdx = offset + i;
            uint32_t inIdx = GetBroadcastIndex(outIdx, inShape, inStride);
            dstU16.SetValue(i, srcU16.GetValue(inIdx));
        }
    }

    template <typename TX, typename TT>
    __aicore__ inline void CopyInImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t offset,
                                      uint32_t len, std::false_type)
    {
        FillInput<TX>(xLocal, xGm, this->xLength, this->xShape, this->xStride, offset, len);
        FillInput<TT>(targetLocal, targetGm, this->targetLength, this->targetShape, this->targetStride, offset, len);
    }

    template <typename TX, typename TT>
    __aicore__ inline void CopyInImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t offset,
                                      uint32_t len, std::true_type)
    {
        static_assert(std::is_same_v<TX, bfloat16_t>, "CopyInImpl bf16: TX must be bfloat16_t");
        static_assert(std::is_same_v<TT, bfloat16_t>, "CopyInImpl bf16: TT must be bfloat16_t");
        FillInputBf16(reinterpret_cast<LocalTensor<bfloat16_t>&>(xLocal), xGmU16, this->xLength, this->xShape,
                      this->xStride, offset, len);
        FillInputBf16(reinterpret_cast<LocalTensor<bfloat16_t>&>(targetLocal), targetGmU16, this->targetLength,
                      this->targetShape, this->targetStride, offset, len);
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_TARGET> targetLocal = inQueueTarget.AllocTensor<DTYPE_TARGET>();

        CopyInImpl(xLocal, targetLocal, offset, len, std::is_same<DTYPE_X, bfloat16_t> {});

        inQueueX.EnQue(xLocal);
        inQueueTarget.EnQue(targetLocal);
    }

    template <typename TX, typename TT, typename TY>
    __aicore__ inline void ComputeNoneImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal,
                                          LocalTensor<TY>& yLocal, uint32_t len, std::false_type)
    {
        Sub(yLocal, xLocal, targetLocal, len);
        Abs(yLocal, yLocal, len);
    }

    template <typename TX, typename TT, typename TY>
    __aicore__ inline void ComputeNoneImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal,
                                          LocalTensor<TY>& yLocal, uint32_t len, std::true_type)
    {
        static_assert(std::is_same_v<TX, bfloat16_t>, "ComputeNoneImpl bf16: TX must be bfloat16_t");
        static_assert(std::is_same_v<TT, bfloat16_t>, "ComputeNoneImpl bf16: TT must be bfloat16_t");
        static_assert(std::is_same_v<TY, bfloat16_t>, "ComputeNoneImpl bf16: TY must be bfloat16_t");

        uint32_t pairCount = len >> 1;
        // UB对齐要求严格：仅当pairCount为8的倍数时走矢量化（保证float分段起始32B对齐）；否则整段走标量兜底
        if (pairCount == 0 || (pairCount & 7U) != 0) {
            LocalTensor<uint16_t> xU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal).template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal).template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> yU16 =
                reinterpret_cast<LocalTensor<bfloat16_t>&>(yLocal).template ReinterpretCast<uint16_t>();
            for (uint32_t i = 0; i < len; i++) {
                const float xv = Bf16BitsToFloat(xU16.GetValue(i));
                const float tv = Bf16BitsToFloat(tU16.GetValue(i));
                const float dv = (xv > tv) ? (xv - tv) : (tv - xv);
                yU16.SetValue(i, FloatToBf16Bits(dv));
            }
            return;
        }

        // m310 bf16矢量算子不可靠：按pair(bit)转换到float计算，再按round-to-nearest-even回写bf16
        LocalTensor<float> floatBuf = castBuf.Get<float>();
        LocalTensor<float> xEven = floatBuf;
        LocalTensor<float> tEven = floatBuf[pairCount];
        LocalTensor<float> xOdd = floatBuf[pairCount * 2];
        LocalTensor<float> tOdd = floatBuf[pairCount * 3];

        ConvertBf16ToFloat2(xEven, tEven, xOdd, tOdd, reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal),
                            reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal), len);
        Sub(xEven, xEven, tEven, pairCount);
        Abs(xEven, xEven, pairCount);
        Sub(xOdd, xOdd, tOdd, pairCount);
        Abs(xOdd, xOdd, pairCount);
        ConvertFloat2ToBf16(reinterpret_cast<LocalTensor<bfloat16_t>&>(yLocal), xEven, xOdd, tEven, tOdd, len);

        // 处理最后一个落单元素（len为奇数）
        if ((len & 1U) != 0) {
            const uint32_t idx = pairCount * 2;
            LocalTensor<uint16_t> xU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal).template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal).template ReinterpretCast<uint16_t>();
            const float xv = Bf16BitsToFloat(xU16.GetValue(idx));
            const float tv = Bf16BitsToFloat(tU16.GetValue(idx));
            const float dv = (xv > tv) ? (xv - tv) : (tv - xv);
            reinterpret_cast<LocalTensor<bfloat16_t>&>(yLocal).template ReinterpretCast<uint16_t>().SetValue(
                idx, FloatToBf16Bits(dv));
        }
    }

    __aicore__ inline void ComputeNone(uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_TARGET> targetLocal = inQueueTarget.DeQue<DTYPE_TARGET>();
        LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        ComputeNoneImpl(xLocal, targetLocal, yLocal, len, std::is_same<DTYPE_X, bfloat16_t> {});

        outQueueY.EnQue<DTYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueTarget.FreeTensor(targetLocal);
    }

    template <typename TX, typename TT>
    __aicore__ inline float ComputeReduceImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t len,
                                              std::false_type)
    {
        // legacy：仅用于float32路径的sum/mean（fp16/bf16已经在ComputeSumFloat里统一对齐torch）
        Sub(xLocal, xLocal, targetLocal, len);
        Abs(xLocal, xLocal, len);
        ReduceSum(xLocal, xLocal, targetLocal, len);
        return static_cast<float>(xLocal.GetValue(0));
    }

    template <typename TX, typename TT>
    __aicore__ inline float ComputeReduceImpl(LocalTensor<TX>& xLocal, LocalTensor<TT>& targetLocal, uint32_t len,
                                              std::true_type)
    {
        static_assert(std::is_same_v<TX, bfloat16_t>, "ComputeReduceImpl bf16: TX must be bfloat16_t");
        static_assert(std::is_same_v<TT, bfloat16_t>, "ComputeReduceImpl bf16: TT must be bfloat16_t");

        uint32_t pairCount = len >> 1;
        if (pairCount == 0 || (pairCount & 7U) != 0) {
            // tail较小/不对齐时直接标量累加，避免UB不对齐异常
            LocalTensor<uint16_t> xU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal).template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal).template ReinterpretCast<uint16_t>();
            float partial = 0.0f;
            for (uint32_t i = 0; i < len; i++) {
                const float xv = Bf16BitsToFloat(xU16.GetValue(i));
                const float tv = Bf16BitsToFloat(tU16.GetValue(i));
                partial += (xv > tv) ? (xv - tv) : (tv - xv);
            }
            return partial;
        }

        LocalTensor<float> floatBuf = castBuf.Get<float>();
        LocalTensor<float> xEven = floatBuf;
        LocalTensor<float> tEven = floatBuf[pairCount];
        LocalTensor<float> xOdd = floatBuf[pairCount * 2];
        LocalTensor<float> tOdd = floatBuf[pairCount * 3];

        ConvertBf16ToFloat2(xEven, tEven, xOdd, tOdd, reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal),
                            reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal), len);
        Sub(xEven, xEven, tEven, pairCount);
        Abs(xEven, xEven, pairCount);
        Sub(xOdd, xOdd, tOdd, pairCount);
        Abs(xOdd, xOdd, pairCount);
        ReduceSum(xEven, xEven, tEven, pairCount);
        ReduceSum(xOdd, xOdd, tOdd, pairCount);
        float partial = xEven.GetValue(0) + xOdd.GetValue(0);
        if ((len & 1U) != 0) {
            const uint32_t idx = pairCount * 2;
            LocalTensor<uint16_t> xU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(xLocal).template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tU16 =
                reinterpret_cast<const LocalTensor<bfloat16_t>&>(targetLocal).template ReinterpretCast<uint16_t>();
            const float xv = Bf16BitsToFloat(xU16.GetValue(idx));
            const float tv = Bf16BitsToFloat(tU16.GetValue(idx));
            partial += (xv > tv) ? (xv - tv) : (tv - xv);
        }
        return partial;
    }

    __aicore__ inline float ComputeReduce(uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_TARGET> targetLocal = inQueueTarget.DeQue<DTYPE_TARGET>();

        float partial = ComputeReduceImpl(xLocal, targetLocal, len, std::is_same<DTYPE_X, bfloat16_t> {});

        inQueueX.FreeTensor(xLocal);
        inQueueTarget.FreeTensor(targetLocal);
        return partial;
    }

    template <typename TY>
    __aicore__ inline void CopyOutImpl(LocalTensor<TY>& yLocal, uint32_t offset, uint32_t len, std::false_type)
    {
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(TY);
        uint32_t aligned = (len / ALIGN_NUM) * ALIGN_NUM;
        if (aligned > 0) {
            DataCopy(yGm[offset], yLocal, aligned);
        }
        for (uint32_t i = aligned; i < len; i++) {
            yGm.SetValue(offset + i, yLocal.GetValue(i));
        }
    }

    template <typename TY>
    __aicore__ inline void CopyOutImpl(LocalTensor<TY>& yLocal, uint32_t offset, uint32_t len, std::true_type)
    {
        static_assert(std::is_same_v<TY, bfloat16_t>, "CopyOutImpl bf16: TY must be bfloat16_t");
        // bf16尾部用uint16写回，避免把bf16当fp16读写
        LocalTensor<uint16_t> yU16 = reinterpret_cast<LocalTensor<bfloat16_t>&>(yLocal).template ReinterpretCast<uint16_t>();
        constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / sizeof(uint16_t);
        uint32_t aligned = (len / ALIGN_NUM) * ALIGN_NUM;
        if (aligned > 0) {
            DataCopy(yGmU16[offset], yU16, aligned);
        }
        for (uint32_t i = aligned; i < len; i++) {
            yGmU16.SetValue(offset + i, yU16.GetValue(i));
        }
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();
        CopyOutImpl(yLocal, offset, len, std::is_same<DTYPE_Y, bfloat16_t> {});
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> scalarBuf;
    TBuf<QuePosition::VECCALC> castBuf;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_TARGET> targetGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<float> workspaceGm;
    GlobalTensor<uint16_t> xGmU16;
    GlobalTensor<uint16_t> targetGmU16;
    GlobalTensor<uint16_t> yGmU16;
    GlobalTensor<uint16_t> yGmFp16U16;

    int mode = 1;
    uint32_t totalLength = 0;
    uint16_t totalLengthBf16Bits = 0;
    uint32_t tileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t xLength = 0;
    uint32_t targetLength = 0;
    int64_t numDims = 0;
    bool hasWorkspace = false;

    int64_t xShape[MAX_DIM_NUM] = {0};
    int64_t targetShape[MAX_DIM_NUM] = {0};
    int64_t outShape[MAX_DIM_NUM] = {0};
    int64_t xStride[MAX_DIM_NUM] = {0};
    int64_t targetStride[MAX_DIM_NUM] = {0};
    int64_t outStride[MAX_DIM_NUM] = {0};
};

extern "C" __global__ __aicore__ void l1_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelL1Loss op;
    op.Init(x, target, y, workspace, tiling_data.mode, tiling_data.totalLength, tiling_data.tileNum,
            tiling_data.tileDataNum,
            tiling_data.tailDataNum, tiling_data.xLength, tiling_data.targetLength, tiling_data.numDims,
            tiling_data.totalLengthBf16Bits,
            tiling_data.xShape, tiling_data.targetShape, tiling_data.outShape);
    op.Process();
}
