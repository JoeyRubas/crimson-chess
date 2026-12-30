// Fast C batch decoder for 52-byte CrimsonSample binary records.
// Decodes a batch of B samples directly into contiguous int32/float32 arrays
// for zero-overhead PyTorch MPS training on Apple M5 GPU.

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static const uint8_t KING_BUCKET[64] = {
    0, 0, 1, 2, 2, 1, 0, 0,
    3, 3, 4, 4, 4, 4, 3, 3,
    5, 5, 6, 6, 6, 6, 5, 5,
    5, 5, 6, 6, 6, 6, 5, 5,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
};

static const uint8_t KING_BUCKET_16[64] = {
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  8,  9,  9,  9,  9,  8,  8,
    10, 10, 11, 11, 11, 11, 10, 10,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
};

static inline uint32_t nn_feature_idx_bkt(int persp, int ksq_raw, int pc, int sq, int ft_buckets) {
    int ksq_rel = (persp == 0) ? ksq_raw : (ksq_raw ^ 56);
    int f = ksq_rel & 7;
    int mirror = (f >= 4) ? 7 : 0;
    int bucket;
    if (ft_buckets == 32) {
        int mf = (f < 4) ? f : (7 - f);
        bucket = (ksq_rel >> 3) * 4 + mf;
    } else if (ft_buckets == 16) {
        bucket = KING_BUCKET_16[ksq_rel];
    } else {
        bucket = KING_BUCKET[ksq_rel];
    }
    int p_rel = (persp == 0) ? pc : (((pc < 6 ? 1 : 0) * 6) + (pc < 6 ? pc : pc - 6));
    int sq_rel = ((persp == 0) ? sq : (sq ^ 56)) ^ mirror;
    return (uint32_t)(bucket * 768 + p_rel * 64 + sq_rel);
}

// Decode B records indexed by `indices[0..B]` from `raw` (N * 52 bytes)
// Output layouts:
//   stm_idx:   [B, 32] int32 (padded with 6144 = padding_idx!)
//   ntm_idx:   [B, 32] int32 (padded with 6144 = padding_idx!)
//   tension:   [B, 96] float32 (exact 96-bit Insight #1 features!)
//   bucket:    [B] int64 (0..7)
//   score_cp:  [B] float32
//   wdl:       [B] float32 (0.0, 0.5, 1.0 from STM perspective)
//   vol_cp:    [B] float32 (swing_cp)
//   pol_from:  [B] int64 (0..63, perspective-flipped)
//   pol_to:    [B] int64 (0..63, perspective-flipped)
//   is_quiet:  [B] float32 (1.0 or 0.0)
void decode_batch_ex(
    const uint8_t* raw,
    const int64_t* indices,
    int64_t B,
    int32_t ft_buckets,
    int32_t* stm_idx,
    int32_t* ntm_idx,
    float* tension,
    int64_t* bucket,
    float* score_cp,
    float* wdl,
    float* vol_cp,
    int64_t* pol_from,
    int64_t* pol_to,
    float* is_quiet
) {
    const int32_t PAD = ft_buckets * 768;
    memset(tension, 0, (size_t)B * 96 * sizeof(float));

    for (int64_t i = 0; i < B; i++) {
        const uint8_t* rec = raw + indices[i] * 52;
        uint64_t occ;
        memcpy(&occ, rec, 8);
        const uint8_t* nib = rec + 8;
        uint8_t stm = rec[24];
        uint8_t ksq_w = rec[25];
        uint8_t ksq_b = rec[26];
        uint8_t res_wdl = rec[27];
        int16_t s_score;
        memcpy(&s_score, rec + 28, 2);
        uint16_t best_m;
        memcpy(&best_m, rec + 32, 2);
        uint8_t sflags = rec[34];
        uint8_t pcnt = rec[35];
        uint64_t t_lo;
        uint32_t t_hi;
        uint16_t swing;
        memcpy(&t_lo, rec + 36, 8);
        memcpy(&t_hi, rec + 44, 4);
        memcpy(&swing, rec + 48, 2);

        int32_t* si = stm_idx + i * 32;
        int32_t* ni = ntm_idx + i * 32;
        int k = 0;
        uint64_t tmp = occ;
        while (tmp && k < 32) {
            int sq = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            int pc = (k & 1) ? (nib[k >> 1] >> 4) : (nib[k >> 1] & 15);
            if (pc < 12) {
                uint32_t fw = nn_feature_idx_bkt(0, ksq_w, pc, sq, ft_buckets);
                uint32_t fb = nn_feature_idx_bkt(1, ksq_b, pc, sq, ft_buckets);
                if (stm == 0) {
                    si[k] = (int32_t)fw;
                    ni[k] = (int32_t)fb;
                } else {
                    si[k] = (int32_t)fb;
                    ni[k] = (int32_t)fw;
                }
            } else {
                si[k] = PAD;
                ni[k] = PAD;
            }
            k++;
        }
        for (; k < 32; k++) {
            si[k] = PAD;
            ni[k] = PAD;
        }

        // Unpack exact 96-bit tactical tension features
        float* tf = tension + i * 96;
        uint64_t lo = t_lo;
        while (lo) {
            int bit = __builtin_ctzll(lo);
            lo &= lo - 1;
            tf[bit] = 1.0f;
        }
        uint32_t hi = t_hi;
        while (hi) {
            int bit = __builtin_ctz(hi);
            hi &= hi - 1;
            tf[64 + bit] = 1.0f;
        }

        int bkt = (pcnt <= 2) ? 0 : ((pcnt - 2) / 4);
        if (bkt > 7) bkt = 7;
        bucket[i] = bkt;
        score_cp[i] = (float)s_score;
        wdl[i] = 0.5f * (float)res_wdl;
        vol_cp[i] = (float)swing;

        int flip = (stm == 1) ? 56 : 0;
        int ksq_stm = (stm == 0) ? ksq_w : (ksq_b ^ 56);
        int mirror = ((ksq_stm & 7) >= 4) ? 7 : 0;
        pol_from[i] = ((best_m & 63) ^ flip) ^ mirror;
        pol_to[i] = (((best_m >> 6) & 63) ^ flip) ^ mirror;
        is_quiet[i] = (sflags & 1) ? 1.0f : 0.0f;
    }
}

void decode_batch(
    const uint8_t* raw,
    const int64_t* indices,
    int64_t B,
    int32_t* stm_idx,
    int32_t* ntm_idx,
    float* tension,
    int64_t* bucket,
    float* score_cp,
    float* wdl,
    float* vol_cp,
    int64_t* pol_from,
    int64_t* pol_to,
    float* is_quiet
) {
    decode_batch_ex(raw, indices, B, 8, stm_idx, ntm_idx, tension, bucket, score_cp, wdl, vol_cp, pol_from, pol_to, is_quiet);
}
