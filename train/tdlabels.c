// Sequential-game label builder for 52-byte CrimsonSample records.
// Records of one game are contiguous with increasing ply, so the game can be replayed backwards to build
// TD(lambda) returns in White's frame: G_t = (1-lam)*s_t + lam*G_{t+1}, bootstrapped from the real result.
#include <math.h>
#include <stdint.h>
#include <string.h>

#define REC 52

static inline float white_score(const uint8_t* r, float k) {
    int16_t cp;
    memcpy(&cp, r + 28, 2);
    float p = 1.0f / (1.0f + expf(-(float)cp / k));
    return r[24] == 0 ? p : 1.0f - p;
}

// out_td: TD(lam) win probability from the side to move. out_game: running game id.
int64_t build_labels(const uint8_t* raw, int64_t n, float lam, float k, float* out_td, int32_t* out_game) {
    int64_t games = 0, s = 0;
    while (s < n) {
        int64_t e = s + 1;
        const uint8_t* r0 = raw + s * REC;
        uint16_t prev_ply;
        memcpy(&prev_ply, r0 + 50, 2);
        float z = 0.5f * (float)r0[27];
        float z_w = r0[24] == 0 ? z : 1.0f - z;
        while (e < n) {
            const uint8_t* r = raw + e * REC;
            uint16_t ply;
            memcpy(&ply, r + 50, 2);
            float ze = 0.5f * (float)r[27];
            float ze_w = r[24] == 0 ? ze : 1.0f - ze;
            if (ply <= prev_ply || ze_w != z_w) break;
            prev_ply = ply;
            e++;
        }
        float g = z_w;
        uint16_t next_ply = prev_ply + 1;
        for (int64_t i = e - 1; i >= s; i--) {
            const uint8_t* r = raw + i * REC;
            uint16_t ply;
            memcpy(&ply, r + 50, 2);
            float l = lam;
            int gap = (int)next_ply - (int)ply;
            for (int j = 1; j < gap && j < 20; j++) l *= lam;
            g = (1.0f - l) * white_score(r, k) + l * g;
            out_td[i] = r[24] == 0 ? g : 1.0f - g;
            out_game[i] = (int32_t)games;
            next_ply = ply;
        }
        games++;
        s = e;
    }
    return games;
}
