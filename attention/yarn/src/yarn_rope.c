/**
 * yarn_rope.c
 * 
 * YaRN RoPE の純粋C実装。
 * 元の Python/PyTorch コードと数学的に等価。
 */

#include "yarn_rope.h"
#include <string.h>
#include <assert.h>

/* ---------- 内部ユーティリティ ---------- */

static inline float* alloc_f(size_t n) {
    float* p = (float*)malloc(n * sizeof(float));
    assert(p != NULL);
    return p;
}

static inline void zero_f(float* p, size_t n) {
    memset(p, 0, n * sizeof(float));
}

/* ---------- mscale ---------- */

float yarn_get_mscale(float scale, float mscale_param) {
    if (scale <= 1.0f) return 1.0f;
    return 0.1f * mscale_param * logf(scale) + 1.0f;
}

/* ---------- inv_freq 計算 ---------- */

void yarn_compute_inv_freq(float* out, int dim, float base) {
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float exponent = (2.0f * i) / dim;
        out[i] = 1.0f / powf(base, exponent);
    }
}

void yarn_compute_yarn_inv_freq(
    float* out,
    int dim,
    float base,
    float scale,
    int original_max_position_embeddings,
    float beta_fast,
    float beta_slow
) {
    int half = dim / 2;
    float* base_inv_freq = alloc_f(half);
    yarn_compute_inv_freq(base_inv_freq, dim, base);

    if (scale <= 1.0f) {
        memcpy(out, base_inv_freq, half * sizeof(float));
        free(base_inv_freq);
        return;
    }

    float* inv_freq_pi = alloc_f(half);
    for (int i = 0; i < half; i++) {
        inv_freq_pi[i] = base_inv_freq[i] / scale;
    }

    for (int i = 0; i < half; i++) {
        float wavelength = 2.0f * (float)M_PI / base_inv_freq[i];
        float rotations = original_max_position_embeddings / wavelength;

        float gamma = (rotations - beta_slow) / (beta_fast - beta_slow);
        if (gamma < 0.0f) gamma = 0.0f;
        if (gamma > 1.0f) gamma = 1.0f;

        out[i] = inv_freq_pi[i] * (1.0f - gamma) + base_inv_freq[i] * gamma;
    }

    free(base_inv_freq);
    free(inv_freq_pi);
}

/* ---------- ライフサイクル ---------- */

YarnRopeContext* yarn_rope_create(
    int dim,
    float base,
    float scale,
    int original_max_position_embeddings,
    float beta_fast,
    float beta_slow,
    int dynamic,
    float mscale_param
) {
    YarnRopeContext* ctx = (YarnRopeContext*)malloc(sizeof(YarnRopeContext));
    assert(ctx != NULL);

    ctx->dim = dim;
    ctx->base = base;
    ctx->scale = scale;
    ctx->original_max_position_embeddings = original_max_position_embeddings;
    ctx->beta_fast = beta_fast;
    ctx->beta_slow = beta_slow;
    ctx->dynamic = dynamic;
    ctx->mscale_param = mscale_param;
    ctx->attention_scaling = yarn_get_mscale(scale, mscale_param);

    int half = dim / 2;
    ctx->inv_freq = alloc_f(half);
    ctx->cos_cache = NULL;
    ctx->sin_cache = NULL;
    ctx->cache_seq_len = 0;

    yarn_compute_yarn_inv_freq(
        ctx->inv_freq, dim, base, scale,
        original_max_position_embeddings, beta_fast, beta_slow
    );

    return ctx;
}

void yarn_rope_free(YarnRopeContext* ctx) {
    if (!ctx) return;
    free(ctx->inv_freq);
    free(ctx->cos_cache);
    free(ctx->sin_cache);
    free(ctx);
}

/* ---------- キャッシュ ---------- */

void yarn_rope_build_cache(YarnRopeContext* ctx, int seq_len) {
    if (ctx->dynamic) {
        float new_scale = (seq_len > ctx->original_max_position_embeddings)
            ? (float)seq_len / ctx->original_max_position_embeddings
            : 1.0f;
        ctx->scale = new_scale;
        ctx->attention_scaling = yarn_get_mscale(new_scale, ctx->mscale_param);
        yarn_compute_yarn_inv_freq(
            ctx->inv_freq, ctx->dim, ctx->base, new_scale,
            ctx->original_max_position_embeddings, ctx->beta_fast, ctx->beta_slow
        );
    }

    if (ctx->cache_seq_len >= seq_len && !ctx->dynamic) return;

    free(ctx->cos_cache);
    free(ctx->sin_cache);

    int half = ctx->dim / 2;
    ctx->cos_cache = alloc_f(seq_len * half);
    ctx->sin_cache = alloc_f(seq_len * half);
    ctx->cache_seq_len = seq_len;

    for (int pos = 0; pos < seq_len; pos++) {
        for (int i = 0; i < half; i++) {
            float angle = pos * ctx->inv_freq[i];
            ctx->cos_cache[pos * half + i] = cosf(angle);
            ctx->sin_cache[pos * half + i] = sinf(angle);
        }
    }
}

const float* yarn_rope_get_cos(const YarnRopeContext* ctx) {
    return ctx->cos_cache;
}

const float* yarn_rope_get_sin(const YarnRopeContext* ctx) {
    return ctx->sin_cache;
}

int yarn_rope_get_cache_seq_len(const YarnRopeContext* ctx) {
    return ctx->cache_seq_len;
}

float yarn_rope_get_attention_scaling(const YarnRopeContext* ctx) {
    return ctx->attention_scaling;
}

/* ---------- cos/sin 繰り返し展開 ---------- */

void yarn_repeat_cos_sin(
    float* cos_out,
    float* sin_out,
    const float* cos_in,
    const float* sin_in,
    int seq_len,
    int head_dim
) {
    int half = head_dim / 2;
    for (int pos = 0; pos < seq_len; pos++) {
        for (int i = 0; i < half; i++) {
            float c = cos_in[pos * half + i];
            float s = sin_in[pos * half + i];
            cos_out[pos * head_dim + i] = c;
            cos_out[pos * head_dim + i + half] = c;
            sin_out[pos * head_dim + i] = s;
            sin_out[pos * head_dim + i + half] = s;
        }
    }
}

/* ---------- 回転適用 ---------- */

void yarn_apply_rotary_pos_emb(
    float* q_embed,
    float* k_embed,
    const float* q,
    const float* k,
    const float* cos,
    const float* sin,
    int batch,
    int heads,
    int seq_len,
    int head_dim
) {
    int half = head_dim / 2;
    size_t batch_stride = (size_t)heads * seq_len * head_dim;
    size_t head_stride = (size_t)seq_len * head_dim;
    size_t seq_stride = (size_t)head_dim;

    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                size_t base_idx = b * batch_stride + h * head_stride + s * seq_stride;
                size_t cos_sin_idx = s * head_dim;
                for (int i = 0; i < half; i++) {
                    float q1 = q[base_idx + i];
                    float q2 = q[base_idx + i + half];
                    float k1 = k[base_idx + i];
                    float k2 = k[base_idx + i + half];
                    float c = cos[cos_sin_idx + i];
                    float s_val = sin[cos_sin_idx + i];

                    // [x1, x2] rotated: [x1*c - x2*s, x1*s + x2*c]
                    // rotate_half: [-x2, x1] then (q * cos) + (rotate_half(q) * sin)
                    // = [q1*c - q2*s, q1*s + q2*c]
                    q_embed[base_idx + i] = q1 * c - q2 * s_val;
                    q_embed[base_idx + i + half] = q1 * s_val + q2 * c;
                    k_embed[base_idx + i] = k1 * c - k2 * s_val;
                    k_embed[base_idx + i + half] = k1 * s_val + k2 * c;
                }
            }
        }
    }
}
