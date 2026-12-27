/**
 * yarn_rope.h
 * 
 * YaRN (Yet another RoPE extension) の純粋C実装。
 * 元の Python/PyTorch コードと数学的に等価な動作を行います。
 * 
 * 対応機能:
 *   - 通常RoPE inv_freq 計算
 *   - NTK-by-parts による inv_freq 補間
 *   - attention temperature scaling (mscale)
 *   - Dynamic YaRN (入力長に応じた自動 scale 決定)
 *   - cos/sin キャッシュ生成
 *   - q/k への回転適用
 */

#ifndef YARN_ROPE_H
#define YARN_ROPE_H

#include <stdlib.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* YaRN RoPE コンテキスト */
typedef struct {
    int dim;                          // head_dim (必ず偶数)
    float base;                       // RoPE base (通常 10000.0)
    float scale;                      // 静的拡張倍率 s
    int original_max_position_embeddings; // 学習時の元コンテキスト長 L
    float beta_fast;                  // 高周波閾値 (通常 32.0)
    float beta_slow;                  // 低周波閾値 (通常 1.0)
    int dynamic;                      // 0: Static, 1: Dynamic

    float attention_scaling;          // 温度補正係数 m
    float mscale_param;               // mscale の係数 (通常 1.0)

    // 内部バッファ
    float* inv_freq;                  // [dim/2]
    float* cos_cache;                 // [cache_seq_len * (dim/2)]
    float* sin_cache;                 // [cache_seq_len * (dim/2)]
    int cache_seq_len;                // 現在キャッシュされている長さ
} YarnRopeContext;

/* ライフサイクル */
YarnRopeContext* yarn_rope_create(
    int dim,
    float base,
    float scale,
    int original_max_position_embeddings,
    float beta_fast,
    float beta_slow,
    int dynamic,
    float mscale_param
);
void yarn_rope_free(YarnRopeContext* ctx);

/* キャッシュ更新・取得 */
void yarn_rope_build_cache(YarnRopeContext* ctx, int seq_len);
const float* yarn_rope_get_cos(const YarnRopeContext* ctx);
const float* yarn_rope_get_sin(const YarnRopeContext* ctx);
int yarn_rope_get_cache_seq_len(const YarnRopeContext* ctx);

/* attention scaling 係数取得 */
float yarn_rope_get_attention_scaling(const YarnRopeContext* ctx);

/* q/k への回転適用
 * 
 * q, k: [batch][heads][seq_len][head_dim]
 * cos, sin: [seq_len * head_dim] (head_dim/2 が2倍に繰り返されている)
 * 
 * 注: cos/sin は yarn_repeat_cos_sin() で head_dim 長に展開して渡すこと。
 */
void yarn_apply_rotary_pos_emb(
    float* q_embed,                   // 出力 [batch][heads][seq_len][head_dim]
    float* k_embed,                   // 出力 [batch][heads][seq_len][head_dim]
    const float* q,                   // 入力 [batch][heads][seq_len][head_dim]
    const float* k,                   // 入力 [batch][heads][seq_len][head_dim]
    const float* cos,                 // [seq_len * head_dim] (繰り返し済み)
    const float* sin,                 // [seq_len * head_dim] (繰り返し済み)
    int batch,
    int heads,
    int seq_len,
    int head_dim
);

/* ユーティリティ: cos/sin キャッシュを head_dim 長に繰り返し展開 */
void yarn_repeat_cos_sin(
    float* cos_out,                   // [seq_len * head_dim]
    float* sin_out,                   // [seq_len * head_dim]
    const float* cos_in,              // [seq_len * (head_dim/2)]
    const float* sin_in,              // [seq_len * (head_dim/2)]
    int seq_len,
    int head_dim
);

/* ユーティリティ: mscale 計算 */
float yarn_get_mscale(float scale, float mscale_param);

/* ユーティリティ: inv_freq 計算 (デバッグ用) */
void yarn_compute_inv_freq(float* out, int dim, float base);
void yarn_compute_yarn_inv_freq(
    float* out,
    int dim,
    float base,
    float scale,
    int original_max_position_embeddings,
    float beta_fast,
    float beta_slow
);

#ifdef __cplusplus
}
#endif

#endif /* YARN_ROPE_H */
