/**
 * yarn_eval.h
 * 
 * YaRN 評価フレームワークのC言語版。
 * 元の Python ノートブックと等価な評価ロジックを提供します。
 * 
 * モデル推論部分は抽象化されており、任意の推論エンジン（llama.cpp 等）と
 * 統合可能です。
 */

#ifndef YARN_EVAL_H
#define YARN_EVAL_H

#include "yarn_rope.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------- モデル抽象化インターフェース ---------- */

/**
 * モデル推論コールバックの型。
 * 
 * input_ids: [batch][seq_len] のトークンID配列（int32）
 * logits: 出力先。[batch][seq_len][vocab_size] の対数確率を書き込む
 * 
 * 戻り値: 0=成功、非0=失敗
 */
typedef int (*ModelForwardFunc)(
    const int* input_ids,
    float* logits,
    int batch,
    int seq_len,
    int vocab_size,
    void* user_data
);

/* 評価用モデルコンテキスト */
typedef struct {
    ModelForwardFunc forward;
    void* user_data;
    int vocab_size;
    int head_dim;
    int num_heads;
    int max_position_embeddings;  // 学習時の元コンテキスト長 L
} ModelContext;

/* ---------- Perplexity 評価 ---------- */

typedef struct {
    float ppl_all;           // 全文の perplexity
    float ppl_beyond_L;      // L を超えた位置のみの perplexity（L超過時のみ有効）
    float mean_nll;          // 平均負の対数尤度
    float mean_nll_beyond; // L超過部分の平均NLL
    int length;              // 評価したシーケンス長
    int valid;               // 結果が有効か
} PerplexityResult;

/**
 * 単一チャンクの perplexity を計算。
 * 
 * tokens: [length] のトークンID配列（bosを含む場合は先頭がbos）
 * length: トークン数
 * L: 学習時の元コンテキスト長。ppl_beyond_L の境界
 */
PerplexityResult perplexity_eval(
    const ModelContext* model,
    const int* tokens,
    int length,
    int L
);

/* ---------- Passkey 検索 ---------- */

typedef struct {
    float accuracy;          // 正解率 (0.0 ~ 1.0)
    float key_nll;           // 正解トークンの平均負の対数尤度（低いほど良い）
    int correct_count;       // 正解数
    int total_count;         // 総試行数
    float ci_lower;          // 95% 信頼区間下限
    float ci_upper;          // 95% 信頼区間上限
} PasskeyResult;

/**
 * Passkey 検索評価を実行。
 * 
 * lengths: 評価するシーケンス長の配列
 * num_lengths: lengths の要素数
 * depths: 埋め込み位置（0.0~1.0）の配列
 * num_depths: depths の要素数
 * trials: 各条件の試行回数
 * seed: 乱数シード
 * 
 * 結果配列は呼び出し側で解放すること。
 */
PasskeyResult* passkey_eval(
    const ModelContext* model,
    const YarnRopeContext* rope,
    const int* lengths,
    int num_lengths,
    const float* depths,
    int num_depths,
    int trials,
    unsigned int seed
);

/* ---------- ユーティリティ ---------- */

/** Wilson スコアの 95% 信頼区間を計算 */
void wilson_score_interval(int k, int n, float* out_lower, float* out_upper);

/** 結果の表示 */
void perplexity_result_print(const PerplexityResult* r, const char* method_name);
void passkey_result_print(const PasskeyResult* results, const int* lengths, int num_lengths);

/* ---------- ダミーモデル（動作確認用） ---------- */

/**
 * 動作確認用のダミーモデル。
 * ランダムなロジットを生成します（実際の評価には使用不可）。
 */
int dummy_model_forward(
    const int* input_ids,
    float* logits,
    int batch,
    int seq_len,
    int vocab_size,
    void* user_data
);

#ifdef __cplusplus
}
#endif

#endif /* YARN_EVAL_H */
