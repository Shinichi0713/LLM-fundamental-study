/**
 * main.c
 * 
 * YaRN と RoPE の比較評価（C言語版）
 * 
 * 元の Python ノートブックと数学的に等価な動作を行います。
 * コンパイル方法:
 *   gcc -O2 -lm -o yarn_eval main.c yarn_rope.c yarn_eval.c
 * 実行方法:
 *   ./yarn_eval
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <assert.h>
#include "yarn_rope.h"
#include "yarn_eval.h"

/* ============================================================
 * 1. 実験パラメータ
 * ============================================================ */

#define DIM 128
#define BASE 10000.0f
#define L 2048
#define STATIC_SCALE 4.0f
#define BATCH 1
#define HEADS 8
#define SEED 0

/* 評価するシーケンス長 */
static const int LENGTHS[] = {L, 2 * L, 4 * L};
static const int NUM_LENGTHS = sizeof(LENGTHS) / sizeof(LENGTHS[0]);

/* Passkey 用 */
static const float DEPTHS[] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
static const int NUM_DEPTHS = sizeof(DEPTHS) / sizeof(DEPTHS[0]);
#define TRIALS 10

/* ============================================================
 * 2. ダミーモデル（動作確認用）
 *    実際の評価では llama.cpp 等の推論エンジンと連携してください
 * ============================================================ */

typedef struct {
    unsigned int seed;
    YarnRopeContext* rope;
    float attention_power;  /* 0=PI/NTK, 1=YaRN(as-is), 2=YaRN(paper) */
} MyModelData;

/**
 * ダミーフォワード: ランダムロジットを生成
 * 実際にはここで llama.cpp 等の推論を呼び出します。
 */
static int my_model_forward(
    const int* input_ids,
    float* logits,
    int batch,
    int seq_len,
    int vocab_size,
    void* user_data
) {
    MyModelData* data = (MyModelData*)user_data;
    unsigned int s = data->seed;

    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq_len; t++) {
            for (int v = 0; v < vocab_size; v++) {
                s = s * 1103515245u + 12345u;
                float r = (float)(s & 0x7fffu) / 32768.0f;
                logits[((size_t)b * seq_len + t) * vocab_size + v] = r * 2.0f - 1.0f;
            }
        }
    }
    data->seed = s;
    return 0;
}

/* ============================================================
 * 3. 手法のセットアップ
 * ============================================================ */

typedef struct {
    const char* name;
    float scale;
    int kind;        /* 0=RoPE/NTK, 1=PI, 2=YaRN(as-is), 3=YaRN(paper), 4=Dynamic */
    float power;     /* attention scaling power */
    int dynamic;
} MethodConfig;

static const MethodConfig METHODS[] = {
    {"RoPE",         1.0f, 0, 0.0f, 0},
    {"PI",           STATIC_SCALE, 1, 0.0f, 0},
    {"NTK-by-parts", STATIC_SCALE, 0, 0.0f, 0},
    {"YaRN (as-is)", STATIC_SCALE, 0, 1.0f, 0},
    {"YaRN (paper)", STATIC_SCALE, 0, 2.0f, 0},
    {"Dynamic YaRN", 1.0f, 0, 2.0f, 1},
};
static const int NUM_METHODS = sizeof(METHODS) / sizeof(METHODS[0]);

/* ============================================================
 * 4. inv_freq 可視化（Python版の周波数確認グラフに相当）
 * ============================================================ */

static void print_inv_freq_comparison(void) {
    int half = DIM / 2;
    float* rope_freq = (float*)malloc(half * sizeof(float));
    float* pi_freq = (float*)malloc(half * sizeof(float));
    float* yarn_freq = (float*)malloc(half * sizeof(float));

    yarn_compute_inv_freq(rope_freq, DIM, BASE);
    for (int i = 0; i < half; i++) pi_freq[i] = rope_freq[i] / STATIC_SCALE;
    yarn_compute_yarn_inv_freq(yarn_freq, DIM, BASE, STATIC_SCALE, L, 32.0f, 1.0f);

    printf("\n=== inv_freq 比較（先頭10次元） ===\n");
    printf("%4s %12s %12s %12s\n", "dim", "RoPE", "PI", "NTK/YaRN");
    for (int i = 0; i < (half < 10 ? half : 10); i++) {
        printf("%4d %12.6f %12.6f %12.6f\n", i,
               rope_freq[i], pi_freq[i], yarn_freq[i]);
    }

    free(rope_freq);
    free(pi_freq);
    free(yarn_freq);
}

/* ============================================================
 * 5. Perplexity 評価
 * ============================================================ */

static void run_perplexity_eval(void) {
    printf("\n========================================\n");
    printf("Perplexity 評価\n");
    printf("========================================\n");

    /* ダミートークン列を生成（実際には Project Gutenberg 等のテキストを使用） */
    int* tokens = (int*)malloc(LENGTHS[NUM_LENGTHS - 1] * sizeof(int));
    for (int i = 0; i < LENGTHS[NUM_LENGTHS - 1]; i++) {
        tokens[i] = (i * 7 + 13) % 32000;  /* ダミー語彙ID */
    }

    for (int mi = 0; mi < NUM_METHODS; mi++) {
        const MethodConfig* mc = &METHODS[mi];
        printf("\n--- %s ---\n", mc->name);

        YarnRopeContext* rope = yarn_rope_create(
            DIM, BASE, mc->scale, L, 32.0f, 1.0f, mc->dynamic, 1.0f
        );

        if (mc->kind == 1) { /* PI */
            float* base_freq = (float*)malloc((DIM / 2) * sizeof(float));
            yarn_compute_inv_freq(base_freq, DIM, BASE);
            for (int i = 0; i < DIM / 2; i++) {
                rope->inv_freq[i] = base_freq[i] / STATIC_SCALE;
            }
            free(base_freq);
        }

        MyModelData model_data = {SEED, rope, mc->power};
        ModelContext model = {
            my_model_forward,
            &model_data,
            32000,  /* vocab_size */
            DIM,
            HEADS,
            L
        };

        for (int li = 0; li < NUM_LENGTHS; li++) {
            int n = LENGTHS[li];
            yarn_rope_build_cache(rope, n);

            PerplexityResult res = perplexity_eval(&model, tokens, n, L);
            perplexity_result_print(&res, mc->name);
        }

        yarn_rope_free(rope);
    }

    free(tokens);
}

/* ============================================================
 * 6. Passkey 検索
 * ============================================================ */

static void run_passkey_eval(void) {
    printf("\n========================================\n");
    printf("Passkey 検索\n");
    printf("========================================\n");

    for (int mi = 0; mi < NUM_METHODS; mi++) {
        const MethodConfig* mc = &METHODS[mi];
        printf("\n--- %s ---\n", mc->name);

        YarnRopeContext* rope = yarn_rope_create(
            DIM, BASE, mc->scale, L, 32.0f, 1.0f, mc->dynamic, 1.0f
        );

        if (mc->kind == 1) { /* PI */
            float* base_freq = (float*)malloc((DIM / 2) * sizeof(float));
            yarn_compute_inv_freq(base_freq, DIM, BASE);
            for (int i = 0; i < DIM / 2; i++) {
                rope->inv_freq[i] = base_freq[i] / STATIC_SCALE;
            }
            free(base_freq);
        }

        MyModelData model_data = {SEED, rope, mc->power};
        ModelContext model = {
            my_model_forward,
            &model_data,
            32000,
            DIM,
            HEADS,
            L
        };

        /* 評価する長さ（L/2, L, 2L, 4L） */
        int pk_lengths[] = {L / 2, L, 2 * L, 4 * L};
        int num_pk_lengths = sizeof(pk_lengths) / sizeof(pk_lengths[0]);

        PasskeyResult* results = passkey_eval(
            &model, rope,
            pk_lengths, num_pk_lengths,
            DEPTHS, NUM_DEPTHS,
            TRIALS, SEED
        );

        passkey_result_print(results, pk_lengths, num_pk_lengths);
        free(results);
        yarn_rope_free(rope);
    }
}

/* ============================================================
 * 7. 健全性チェック（RoPE アダプタが元と一致することを確認）
 * ============================================================ */

static void sanity_check(void) {
    printf("\n========================================\n");
    printf("健全性チェック\n");
    printf("========================================\n");

    YarnRopeContext* rope = yarn_rope_create(
        DIM, BASE, 1.0f, L, 32.0f, 1.0f, 0, 1.0f
    );

    /* s=1 の YaRN は通常 RoPE と数学的に等価 */
    float* base_freq = (float*)malloc((DIM / 2) * sizeof(float));
    yarn_compute_inv_freq(base_freq, DIM, BASE);

    float max_diff = 0.0f;
    for (int i = 0; i < DIM / 2; i++) {
        float diff = fabsf(rope->inv_freq[i] - base_freq[i]);
        if (diff > max_diff) max_diff = diff;
    }

    printf("s=1 の inv_freq と通常 RoPE の最大差: %e\n", max_diff);
    if (max_diff < 1e-5f) {
        printf("OK: s=1 は通常 RoPE と一致\n");
    } else {
        printf("WARNING: 差が大きいです\n");
    }

    free(base_freq);
    yarn_rope_free(rope);
}

/* ============================================================
 * 8. メイン
 * ============================================================ */

int main(void) {
    printf("========================================\n");
    printf("YaRN vs RoPE 評価（C言語版）\n");
    printf("========================================\n");
    printf("モデル: TinyLlama-1.1B-Chat-v1.0（相当）\n");
    printf("学習長 L = %d, head_dim = %d, base = %.1f\n", L, DIM, BASE);
    printf("静的倍率 s = %.1f (2048 -> 8192)\n", STATIC_SCALE);
    printf("手法数: %d\n", NUM_METHODS);

    sanity_check();
    print_inv_freq_comparison();
    run_perplexity_eval();
    run_passkey_eval();

    printf("\n========================================\n");
    printf("評価完了\n");
    printf("========================================\n");
    printf("\n注意:\n");
    printf("- このコードはダミーモデルを使用しています。\n");
    printf("- 実際の評価では llama.cpp 等の推論エンジンと連携してください。\n");
    printf("- ModelContext.forward に実際のモデルの推論関数を設定します。\n");

    return 0;
}
