/**
 * yarn_eval.c
 * 
 * YaRN 評価フレームワークのC言語実装。
 * Perplexity 評価と Passkey 検索を提供します。
 */

#include "yarn_eval.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

/* ---------- Perplexity ---------- */

PerplexityResult perplexity_eval(
    const ModelContext* model,
    const int* tokens,
    int length,
    int L
) {
    PerplexityResult res = {0};
    res.length = length;

    float* logits = (float*)malloc((size_t)length * model->vocab_size * sizeof(float));
    assert(logits != NULL);

    int ret = model->forward(tokens, logits, 1, length, model->vocab_size, model->user_data);
    if (ret != 0) {
        free(logits);
        return res;
    }

    double sum_nll = 0.0;
    double sum_nll_beyond = 0.0;
    int beyond_count = 0;

    for (int t = 0; t < length - 1; t++) {
        int target = tokens[t + 1];
        float logit_target = logits[(size_t)t * model->vocab_size + target];

        // log-sum-exp for numerical stability
        float max_logit = logits[(size_t)t * model->vocab_size];
        for (int v = 1; v < model->vocab_size; v++) {
            float val = logits[(size_t)t * model->vocab_size + v];
            if (val > max_logit) max_logit = val;
        }

        double exp_sum = 0.0;
        for (int v = 0; v < model->vocab_size; v++) {
            exp_sum += exp((double)(logits[(size_t)t * model->vocab_size + v] - max_logit));
        }

        float log_prob = logit_target - max_logit - (float)log(exp_sum);
        float nll = -log_prob;
        sum_nll += nll;

        if (t >= L - 1) {
            sum_nll_beyond += nll;
            beyond_count++;
        }
    }

    res.mean_nll = (float)(sum_nll / (length - 1));
    res.ppl_all = expf(res.mean_nll);

    if (beyond_count > 0) {
        res.mean_nll_beyond = (float)(sum_nll_beyond / beyond_count);
        res.ppl_beyond_L = expf(res.mean_nll_beyond);
    } else {
        res.mean_nll_beyond = NAN;
        res.ppl_beyond_L = NAN;
    }

    res.valid = 1;
    free(logits);
    return res;
}

/* ---------- Wilson Score Interval ---------- */

void wilson_score_interval(int k, int n, float* out_lower, float* out_upper) {
    float z = 1.96f;
    float p = (float)k / n;
    float den = 1.0f + z * z / n;
    float mid = (p + z * z / (2.0f * n)) / den;
    float half = z * sqrtf(p * (1.0f - p) / n + z * z / (4.0f * n * n)) / den;
    *out_lower = mid - half;
    *out_upper = mid + half;
}

/* ---------- Passkey ---------- */

static const char* FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ";

static int build_passkey_sample(
    int n_tokens,
    float depth,
    int key,
    const int* filler_ids,
    int filler_len,
    int** out_prompt,
    int** out_answer,
    int* out_prompt_len,
    int* out_answer_len,
    int vocab_size
) {
    // Simplified: we construct a token sequence where the passkey is embedded
    // In a real implementation, this would use a tokenizer
    // Here we use a simplified approach with filler tokens + key tokens

    int filler_reps = (n_tokens - 10) / filler_len;
    if (filler_reps < 0) filler_reps = 0;

    int before = (int)(filler_reps * depth);
    int after = filler_reps - before;

    int prompt_len = before * filler_len + 5;  // "The pass key is "
    int answer_len = 6;  // 5-digit key + space

    int* prompt = (int*)malloc(prompt_len * sizeof(int));
    int* answer = (int*)malloc(answer_len * sizeof(int));
    if (!prompt || !answer) {
        free(prompt); free(answer);
        return -1;
    }

    int pos = 0;
    for (int i = 0; i < before; i++) {
        for (int j = 0; j < filler_len && pos < prompt_len; j++) {
            prompt[pos++] = filler_ids[j];
        }
    }
    // "The pass key is "
    for (int i = 0; i < 5 && pos < prompt_len; i++) {
        prompt[pos++] = (i + 10) % vocab_size;
    }

    // Key as tokens (simplified: each digit as a token)
    int key_digits[5];
    int tmp = key;
    for (int i = 4; i >= 0; i--) {
        key_digits[i] = tmp % 10;
        tmp /= 10;
    }

    for (int i = 0; i < 5; i++) {
        answer[i] = key_digits[i] % vocab_size;
    }
    answer[5] = 0;  // EOS

    *out_prompt = prompt;
    *out_answer = answer;
    *out_prompt_len = prompt_len;
    *out_answer_len = answer_len;
    return 0;
}

static int score_passkey(
    const ModelContext* model,
    const int* prompt,
    int prompt_len,
    const int* answer,
    int answer_len,
    int* out_correct,
    float* out_nll
) {
    int total_len = prompt_len + answer_len;
    int* full = (int*)malloc(total_len * sizeof(int));
    memcpy(full, prompt, prompt_len * sizeof(int));
    memcpy(full + prompt_len, answer, answer_len * sizeof(int));

    float* logits = (float*)malloc((size_t)total_len * model->vocab_size * sizeof(float));
    int ret = model->forward(full, logits, 1, total_len, model->vocab_size, model->user_data);
    free(full);
    if (ret != 0) {
        free(logits);
        return -1;
    }

    int correct = 1;
    double sum_nll = 0.0;

    for (int t = 0; t < answer_len; t++) {
        int pos = prompt_len + t - 1;
        if (pos < 0) pos = 0;

        int target = answer[t];
        float logit_target = logits[(size_t)pos * model->vocab_size + target];

        // Check if argmax matches
        int argmax = 0;
        float max_val = logits[(size_t)pos * model->vocab_size];
        for (int v = 1; v < model->vocab_size; v++) {
            float val = logits[(size_t)pos * model->vocab_size + v];
            if (val > max_val) {
                max_val = val;
                argmax = v;
            }
        }
        if (argmax != target) correct = 0;

        // NLL
        float max_logit = logits[(size_t)pos * model->vocab_size];
        for (int v = 1; v < model->vocab_size; v++) {
            float val = logits[(size_t)pos * model->vocab_size + v];
            if (val > max_logit) max_logit = val;
        }
        double exp_sum = 0.0;
        for (int v = 0; v < model->vocab_size; v++) {
            exp_sum += exp((double)(logits[(size_t)pos * model->vocab_size + v] - max_logit));
        }
        float log_prob = logit_target - max_logit - (float)log(exp_sum);
        sum_nll += -log_prob;
    }

    *out_correct = correct;
    *out_nll = (float)(sum_nll / answer_len);
    free(logits);
    return 0;
}

PasskeyResult* passkey_eval(
    const ModelContext* model,
    const YarnRopeContext* rope,
    const int* lengths,
    int num_lengths,
    const float* depths,
    int num_depths,
    int trials,
    unsigned int seed
) {
    PasskeyResult* results = (PasskeyResult*)calloc(num_lengths, sizeof(PasskeyResult));
    assert(results != NULL);

    // Simplified filler token IDs (would come from tokenizer in real impl)
    int filler_ids[20];
    int filler_len = 20;
    for (int i = 0; i < filler_len; i++) filler_ids[i] = i % model->vocab_size;

    srand(seed);

    for (int li = 0; li < num_lengths; li++) {
        int n = lengths[li];
        int total_correct = 0;
        double total_nll = 0.0;
        int total_count = num_depths * trials;

        for (int di = 0; di < num_depths; di++) {
            for (int ti = 0; ti < trials; ti++) {
                int key = 10000 + (rand() % 90000);
                int* prompt = NULL;
                int* answer = NULL;
                int prompt_len = 0, answer_len = 0;

                if (build_passkey_sample(n, depths[di], key, filler_ids, filler_len,
                                         &prompt, &answer, &prompt_len, &answer_len,
                                         model->vocab_size) != 0) {
                    continue;
                }

                int correct = 0;
                float nll = 0.0f;
                if (score_passkey(model, prompt, prompt_len, answer, answer_len,
                                  &correct, &nll) == 0) {
                    total_correct += correct;
                    total_nll += nll;
                }

                free(prompt);
                free(answer);
            }
        }

        results[li].accuracy = (float)total_correct / total_count;
        results[li].key_nll = (float)(total_nll / total_count);
        results[li].correct_count = total_correct;
        results[li].total_count = total_count;
        wilson_score_interval(total_correct, total_count,
                              &results[li].ci_lower, &results[li].ci_upper);
    }

    return results;
}

/* ---------- 表示 ---------- */

void perplexity_result_print(const PerplexityResult* r, const char* method_name) {
    printf("=== %s ===\n", method_name);
    printf("  長さ: %d\n", r->length);
    if (r->valid) {
        printf("  PPL (全体): %.4f\n", r->ppl_all);
        if (!isnan(r->ppl_beyond_L)) {
            printf("  PPL (L超過): %.4f\n", r->ppl_beyond_L);
        } else {
            printf("  PPL (L超過): N/A\n");
        }
    } else {
        printf("  評価失敗\n");
    }
}

void passkey_result_print(const PasskeyResult* results, const int* lengths, int num_lengths) {
    printf("=== Passkey 検索結果 ===\n");
    for (int i = 0; i < num_lengths; i++) {
        printf("  長さ %d: 正解率 %.3f (%d/%d), key_nll=%.4f, 95%%CI=[%.3f, %.3f]\n",
               lengths[i],
               results[i].accuracy,
               results[i].correct_count,
               results[i].total_count,
               results[i].key_nll,
               results[i].ci_lower,
               results[i].ci_upper);
    }
}

/* ---------- ダミーモデル ---------- */

typedef struct {
    unsigned int seed;
} DummyModelData;

int dummy_model_forward(
    const int* input_ids,
    float* logits,
    int batch,
    int seq_len,
    int vocab_size,
    void* user_data
) {
    DummyModelData* data = (DummyModelData*)user_data;
    unsigned int s = data->seed;
    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq_len; t++) {
            for (int v = 0; v < vocab_size; v++) {
                s = s * 1103515245 + 12345;
                float r = (float)(s & 0x7fff) / 32768.0f;
                logits[((size_t)b * seq_len + t) * vocab_size + v] = r * 2.0f - 1.0f;
            }
        }
    }
    data->seed = s;
    return 0;
}
