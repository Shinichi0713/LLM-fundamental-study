
/*
 * RLVR Format Reward Verifier - C Implementation
 * 
 * This program implements two verifiers for RLVR format rewards:
 * 1. Math answer format verifier: checks if answer is wrapped in \boxed{}
 * 2. Code generation verifier: compiles and runs generated C code against test cases
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <regex.h>
#include <ctype.h>
#include <unistd.h>
#include <sys/wait.h>

/* ============================================================
 * PART 1: Math Answer Format Verifier
 * ============================================================ */

#define REWARD_FORMAT_CORRECT 1.0
#define REWARD_FORMAT_INCORRECT 0.0
#define MAX_ANSWER_LEN 1024

/*
 * Extract content from \boxed{...} wrapper.
 * Returns 1 if found, 0 otherwise.
 * extracted buffer must be at least max_len bytes.
 */
int extract_boxed_content(const char *response, char *extracted, size_t max_len) {
    const char *start_tag = "\\boxed{";
    const char *ptr = strstr(response, start_tag);
    if (!ptr) {
        return 0;
    }
    ptr += strlen(start_tag);

    /* Find matching closing brace, accounting for nesting */
    int brace_count = 1;
    size_t i = 0;
    while (*ptr && brace_count > 0 && i < max_len - 1) {
        if (*ptr == '{') brace_count++;
        else if (*ptr == '}') brace_count--;

        if (brace_count > 0) {
            extracted[i++] = *ptr;
        }
        ptr++;
    }
    extracted[i] = '\0';
    return i > 0 ? 1 : 0;
}

/*
 * Verify if a string represents a valid mathematical expression.
 * Basic check: contains only digits, operators, decimal points, 
 * and common math symbols.
 */
int is_valid_math_expression(const char *expr) {
    if (!expr || strlen(expr) == 0) return 0;

    const char *valid_chars = "0123456789+-*/=().^\\frac{} \\sqrt[]{} \\pi \\infty";
    /* More permissive: allow alphanumeric and common math symbols */
    for (size_t i = 0; i < strlen(expr); i++) {
        char c = expr[i];
        if (isalnum(c) || strchr("+-*/=().^\\[]{} ", c)) {
            continue;
        }
        return 0;
    }
    return 1;
}

/*
 * Compute format reward for a math response.
 * Returns REWARD_FORMAT_CORRECT if \boxed{} is present and content is valid.
 */
double compute_math_format_reward(const char *response) {
    char extracted[MAX_ANSWER_LEN];

    printf("[Math Format Verifier] Checking response...\n");
    printf("  Response: %.80s...\n", response);

    if (!extract_boxed_content(response, extracted, MAX_ANSWER_LEN)) {
        printf("  [FAIL] No \\boxed{} wrapper found.\n");
        return REWARD_FORMAT_INCORRECT;
    }

    printf("  Extracted: \\boxed{%s}\n", extracted);

    if (!is_valid_math_expression(extracted)) {
        printf("  [FAIL] Content is not a valid mathematical expression.\n");
        return REWARD_FORMAT_INCORRECT;
    }

    printf("  [PASS] Format reward = %.1f\n", REWARD_FORMAT_CORRECT);
    return REWARD_FORMAT_CORRECT;
}

/* ============================================================
 * PART 2: Code Generation Verifier
 * ============================================================ */

#define TEMP_CODE_FILE "/tmp/generated_code.c"
#define TEMP_BIN_FILE "/tmp/generated_code"
#define MAX_OUTPUT_LEN 4096

typedef struct {
    char input[256];
    char expected_output[256];
} TestCase;

/*
 * Write generated code to a temporary file.
 */
int write_code_to_file(const char *code) {
    FILE *fp = fopen(TEMP_CODE_FILE, "w");
    if (!fp) {
        perror("fopen");
        return 0;
    }
    fprintf(fp, "%s", code);
    fclose(fp);
    return 1;
}

/*
 * Compile the generated C code.
 * Returns 1 on success, 0 on failure.
 */
int compile_generated_code(void) {
    pid_t pid = fork();
    if (pid == -1) {
        perror("fork");
        return 0;
    }

    if (pid == 0) {
        /* Child process: run compiler */
        /* Redirect stderr to /dev/null to suppress compiler warnings */
        freopen("/dev/null", "w", stderr);
        execlp("gcc", "gcc", "-Wall", "-Werror", TEMP_CODE_FILE, "-o", TEMP_BIN_FILE, NULL);
        _exit(1); /* exec failed */
    } else {
        /* Parent process: wait for compiler */
        int status;
        waitpid(pid, &status, 0);
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
}

/*
 * Run the compiled program with given input and capture output.
 * Returns 1 on success, 0 on failure.
 */
int run_with_input(const char *input, char *output, size_t max_len) {
    int pipe_in[2], pipe_out[2];
    if (pipe(pipe_in) == -1 || pipe(pipe_out) == -1) {
        perror("pipe");
        return 0;
    }

    pid_t pid = fork();
    if (pid == -1) {
        perror("fork");
        return 0;
    }

    if (pid == 0) {
        /* Child */
        close(pipe_in[1]);
        close(pipe_out[0]);
        dup2(pipe_in[0], STDIN_FILENO);
        dup2(pipe_out[1], STDOUT_FILENO);
        close(pipe_in[0]);
        close(pipe_out[1]);
        execl(TEMP_BIN_FILE, TEMP_BIN_FILE, NULL);
        _exit(1);
    } else {
        /* Parent */
        close(pipe_in[0]);
        close(pipe_out[1]);

        /* Send input */
        if (input && strlen(input) > 0) {
            write(pipe_in[1], input, strlen(input));
        }
        close(pipe_in[1]);

        /* Read output */
        size_t total = 0;
        ssize_t n;
        while ((n = read(pipe_out[0], output + total, max_len - total - 1)) > 0) {
            total += n;
        }
        output[total] = '\0';
        close(pipe_out[0]);

        int status;
        waitpid(pid, &status, 0);
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
}

/*
 * Trim trailing whitespace and newlines from a string.
 */
void trim_trailing(char *str) {
    size_t len = strlen(str);
    while (len > 0 && (str[len-1] == '\n' || str[len-1] == '\r' || str[len-1] == ' ')) {
        str[len-1] = '\0';
        len--;
    }
}

/*
 * Compute accuracy reward for generated code using test cases.
 * Returns ratio of passed tests (0.0 to 1.0).
 */
double compute_code_accuracy_reward(const char *generated_code, 
                                     TestCase *tests, 
                                     int num_tests) {
    printf("[Code Verifier] Checking generated code...\n");
    printf("  Code length: %zu bytes\n", strlen(generated_code));

    if (!write_code_to_file(generated_code)) {
        printf("  [FAIL] Could not write code to file.\n");
        return 0.0;
    }

    if (!compile_generated_code()) {
        printf("  [FAIL] Compilation failed.\n");
        return 0.0;
    }
    printf("  [PASS] Compilation successful.\n");

    int passed = 0;
    char output[MAX_OUTPUT_LEN];

    for (int i = 0; i < num_tests; i++) {
        memset(output, 0, MAX_OUTPUT_LEN);
        int success = run_with_input(tests[i].input, output, MAX_OUTPUT_LEN);
        trim_trailing(output);

        if (success && strcmp(output, tests[i].expected_output) == 0) {
            printf("  Test %d: PASS (output=\"%s\")\n", i+1, output);
            passed++;
        } else {
            printf("  Test %d: FAIL (expected=\"%s\", got=\"%s\")\n", 
                   i+1, tests[i].expected_output, output);
        }
    }

    double reward = (double)passed / num_tests;
    printf("  Accuracy reward = %.2f (%d/%d)\n", reward, passed, num_tests);
    return reward;
}

/* ============================================================
 * MAIN: Demonstration
 * ============================================================ */

int main(void) {
    printf("============================================================\n");
    printf("  RLVR Format & Accuracy Reward Verifier (C Implementation)\n");
    printf("============================================================\n\n");

    /* --- Demo 1: Math Format Reward --- */
    printf("------------------------------------------------------------\n");
    printf("DEMO 1: Math Answer Format Verification\n");
    printf("------------------------------------------------------------\n");

    const char *good_response = 
        "Let me solve this step by step.\n"
        "x = 5 + 3 = 8\n"
        "Therefore, the answer is \\boxed{8}.";

    const char *bad_response_no_box = 
        "The answer is 8.";

    const char *bad_response_empty_box = 
        "The answer is \\boxed{}.";

    compute_math_format_reward(good_response);
    printf("\n");
    compute_math_format_reward(bad_response_no_box);
    printf("\n");
    compute_math_format_reward(bad_response_empty_box);

    /* --- Demo 2: Code Generation Verification --- */
    printf("\n------------------------------------------------------------\n");
    printf("DEMO 2: Code Generation Accuracy Verification\n");
    printf("------------------------------------------------------------\n");

    /* Example: Generate a program that computes factorial */
    const char *factorial_code = 
        "#include <stdio.h>\n"
        "\n"
        "int main(void) {\n"
        "    int n, i;\n"
        "    unsigned long long fact = 1;\n"
        "    scanf(\"%d\", &n);\n"
        "    for (i = 1; i <= n; i++) {\n"
        "        fact *= i;\n"
        "    }\n"
        "    printf(\"%llu\\n\", fact);\n"
        "    return 0;\n"
        "}\n";

    TestCase factorial_tests[] = {
        {"5\n", "120"},
        {"3\n", "6"},
        {"1\n", "1"},
    };

    compute_code_accuracy_reward(factorial_code, factorial_tests, 3);

    /* --- Demo 3: Code with compilation error --- */
    printf("\n------------------------------------------------------------\n");
    printf("DEMO 3: Code with Compilation Error\n");
    printf("------------------------------------------------------------\n");

    const char *broken_code = 
        "#include <stdio.h>\n"
        "\n"
        "int main(void) {\n"
        "    int x = ;  /* syntax error */\n"
        "    printf(\"%d\\n\", x);\n"
        "    return 0;\n"
        "}\n";

    compute_code_accuracy_reward(broken_code, factorial_tests, 3);

    /* Cleanup */
    unlink(TEMP_CODE_FILE);
    unlink(TEMP_BIN_FILE);

    printf("\n============================================================\n");
    printf("  Verification complete.\n");
    printf("============================================================\n");

    return 0;
}
