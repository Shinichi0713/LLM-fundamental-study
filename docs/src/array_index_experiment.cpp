// array_index_experiment.cpp
// a[i] == i[a] の実験コード (C++)
// 配列添字アクセス a[i] は *(a + i) と等価であり、
// 加法の可換性より *(i + a) == i[a] も成立する。
//
// ビルド: g++ -o array_index_experiment array_index_experiment.cpp
// 実行: ./array_index_experiment

#include <iostream>
#include <cstdio>

int main() {
    int a[5] = {10, 20, 30, 40, 50};

    std::cout << "=== 配列添字とポインタ演算の等価性実験 ===" << std::endl;
    std::cout << std::endl;

    std::cout << "配列 a[5] = {10, 20, 30, 40, 50}" << std::endl;
    std::cout << std::endl;

    // a[i] と i[a] の比較
    for (int i = 0; i < 5; i++) {
        std::cout << "i=" << i << ": "
                  << "a[" << i << "]=" << a[i]
                  << ", " << i << "[a]=" << i[a]
                  << " -> " << (a[i] == i[a] ? "一致" : "不一致")
                  << std::endl;
    }

    std::cout << std::endl;
    std::cout << "=== ポインタ演算の分解 ===" << std::endl;
    std::cout << std::endl;

    // *(a + i) と *(i + a) の比較
    for (int i = 0; i < 5; i++) {
        std::cout << "i=" << i << ": "
                  << "*(a+" << i << ")=" << *(a + i)
                  << ", *(" << i << "+a)=" << *(i + a)
                  << " -> " << (*(a + i) == *(i + a) ? "一致" : "不一致")
                  << std::endl;
    }

    std::cout << std::endl;
    std::cout << "=== 極端な例 ===" << std::endl;
    std::cout << std::endl;

    // 3[a] の確認
    std::cout << "3[a] = " << 3[a] << std::endl;
    // 4[a] の確認
    std::cout << "4[a] = " << 4[a] << std::endl;

    std::cout << std::endl;
    std::cout << "=== 結論 ===" << std::endl;
    std::cout << "a[i] は *(a + i) の糖衣構文であり、" << std::endl;
    std::cout << "加法は可換なので *(a + i) == *(i + a) == i[a] が成立する。" << std::endl;

    return 0;
}
