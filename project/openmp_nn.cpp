#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <omp.h>

// ─── CONFIG ───────────────────────────────────────────────
const int INPUT_SIZE  = 784;
const int HIDDEN_SIZE = 128;
const int OUTPUT_SIZE = 10;
const int EPOCHS      = 10;
const int BATCH_SIZE  = 64;
const double LR       = 0.01;

// ─── MNIST LOADER ─────────────────────────────────────────
int reverse_int(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255; c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255; c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

std::vector<std::vector<double>> load_images(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "ERROR: Cannot open " << path << std::endl;
        exit(1);
    }
    int magic, n_images, rows, cols;
    file.read((char*)&magic,    4); magic    = reverse_int(magic);
    file.read((char*)&n_images, 4); n_images = reverse_int(n_images);
    file.read((char*)&rows,     4); rows     = reverse_int(rows);
    file.read((char*)&cols,     4); cols     = reverse_int(cols);

    std::vector<std::vector<double>> images(n_images, std::vector<double>(rows * cols));
    for (int i = 0; i < n_images; i++) {
        for (int j = 0; j < rows * cols; j++) {
            unsigned char pixel;
            file.read((char*)&pixel, 1);
            images[i][j] = pixel / 255.0;
        }
    }
    return images;
}

std::vector<int> load_labels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "ERROR: Cannot open " << path << std::endl;
        exit(1);
    }
    int magic, n_labels;
    file.read((char*)&magic,    4); magic    = reverse_int(magic);
    file.read((char*)&n_labels, 4); n_labels = reverse_int(n_labels);

    std::vector<int> labels(n_labels);
    for (int i = 0; i < n_labels; i++) {
        unsigned char label;
        file.read((char*)&label, 1);
        labels[i] = (int)label;
    }
    return labels;
}

// ─── AKTIVASI ─────────────────────────────────────────────
double relu(double x) { return x > 0 ? x : 0; }
double relu_deriv(double x) { return x > 0 ? 1.0 : 0.0; }

std::vector<double> softmax(const std::vector<double>& x) {
    double max_val = *std::max_element(x.begin(), x.end());
    std::vector<double> out(x.size());
    double sum = 0;
    for (int i = 0; i < (int)x.size(); i++) {
        out[i] = std::exp(x[i] - max_val);
        sum += out[i];
    }
    for (auto& v : out) v /= sum;
    return out;
}

// ─── NEURAL NETWORK ───────────────────────────────────────
struct NeuralNet {
    std::vector<std::vector<double>> W1; // [HIDDEN_SIZE][INPUT_SIZE]
    std::vector<double>              b1; // [HIDDEN_SIZE]
    std::vector<std::vector<double>> W2; // [OUTPUT_SIZE][HIDDEN_SIZE]
    std::vector<double>              b2; // [OUTPUT_SIZE]

    NeuralNet() {
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 0.1);

        W1.assign(HIDDEN_SIZE, std::vector<double>(INPUT_SIZE));
        b1.assign(HIDDEN_SIZE, 0.0);
        W2.assign(OUTPUT_SIZE, std::vector<double>(HIDDEN_SIZE));
        b2.assign(OUTPUT_SIZE, 0.0);

        for (auto& row : W1) for (auto& v : row) v = dist(rng);
        for (auto& row : W2) for (auto& v : row) v = dist(rng);
    }

    struct ForwardResult {
        std::vector<double> z1;
        std::vector<double> a1;
        std::vector<double> a2;
    };

    ForwardResult forward(const std::vector<double>& x) {
        ForwardResult r;
        r.z1.resize(HIDDEN_SIZE);
        r.a1.resize(HIDDEN_SIZE);

        for (int i = 0; i < HIDDEN_SIZE; i++) {
            double sum = b1[i];
            for (int j = 0; j < INPUT_SIZE; j++) sum += W1[i][j] * x[j];
            r.z1[i] = sum;
            r.a1[i] = relu(sum);
        }

        std::vector<double> z2(OUTPUT_SIZE);
        for (int i = 0; i < OUTPUT_SIZE; i++) {
            double sum = b2[i];
            for (int j = 0; j < HIDDEN_SIZE; j++) sum += W2[i][j] * r.a1[j];
            z2[i] = sum;
        }
        r.a2 = softmax(z2);
        return r;
    }

    // ─── OPENMP: Parallelisasi di level sample dalam batch ───
    double train_batch(const std::vector<std::vector<double>>& X_batch,
                       const std::vector<int>& Y_batch) {
        int batch = X_batch.size();

        // Gradient accumulators (per-thread, lalu di-reduce)
        std::vector<std::vector<double>> dW1(HIDDEN_SIZE, std::vector<double>(INPUT_SIZE, 0));
        std::vector<double>              db1(HIDDEN_SIZE, 0);
        std::vector<std::vector<double>> dW2(OUTPUT_SIZE, std::vector<double>(HIDDEN_SIZE, 0));
        std::vector<double>              db2(OUTPUT_SIZE, 0);
        double total_loss = 0;

        // Parallelisasi loop atas sample dalam batch
        // Setiap thread hitung gradient sample-nya masing-masing
        // lalu di-reduce (dijumlahkan) ke accumulator bersama
        #pragma omp parallel
        {
            // Local gradient per thread (hindari race condition)
            std::vector<std::vector<double>> local_dW1(HIDDEN_SIZE, std::vector<double>(INPUT_SIZE, 0));
            std::vector<double>              local_db1(HIDDEN_SIZE, 0);
            std::vector<std::vector<double>> local_dW2(OUTPUT_SIZE, std::vector<double>(HIDDEN_SIZE, 0));
            std::vector<double>              local_db2(OUTPUT_SIZE, 0);
            double local_loss = 0;

            #pragma omp for schedule(static)
            for (int s = 0; s < batch; s++) {
                auto r = forward(X_batch[s]);

                // Loss
                local_loss -= std::log(r.a2[Y_batch[s]] + 1e-9);

                // Output delta
                std::vector<double> delta2(OUTPUT_SIZE);
                for (int i = 0; i < OUTPUT_SIZE; i++)
                    delta2[i] = r.a2[i] - (i == Y_batch[s] ? 1.0 : 0.0);

                for (int i = 0; i < OUTPUT_SIZE; i++) {
                    local_db2[i] += delta2[i];
                    for (int j = 0; j < HIDDEN_SIZE; j++)
                        local_dW2[i][j] += delta2[i] * r.a1[j];
                }

                // Hidden delta
                std::vector<double> delta1(HIDDEN_SIZE, 0);
                for (int j = 0; j < HIDDEN_SIZE; j++) {
                    double sum = 0;
                    for (int i = 0; i < OUTPUT_SIZE; i++) sum += W2[i][j] * delta2[i];
                    delta1[j] = sum * relu_deriv(r.z1[j]);
                }

                for (int i = 0; i < HIDDEN_SIZE; i++) {
                    local_db1[i] += delta1[i];
                    for (int j = 0; j < INPUT_SIZE; j++)
                        local_dW1[i][j] += delta1[i] * X_batch[s][j];
                }
            }

            // Reduce: gabungkan gradient semua thread
            #pragma omp critical
            {
                total_loss += local_loss;
                for (int i = 0; i < HIDDEN_SIZE; i++) {
                    db1[i] += local_db1[i];
                    for (int j = 0; j < INPUT_SIZE; j++)
                        dW1[i][j] += local_dW1[i][j];
                }
                for (int i = 0; i < OUTPUT_SIZE; i++) {
                    db2[i] += local_db2[i];
                    for (int j = 0; j < HIDDEN_SIZE; j++)
                        dW2[i][j] += local_dW2[i][j];
                }
            }
        }

        // Update weights (SGD) — sequential, setelah semua thread selesai
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            b1[i] -= LR * db1[i] / batch;
            for (int j = 0; j < INPUT_SIZE; j++)
                W1[i][j] -= LR * dW1[i][j] / batch;
        }
        for (int i = 0; i < OUTPUT_SIZE; i++) {
            b2[i] -= LR * db2[i] / batch;
            for (int j = 0; j < HIDDEN_SIZE; j++)
                W2[i][j] -= LR * dW2[i][j] / batch;
        }

        return total_loss / batch;
    }

    int predict(const std::vector<double>& x) {
        auto r = forward(x);
        return std::max_element(r.a2.begin(), r.a2.end()) - r.a2.begin();
    }
};

// ─── MAIN ─────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    // Jumlah thread bisa diset via argumen: ./openmp_nn 4
    int n_threads = omp_get_max_threads();
    if (argc > 1) n_threads = std::stoi(argv[1]);
    omp_set_num_threads(n_threads);

    std::cout << "=== OpenMP Neural Network (MNIST) ===" << std::endl;
    std::cout << "Threads: " << n_threads << std::endl;
    std::cout << "Config: input=" << INPUT_SIZE
              << ", hidden=" << HIDDEN_SIZE
              << ", output=" << OUTPUT_SIZE
              << ", epochs=" << EPOCHS
              << ", batch=" << BATCH_SIZE
              << ", lr=" << LR << std::endl << std::endl;

    std::cout << "Loading MNIST..." << std::endl;
    auto X_train = load_images("data/train-images-idx3-ubyte");
    auto Y_train = load_labels("data/train-labels-idx1-ubyte");
    auto X_test  = load_images("data/t10k-images-idx3-ubyte");
    auto Y_test  = load_labels("data/t10k-labels-idx1-ubyte");
    std::cout << "Train: " << X_train.size() << " | Test: " << X_test.size() << std::endl << std::endl;

    NeuralNet net;

    std::vector<int> idx(X_train.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(42);

    auto t_start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        auto t_epoch = std::chrono::high_resolution_clock::now();
        std::shuffle(idx.begin(), idx.end(), rng);

        double epoch_loss = 0;
        int n_batches = 0;

        for (int b = 0; b + BATCH_SIZE <= (int)X_train.size(); b += BATCH_SIZE) {
            std::vector<std::vector<double>> X_batch;
            std::vector<int> Y_batch;
            for (int i = b; i < b + BATCH_SIZE; i++) {
                X_batch.push_back(X_train[idx[i]]);
                Y_batch.push_back(Y_train[idx[i]]);
            }
            epoch_loss += net.train_batch(X_batch, Y_batch);
            n_batches++;
        }

        auto t_epoch_end = std::chrono::high_resolution_clock::now();
        double epoch_sec = std::chrono::duration<double>(t_epoch_end - t_epoch).count();

        int correct = 0;
        for (int i = 0; i < (int)X_test.size(); i++)
            if (net.predict(X_test[i]) == Y_test[i]) correct++;
        double acc = 100.0 * correct / X_test.size();

        std::cout << "Epoch [" << epoch+1 << "/" << EPOCHS << "]"
                  << "  loss=" << epoch_loss / n_batches
                  << "  acc=" << acc << "%"
                  << "  time=" << epoch_sec << "s" << std::endl;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();

    std::cout << std::endl;
    std::cout << "=== Training selesai ===" << std::endl;
    std::cout << "Threads        : " << n_threads << std::endl;
    std::cout << "Total time     : " << total_sec << " detik" << std::endl;
    std::cout << "Speedup vs seq : " << 84.6457 / total_sec << "x" << std::endl;

    int correct = 0;
    for (int i = 0; i < (int)X_test.size(); i++)
        if (net.predict(X_test[i]) == Y_test[i]) correct++;
    std::cout << "Final accuracy : " << 100.0 * correct / X_test.size() << "%" << std::endl;

    return 0;
}
