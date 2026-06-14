#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <mpi.h>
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
    if (!file.is_open()) { std::cerr << "ERROR: Cannot open " << path << std::endl; MPI_Abort(MPI_COMM_WORLD, 1); }
    int magic, n_images, rows, cols;
    file.read((char*)&magic,    4); magic    = reverse_int(magic);
    file.read((char*)&n_images, 4); n_images = reverse_int(n_images);
    file.read((char*)&rows,     4); rows     = reverse_int(rows);
    file.read((char*)&cols,     4); cols     = reverse_int(cols);
    std::vector<std::vector<double>> images(n_images, std::vector<double>(rows * cols));
    for (int i = 0; i < n_images; i++)
        for (int j = 0; j < rows * cols; j++) {
            unsigned char pixel; file.read((char*)&pixel, 1);
            images[i][j] = pixel / 255.0;
        }
    return images;
}

std::vector<int> load_labels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) { std::cerr << "ERROR: Cannot open " << path << std::endl; MPI_Abort(MPI_COMM_WORLD, 1); }
    int magic, n_labels;
    file.read((char*)&magic,    4); magic    = reverse_int(magic);
    file.read((char*)&n_labels, 4); n_labels = reverse_int(n_labels);
    std::vector<int> labels(n_labels);
    for (int i = 0; i < n_labels; i++) {
        unsigned char label; file.read((char*)&label, 1);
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
    for (int i = 0; i < (int)x.size(); i++) { out[i] = std::exp(x[i] - max_val); sum += out[i]; }
    for (auto& v : out) v /= sum;
    return out;
}

// ─── NEURAL NETWORK ───────────────────────────────────────
struct NeuralNet {
    std::vector<double> W1, b1, W2, b2;

    NeuralNet() {
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 0.1);
        W1.resize(HIDDEN_SIZE * INPUT_SIZE);
        b1.assign(HIDDEN_SIZE, 0.0);
        W2.resize(OUTPUT_SIZE * HIDDEN_SIZE);
        b2.assign(OUTPUT_SIZE, 0.0);
        for (auto& v : W1) v = dist(rng);
        for (auto& v : W2) v = dist(rng);
    }

    struct ForwardResult { std::vector<double> z1, a1, a2; };

    ForwardResult forward(const std::vector<double>& x) {
        ForwardResult r;
        r.z1.resize(HIDDEN_SIZE); r.a1.resize(HIDDEN_SIZE);
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            double sum = b1[i];
            for (int j = 0; j < INPUT_SIZE; j++) sum += W1[i * INPUT_SIZE + j] * x[j];
            r.z1[i] = sum; r.a1[i] = relu(sum);
        }
        std::vector<double> z2(OUTPUT_SIZE);
        for (int i = 0; i < OUTPUT_SIZE; i++) {
            double sum = b2[i];
            for (int j = 0; j < HIDDEN_SIZE; j++) sum += W2[i * HIDDEN_SIZE + j] * r.a1[j];
            z2[i] = sum;
        }
        r.a2 = softmax(z2);
        return r;
    }

    // ─── HYBRID: OpenMP parallelisasi loop sample dalam batch lokal MPI ───
    double compute_gradients(const std::vector<std::vector<double>>& X_batch,
                             const std::vector<int>& Y_batch,
                             std::vector<double>& dW1, std::vector<double>& db1,
                             std::vector<double>& dW2, std::vector<double>& db2) {
        int n = X_batch.size();
        dW1.assign(HIDDEN_SIZE * INPUT_SIZE, 0);
        db1.assign(HIDDEN_SIZE, 0);
        dW2.assign(OUTPUT_SIZE * HIDDEN_SIZE, 0);
        db2.assign(OUTPUT_SIZE, 0);
        double total_loss = 0;

        // OpenMP: setiap thread hitung gradient sebagian sample
        #pragma omp parallel
        {
            std::vector<double> local_dW1(HIDDEN_SIZE * INPUT_SIZE, 0);
            std::vector<double> local_db1(HIDDEN_SIZE, 0);
            std::vector<double> local_dW2(OUTPUT_SIZE * HIDDEN_SIZE, 0);
            std::vector<double> local_db2(OUTPUT_SIZE, 0);
            double local_loss = 0;

            #pragma omp for schedule(static)
            for (int s = 0; s < n; s++) {
                auto r = forward(X_batch[s]);
                local_loss -= std::log(r.a2[Y_batch[s]] + 1e-9);

                std::vector<double> delta2(OUTPUT_SIZE);
                for (int i = 0; i < OUTPUT_SIZE; i++)
                    delta2[i] = r.a2[i] - (i == Y_batch[s] ? 1.0 : 0.0);

                for (int i = 0; i < OUTPUT_SIZE; i++) {
                    local_db2[i] += delta2[i];
                    for (int j = 0; j < HIDDEN_SIZE; j++)
                        local_dW2[i * HIDDEN_SIZE + j] += delta2[i] * r.a1[j];
                }

                std::vector<double> delta1(HIDDEN_SIZE, 0);
                for (int j = 0; j < HIDDEN_SIZE; j++) {
                    double s2 = 0;
                    for (int i = 0; i < OUTPUT_SIZE; i++) s2 += W2[i * HIDDEN_SIZE + j] * delta2[i];
                    delta1[j] = s2 * relu_deriv(r.z1[j]);
                }

                for (int i = 0; i < HIDDEN_SIZE; i++) {
                    local_db1[i] += delta1[i];
                    for (int j = 0; j < INPUT_SIZE; j++)
                        local_dW1[i * INPUT_SIZE + j] += delta1[i] * X_batch[s][j];
                }
            }

            // Reduce antar thread
            #pragma omp critical
            {
                total_loss += local_loss;
                for (int i = 0; i < HIDDEN_SIZE * INPUT_SIZE; i++) dW1[i] += local_dW1[i];
                for (int i = 0; i < HIDDEN_SIZE; i++)              db1[i] += local_db1[i];
                for (int i = 0; i < OUTPUT_SIZE * HIDDEN_SIZE; i++) dW2[i] += local_dW2[i];
                for (int i = 0; i < OUTPUT_SIZE; i++)               db2[i] += local_db2[i];
            }
        }

        // Rata-rata per sample dalam batch lokal
        for (auto& v : dW1) v /= n;
        for (auto& v : db1) v /= n;
        for (auto& v : dW2) v /= n;
        for (auto& v : db2) v /= n;
        return total_loss / n;
    }

    void update_weights(const std::vector<double>& dW1, const std::vector<double>& db1,
                        const std::vector<double>& dW2, const std::vector<double>& db2,
                        int n_procs) {
        for (int i = 0; i < HIDDEN_SIZE * INPUT_SIZE; i++) W1[i] -= LR * dW1[i] / n_procs;
        for (int i = 0; i < HIDDEN_SIZE; i++)              b1[i] -= LR * db1[i] / n_procs;
        for (int i = 0; i < OUTPUT_SIZE * HIDDEN_SIZE; i++) W2[i] -= LR * dW2[i] / n_procs;
        for (int i = 0; i < OUTPUT_SIZE; i++)               b2[i] -= LR * db2[i] / n_procs;
    }

    int predict(const std::vector<double>& x) {
        auto r = forward(x);
        return std::max_element(r.a2.begin(), r.a2.end()) - r.a2.begin();
    }
};

// ─── MAIN ─────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    // MPI_THREAD_FUNNELED: hanya main thread yang panggil MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, n_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &n_procs);

    // Jumlah thread OpenMP per proses (default: 2)
    int n_threads = 2;
    if (argc > 1) n_threads = std::stoi(argv[1]);
    omp_set_num_threads(n_threads);

    if (rank == 0) {
        std::cout << "=== Hybrid MPI+OpenMP Neural Network (MNIST) ===" << std::endl;
        std::cout << "MPI Processes : " << n_procs << std::endl;
        std::cout << "OMP Threads   : " << n_threads << " per proses" << std::endl;
        std::cout << "Total workers : " << n_procs * n_threads << std::endl;
        std::cout << "Config: input=" << INPUT_SIZE << ", hidden=" << HIDDEN_SIZE
                  << ", output=" << OUTPUT_SIZE << ", epochs=" << EPOCHS
                  << ", batch_per_proc=" << BATCH_SIZE << ", lr=" << LR << std::endl << std::endl;
        std::cout << "Loading MNIST..." << std::endl;
    }

    auto X_train = load_images("data/train-images-idx3-ubyte");
    auto Y_train = load_labels("data/train-labels-idx1-ubyte");
    auto X_test  = load_images("data/t10k-images-idx3-ubyte");
    auto Y_test  = load_labels("data/t10k-labels-idx1-ubyte");

    if (rank == 0)
        std::cout << "Train: " << X_train.size() << " | Test: " << X_test.size() << std::endl << std::endl;

    int n_train   = X_train.size();
    int local_n   = n_train / n_procs;
    int start_idx = rank * local_n;
    int end_idx   = (rank == n_procs - 1) ? n_train : start_idx + local_n;

    NeuralNet net;

    std::vector<int> idx(n_train);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(42);

    double t_start = MPI_Wtime();

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        double t_epoch = MPI_Wtime();

        if (rank == 0) std::shuffle(idx.begin(), idx.end(), rng);
        MPI_Bcast(idx.data(), n_train, MPI_INT, 0, MPI_COMM_WORLD);

        double epoch_loss = 0;
        int n_batches = 0;

        for (int b = start_idx; b + BATCH_SIZE <= end_idx; b += BATCH_SIZE) {
            std::vector<std::vector<double>> X_batch;
            std::vector<int> Y_batch;
            for (int i = b; i < b + BATCH_SIZE; i++) {
                X_batch.push_back(X_train[idx[i]]);
                Y_batch.push_back(Y_train[idx[i]]);
            }

            std::vector<double> dW1, db1, dW2, db2;
            double loss = net.compute_gradients(X_batch, Y_batch, dW1, db1, dW2, db2);
            epoch_loss += loss;
            n_batches++;

            // MPI Allreduce: gabungkan gradient antar proses
            std::vector<double> global_dW1(dW1.size()), global_db1(db1.size());
            std::vector<double> global_dW2(dW2.size()), global_db2(db2.size());

            MPI_Allreduce(dW1.data(), global_dW1.data(), dW1.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(db1.data(), global_db1.data(), db1.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(dW2.data(), global_dW2.data(), dW2.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(db2.data(), global_db2.data(), db2.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            net.update_weights(global_dW1, global_db1, global_dW2, global_db2, n_procs);
        }

        double t_epoch_end = MPI_Wtime();

        double global_loss = 0;
        MPI_Reduce(&epoch_loss, &global_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            int correct = 0;
            for (int i = 0; i < (int)X_test.size(); i++)
                if (net.predict(X_test[i]) == Y_test[i]) correct++;
            double acc = 100.0 * correct / X_test.size();

            std::cout << "Epoch [" << epoch+1 << "/" << EPOCHS << "]"
                      << "  loss=" << global_loss / (n_batches * n_procs)
                      << "  acc=" << acc << "%"
                      << "  time=" << (t_epoch_end - t_epoch) << "s" << std::endl;
        }
    }

    double t_end = MPI_Wtime();

    if (rank == 0) {
        double total_sec = t_end - t_start;
        std::cout << std::endl;
        std::cout << "=== Training selesai ===" << std::endl;
        std::cout << "MPI Processes  : " << n_procs << std::endl;
        std::cout << "OMP Threads    : " << n_threads << " per proses" << std::endl;
        std::cout << "Total workers  : " << n_procs * n_threads << std::endl;
        std::cout << "Total time     : " << total_sec << " detik" << std::endl;
        std::cout << "Speedup vs seq : " << 84.6457 / total_sec << "x" << std::endl;

        int correct = 0;
        for (int i = 0; i < (int)X_test.size(); i++)
            if (net.predict(X_test[i]) == Y_test[i]) correct++;
        std::cout << "Final accuracy : " << 100.0 * correct / X_test.size() << "%" << std::endl;
    }

    MPI_Finalize();
    return 0;
}
