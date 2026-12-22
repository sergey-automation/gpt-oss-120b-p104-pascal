#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct cuda_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check_cuda(cudaError_t status, const char * what) {
    if (status != cudaSuccess) {
        throw cuda_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char * what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw cuda_error(std::string(what) + ": cuBLAS status " + std::to_string((int) status));
    }
}

struct cuda_stream {
    cudaStream_t value = nullptr;
    cuda_stream() {
        check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    }
    ~cuda_stream() {
        if (value != nullptr) {
            cudaStreamDestroy(value);
        }
    }
};

struct cuda_event {
    cudaEvent_t value = nullptr;
    cuda_event() {
        check_cuda(cudaEventCreate(&value), "cudaEventCreate");
    }
    ~cuda_event() {
        if (value != nullptr) {
            cudaEventDestroy(value);
        }
    }
};

struct device_buffer {
    void * value = nullptr;
    explicit device_buffer(size_t size) {
        check_cuda(cudaMalloc(&value, size), "cudaMalloc");
    }
    ~device_buffer() {
        if (value != nullptr) {
            cudaFree(value);
        }
    }
};

struct pinned_buffer {
    void * value = nullptr;
    explicit pinned_buffer(size_t size) {
        check_cuda(cudaMallocHost(&value, size), "cudaMallocHost");
    }
    ~pinned_buffer() {
        if (value != nullptr) {
            cudaFreeHost(value);
        }
    }
};

struct cublas_handle {
    cublasHandle_t value = nullptr;
    cublas_handle() {
        check_cublas(cublasCreate(&value), "cublasCreate");
    }
    ~cublas_handle() {
        if (value != nullptr) {
            cublasDestroy(value);
        }
    }
};

struct sample_summary {
    double rate = 0.0;
    double operation_ms = 0.0;
    double cv_percent = 0.0;
};

struct gpu_benchmark_result {
    int device = -1;
    std::string pci_bus_id;
    std::string name;
    sample_summary h2d;
    sample_summary d2h;
    sample_summary compute;
    std::string error;
};

class reusable_barrier {
public:
    explicit reusable_barrier(size_t parties) : parties_(parties) {}

    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const size_t generation = generation_;
        if (++arrived_ == parties_) {
            arrived_ = 0;
            ++generation_;
            condition_.notify_all();
            return;
        }
        condition_.wait(lock, [&] { return generation_ != generation; });
    }

private:
    const size_t parties_;
    size_t arrived_ = 0;
    size_t generation_ = 0;
    std::mutex mutex_;
    std::condition_variable condition_;
};

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0 : values[middle];
}

double coefficient_of_variation(const std::vector<double> & values) {
    if (values.size() < 2) {
        return 0.0;
    }
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    if (mean == 0.0) {
        return 0.0;
    }
    double sum = 0.0;
    for (double value : values) {
        const double delta = value - mean;
        sum += delta * delta;
    }
    return std::sqrt(sum / values.size()) / mean * 100.0;
}

int choose_iterations(double warmup_ms, int target_ms) {
    const double safe_ms = std::max(warmup_ms, 0.001);
    return std::clamp((int) std::ceil(target_ms / safe_ms), 1, 100000);
}

double elapsed_ms(cudaEvent_t begin, cudaEvent_t end) {
    check_cuda(cudaEventSynchronize(end), "cudaEventSynchronize");
    float value = 0.0f;
    check_cuda(cudaEventElapsedTime(&value, begin, end), "cudaEventElapsedTime");
    return value;
}

double measure_copy(
        cudaStream_t stream,
        cudaEvent_t begin,
        cudaEvent_t end,
        void * device_data,
        void * host_data,
        size_t bytes,
        cudaMemcpyKind kind,
        int iterations) {
    check_cuda(cudaEventRecord(begin, stream), "cudaEventRecord(copy begin)");
    for (int i = 0; i < iterations; ++i) {
        if (kind == cudaMemcpyHostToDevice) {
            check_cuda(cudaMemcpyAsync(device_data, host_data, bytes, kind, stream), "cudaMemcpyAsync(H2D)");
        } else {
            check_cuda(cudaMemcpyAsync(host_data, device_data, bytes, kind, stream), "cudaMemcpyAsync(D2H)");
        }
    }
    check_cuda(cudaEventRecord(end, stream), "cudaEventRecord(copy end)");
    return elapsed_ms(begin, end);
}

sample_summary summarize_copy(const std::vector<double> & operation_times, size_t bytes) {
    std::vector<double> rates;
    rates.reserve(operation_times.size());
    for (double one_ms : operation_times) {
        rates.push_back((double) bytes / one_ms / 1.0e6);
    }
    return { median(rates), median(operation_times), coefficient_of_variation(rates) };
}

double measure_sgemm(
        cublasHandle_t handle,
        cudaStream_t stream,
        cudaEvent_t begin,
        cudaEvent_t end,
        float * a,
        float * b,
        float * c,
        int matrix_size,
        int iterations) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cuda(cudaEventRecord(begin, stream), "cudaEventRecord(compute begin)");
    for (int i = 0; i < iterations; ++i) {
        check_cublas(cublasSgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                matrix_size,
                matrix_size,
                matrix_size,
                &alpha,
                a,
                matrix_size,
                b,
                matrix_size,
                &beta,
                c,
                matrix_size), "cublasSgemm");
    }
    check_cuda(cudaEventRecord(end, stream), "cudaEventRecord(compute end)");
    return elapsed_ms(begin, end);
}

sample_summary summarize_compute(const std::vector<double> & operation_times, int matrix_size) {
    const double operations = 2.0 * matrix_size * matrix_size * (double) matrix_size;
    std::vector<double> rates;
    rates.reserve(operation_times.size());
    for (double one_ms : operation_times) {
        rates.push_back(operations / one_ms / 1.0e9);
    }
    return { median(rates), median(operation_times), coefficient_of_variation(rates) };
}

std::string clean_name(const char * name) {
    std::string result = name == nullptr ? "unknown" : name;
    std::replace(result.begin(), result.end(), '\t', ' ');
    std::replace(result.begin(), result.end(), '\n', ' ');
    return result;
}

void append_error(gpu_benchmark_result & result, const std::string & phase, const std::exception & error) {
    if (!result.error.empty()) {
        result.error += "; ";
    }
    result.error += phase + ": " + error.what();
}

void run_concurrent_copy_phase(
        std::vector<gpu_benchmark_result> & results,
        size_t bytes,
        cudaMemcpyKind kind,
        int target_ms,
        int rounds) {
    const size_t device_count = results.size();
    reusable_barrier barrier(device_count + 1);
    std::atomic<int> common_iterations{1};
    std::vector<double> warmup_ms(device_count, 0.0);
    std::vector<std::vector<double>> operation_times(device_count);
    std::vector<std::thread> workers;
    workers.reserve(device_count);
    const std::string phase = kind == cudaMemcpyHostToDevice ? "H2D" : "D2H";

    for (size_t index = 0; index < device_count; ++index) {
        workers.emplace_back([&, index] {
            bool ready = false;
            std::unique_ptr<cuda_stream> stream;
            std::unique_ptr<cuda_event> begin;
            std::unique_ptr<cuda_event> end;
            std::unique_ptr<pinned_buffer> host_data;
            std::unique_ptr<device_buffer> device_data;
            try {
                check_cuda(cudaSetDevice(results[index].device), "cudaSetDevice(copy phase)");
                stream = std::make_unique<cuda_stream>();
                begin = std::make_unique<cuda_event>();
                end = std::make_unique<cuda_event>();
                host_data = std::make_unique<pinned_buffer>(bytes);
                device_data = std::make_unique<device_buffer>(bytes);
                std::memset(host_data->value, 0x5a, bytes);
                if (kind == cudaMemcpyDeviceToHost) {
                    check_cuda(cudaMemcpyAsync(
                            device_data->value, host_data->value, bytes,
                            cudaMemcpyHostToDevice, stream->value), "cudaMemcpyAsync(D2H preparation)");
                    check_cuda(cudaStreamSynchronize(stream->value), "cudaStreamSynchronize(D2H preparation)");
                }
                ready = true;
            } catch (const std::exception & error) {
                append_error(results[index], phase + " setup", error);
            }

            barrier.wait();
            if (ready) {
                try {
                    warmup_ms[index] = measure_copy(
                            stream->value, begin->value, end->value,
                            device_data->value, host_data->value, bytes, kind, 1);
                } catch (const std::exception & error) {
                    append_error(results[index], phase + " warmup", error);
                    ready = false;
                }
            }
            barrier.wait();
            barrier.wait();

            for (int round = 0; round < rounds; ++round) {
                barrier.wait();
                if (ready) {
                    try {
                        const int iterations = common_iterations.load();
                        const double total_ms = measure_copy(
                                stream->value, begin->value, end->value,
                                device_data->value, host_data->value, bytes, kind, iterations);
                        operation_times[index].push_back(total_ms / iterations);
                    } catch (const std::exception & error) {
                        append_error(results[index], phase + " measurement", error);
                        ready = false;
                    }
                }
                barrier.wait();
            }
        });
    }

    barrier.wait();
    barrier.wait();
    std::vector<double> valid_warmups;
    for (double value : warmup_ms) {
        if (value > 0.0) {
            valid_warmups.push_back(value);
        }
    }
    const int iterations = valid_warmups.empty() ? 1 : choose_iterations(median(valid_warmups), target_ms);
    common_iterations.store(iterations);
    std::cerr << "PHASE_BEGIN " << phase << " concurrent_devices=" << device_count
              << " iterations=" << iterations << " rounds=" << rounds << std::endl;
    barrier.wait();
    for (int round = 0; round < rounds; ++round) {
        barrier.wait();
        barrier.wait();
    }
    for (auto & worker : workers) {
        worker.join();
    }

    for (size_t index = 0; index < device_count; ++index) {
        if (!operation_times[index].empty()) {
            const sample_summary summary = summarize_copy(operation_times[index], bytes);
            if (kind == cudaMemcpyHostToDevice) {
                results[index].h2d = summary;
            } else {
                results[index].d2h = summary;
            }
        }
    }
}

void run_concurrent_compute_phase(
        std::vector<gpu_benchmark_result> & results,
        int matrix_size,
        int target_ms,
        int rounds) {
    const size_t device_count = results.size();
    reusable_barrier barrier(device_count + 1);
    std::atomic<int> common_iterations{1};
    std::vector<double> warmup_ms(device_count, 0.0);
    std::vector<std::vector<double>> operation_times(device_count);
    std::vector<std::thread> workers;
    workers.reserve(device_count);

    for (size_t index = 0; index < device_count; ++index) {
        workers.emplace_back([&, index] {
            bool ready = false;
            std::unique_ptr<cuda_stream> stream;
            std::unique_ptr<cuda_event> begin;
            std::unique_ptr<cuda_event> end;
            std::unique_ptr<device_buffer> matrix_a;
            std::unique_ptr<device_buffer> matrix_b;
            std::unique_ptr<device_buffer> matrix_c;
            std::unique_ptr<cublas_handle> handle;
            try {
                check_cuda(cudaSetDevice(results[index].device), "cudaSetDevice(compute phase)");
                const size_t matrix_bytes = (size_t) matrix_size * matrix_size * sizeof(float);
                stream = std::make_unique<cuda_stream>();
                begin = std::make_unique<cuda_event>();
                end = std::make_unique<cuda_event>();
                matrix_a = std::make_unique<device_buffer>(matrix_bytes);
                matrix_b = std::make_unique<device_buffer>(matrix_bytes);
                matrix_c = std::make_unique<device_buffer>(matrix_bytes);
                check_cuda(cudaMemsetAsync(matrix_a->value, 1, matrix_bytes, stream->value), "cudaMemsetAsync(A)");
                check_cuda(cudaMemsetAsync(matrix_b->value, 1, matrix_bytes, stream->value), "cudaMemsetAsync(B)");
                check_cuda(cudaMemsetAsync(matrix_c->value, 0, matrix_bytes, stream->value), "cudaMemsetAsync(C)");
                handle = std::make_unique<cublas_handle>();
                check_cublas(cublasSetStream(handle->value, stream->value), "cublasSetStream");
                check_cuda(cudaStreamSynchronize(stream->value), "cudaStreamSynchronize(compute setup)");
                ready = true;
            } catch (const std::exception & error) {
                append_error(results[index], "compute setup", error);
            }

            barrier.wait();
            if (ready) {
                try {
                    warmup_ms[index] = measure_sgemm(
                            handle->value, stream->value, begin->value, end->value,
                            static_cast<float *>(matrix_a->value),
                            static_cast<float *>(matrix_b->value),
                            static_cast<float *>(matrix_c->value), matrix_size, 1);
                } catch (const std::exception & error) {
                    append_error(results[index], "compute warmup", error);
                    ready = false;
                }
            }
            barrier.wait();
            barrier.wait();

            for (int round = 0; round < rounds; ++round) {
                barrier.wait();
                if (ready) {
                    try {
                        const int iterations = common_iterations.load();
                        const double total_ms = measure_sgemm(
                                handle->value, stream->value, begin->value, end->value,
                                static_cast<float *>(matrix_a->value),
                                static_cast<float *>(matrix_b->value),
                                static_cast<float *>(matrix_c->value), matrix_size, iterations);
                        operation_times[index].push_back(total_ms / iterations);
                    } catch (const std::exception & error) {
                        append_error(results[index], "compute measurement", error);
                        ready = false;
                    }
                }
                barrier.wait();
            }
        });
    }

    barrier.wait();
    barrier.wait();
    std::vector<double> valid_warmups;
    for (double value : warmup_ms) {
        if (value > 0.0) {
            valid_warmups.push_back(value);
        }
    }
    const int iterations = valid_warmups.empty() ? 1 : choose_iterations(median(valid_warmups), target_ms);
    common_iterations.store(iterations);
    std::cerr << "PHASE_BEGIN COMPUTE concurrent_devices=" << device_count
              << " iterations=" << iterations << " rounds=" << rounds << std::endl;
    barrier.wait();
    for (int round = 0; round < rounds; ++round) {
        barrier.wait();
        barrier.wait();
    }
    for (auto & worker : workers) {
        worker.join();
    }

    for (size_t index = 0; index < device_count; ++index) {
        if (!operation_times[index].empty()) {
            results[index].compute = summarize_compute(operation_times[index], matrix_size);
        }
    }
}

std::vector<gpu_benchmark_result> benchmark_all_devices(
        size_t transfer_bytes,
        int target_ms,
        int rounds,
        int matrix_size) {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    std::vector<gpu_benchmark_result> results(device_count);
    for (int device = 0; device < device_count; ++device) {
        results[device].device = device;
        try {
            cudaDeviceProp properties{};
            check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
            char pci_bus_id[32] = {};
            check_cuda(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device), "cudaDeviceGetPCIBusId");
            results[device].pci_bus_id = pci_bus_id;
            results[device].name = clean_name(properties.name);
        } catch (const std::exception & error) {
            append_error(results[device], "device discovery", error);
        }
    }

    run_concurrent_copy_phase(results, transfer_bytes, cudaMemcpyHostToDevice, target_ms, rounds);
    run_concurrent_copy_phase(results, transfer_bytes, cudaMemcpyDeviceToHost, target_ms, rounds);
    run_concurrent_compute_phase(results, matrix_size, target_ms, rounds);
    return results;
}

std::vector<int> parse_devices(const std::string & text) {
    std::vector<int> result;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            result.push_back(std::stoi(item));
        }
    }
    return result;
}

std::mutex output_mutex;

void stress_device(int device, int seconds, int matrix_size, std::atomic<int> & ready, std::atomic<bool> & go) {
    bool announced_ready = false;
    try {
        check_cuda(cudaSetDevice(device), "cudaSetDevice(stress)");
        const size_t matrix_bytes = (size_t) matrix_size * matrix_size * sizeof(float);
        cuda_stream stream;
        device_buffer matrix_a(matrix_bytes);
        device_buffer matrix_b(matrix_bytes);
        device_buffer matrix_c(matrix_bytes);
        check_cuda(cudaMemsetAsync(matrix_a.value, 1, matrix_bytes, stream.value), "cudaMemsetAsync(stress A)");
        check_cuda(cudaMemsetAsync(matrix_b.value, 1, matrix_bytes, stream.value), "cudaMemsetAsync(stress B)");
        check_cuda(cudaMemsetAsync(matrix_c.value, 0, matrix_bytes, stream.value), "cudaMemsetAsync(stress C)");
        cublas_handle handle;
        check_cublas(cublasSetStream(handle.value, stream.value), "cublasSetStream(stress)");

        ready.fetch_add(1);
        announced_ready = true;
        while (!go.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        uint64_t iterations = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            for (int batch = 0; batch < 8; ++batch) {
                check_cublas(cublasSgemm(
                        handle.value, CUBLAS_OP_N, CUBLAS_OP_N,
                        matrix_size, matrix_size, matrix_size,
                        &alpha,
                        static_cast<float *>(matrix_a.value), matrix_size,
                        static_cast<float *>(matrix_b.value), matrix_size,
                        &beta,
                        static_cast<float *>(matrix_c.value), matrix_size), "cublasSgemm(stress)");
                ++iterations;
            }
            check_cuda(cudaStreamSynchronize(stream.value), "cudaStreamSynchronize(stress)");
        }

        std::lock_guard<std::mutex> lock(output_mutex);
        std::cout << "STRESS_DONE\t" << device << '\t' << iterations << std::endl;
    } catch (const std::exception & error) {
        if (!announced_ready) {
            ready.fetch_add(1);
        }
        std::lock_guard<std::mutex> lock(output_mutex);
        std::cerr << "STRESS_ERROR logical=" << device << " error=" << error.what() << std::endl;
    }
}

int get_int_arg(int argc, char ** argv, const std::string & name, int default_value) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return std::stoi(argv[i + 1]);
        }
    }
    return default_value;
}

std::string get_string_arg(int argc, char ** argv, const std::string & name, const std::string & default_value) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return default_value;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: gpu_probe bench|stress [options]\n";
        return 2;
    }

    try {
        const std::string mode = argv[1];
        if (mode == "bench") {
            const size_t transfer_bytes = (size_t) get_int_arg(argc, argv, "--transfer-mib", 32) * 1024 * 1024;
            const int target_ms = get_int_arg(argc, argv, "--target-ms", 500);
            const int rounds = get_int_arg(argc, argv, "--rounds", 3);
            const int matrix_size = get_int_arg(argc, argv, "--matrix", 4096);

            const auto results = benchmark_all_devices(transfer_bytes, target_ms, rounds, matrix_size);
            for (const auto & result : results) {
                if (!result.error.empty() || result.h2d.rate <= 0.0 || result.d2h.rate <= 0.0 || result.compute.rate <= 0.0) {
                    std::cout << "GPU_ERROR\t" << result.device << '\t' << result.pci_bus_id
                              << '\t' << (result.error.empty() ? "incomplete measurement" : result.error) << std::endl;
                    continue;
                }
                std::cout << std::fixed << std::setprecision(6)
                          << "GPU_RESULT\t" << result.device
                          << '\t' << result.pci_bus_id
                          << '\t' << result.name
                          << '\t' << result.h2d.rate
                          << '\t' << result.h2d.operation_ms
                          << '\t' << result.h2d.cv_percent
                          << '\t' << result.d2h.rate
                          << '\t' << result.d2h.operation_ms
                          << '\t' << result.d2h.cv_percent
                          << '\t' << result.compute.rate
                          << '\t' << result.compute.operation_ms
                          << '\t' << result.compute.cv_percent
                          << std::endl;
            }
            return 0;
        }

        if (mode == "stress") {
            const std::vector<int> devices = parse_devices(get_string_arg(argc, argv, "--devices", ""));
            const int seconds = get_int_arg(argc, argv, "--seconds", 60);
            const int matrix_size = get_int_arg(argc, argv, "--matrix", 4096);
            if (devices.empty()) {
                throw std::runtime_error("stress requires --devices");
            }

            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> workers;
            workers.reserve(devices.size());
            for (int device : devices) {
                workers.emplace_back(stress_device, device, seconds, matrix_size, std::ref(ready), std::ref(go));
            }
            while (ready.load() < (int) devices.size()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            std::cout << "STRESS_STARTED\t" << seconds << std::endl;
            go.store(true);
            for (auto & worker : workers) {
                worker.join();
            }
            return 0;
        }

        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception & error) {
        std::cerr << "FATAL: " << error.what() << std::endl;
        return 1;
    }
}
