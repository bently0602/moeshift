#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
class gpu_keepalive {
public:
    gpu_keepalive();
    ~gpu_keepalive();
    bool ready = false;
    // Reports GPU work. The keepalive pauses after LLAMA_GPU_KEEPALIVE_IDLE_S seconds
    // without a call and resumes on the next one.
    void touch();
private:
    bool wait_for_work();
    std::atomic<bool> stopped{false};
    std::atomic<bool> paused{false};
    std::atomic<int64_t> last_work_ms{0};
    int64_t idle_ms = 0; // 0: never pause
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
};
