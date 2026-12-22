#include "par.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace edge {
namespace {

// ---- 持久线程池 ----
// C# 走的是线程池，fork/join 只要零点几毫秒；C++ 如果每次 parallel_for 都
// new 一批 std::thread（几十微秒/个），细化阶段每帧十几次并行区，开销就上去了。
// 所以这里做一个常驻池：任务队列 + 条件变量，parallel_for 提交分块任务后
// 主线程自己也干活，用原子计数器等待收尾。
class Pool {
public:
    static Pool& get() {
        static Pool inst(Par::dop());
        return inst;
    }

    explicit Pool(int n) : stop_(false) {
        if (n < 1) n = 1;
        workers_.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            workers_.emplace_back([this] { run(); });
    }

    ~Pool() {
        {
            std::unique_lock<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void submit(std::function<void()> f) {
        {
            std::unique_lock<std::mutex> lk(m_);
            jobs_.emplace_back(std::move(f));
        }
        cv_.notify_one();
    }

private:
    void run() {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return stop_ || !jobs_.empty(); });
                if (stop_ && jobs_.empty()) return;
                f = std::move(jobs_.front());
                jobs_.pop_front();
            }
            f();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool stop_;
    std::vector<std::thread> workers_;
};

} // namespace

int Par::dop() {
    static const int cached = [] {
        const char* v = std::getenv("EDGE_DOP");
        if (v != nullptr) {
            int n = std::atoi(v);
            if (n > 0) return n;
        }
        unsigned hc = std::thread::hardware_concurrency();
        return dop_for(hc <= 0 ? 1 : static_cast<int>(hc));
    }();
    return cached;
}

int Par::dop_for(int cores) {
    if (cores <= 1) return 1;
    int reserve = cores <= 4 ? 1 : ReserveCores;
    int n = cores - reserve;
    return std::max(1, std::min(MaxDop, n));
}

void Par::parallel_for(int begin, int end, int grain,
                       const std::function<void(int, int)>& fn) {
    if (end <= begin) return;
    if (grain < 1) grain = 1;
    int total = (end - begin + grain - 1) / grain;
    if (total == 1) {
        fn(begin, end);
        return;
    }

    std::atomic<int> nextIdx{begin};
    std::atomic<int> active{0};

    auto work = [&] {
        for (;;) {
            int i = nextIdx.fetch_add(grain);
            if (i >= end) break;
            int hi = std::min(end, i + grain);
            fn(i, hi);
        }
    };

    Pool& pool = Pool::get();
    int nThreads = std::min(Par::dop(), total);
    for (int i = 1; i < nThreads; ++i) {
        active.fetch_add(1);
        pool.submit([&work, &active] { work(); active.fetch_sub(1); });
    }
    work(); // 主线程也干活

    // 必须等所有工作线程真正退出 work 后才销毁栈上捕获变量;
    // 原实现用 remaining==0 提前返回, 线程可能仍在 nextIdx.fetch_add 上访问已析构对象。
    while (active.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();
}

void Par::parallel_dynamic(int begin, int end,
                           const std::function<void(int)>& fn) {
    if (end <= begin) return;

    std::atomic<int> nextIdx{begin};
    std::atomic<int> active{0};

    auto work = [&] {
        for (;;) {
            int i = nextIdx.fetch_add(1);
            if (i >= end) break;
            fn(i);
        }
    };

    Pool& pool = Pool::get();
    int nThreads = std::min(Par::dop(), end - begin);
    for (int i = 1; i < nThreads; ++i) {
        active.fetch_add(1);
        pool.submit([&work, &active] { work(); active.fetch_sub(1); });
    }
    work();

    while (active.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();
}

} // namespace edge

