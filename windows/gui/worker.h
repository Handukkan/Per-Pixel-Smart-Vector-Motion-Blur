// worker.h - small thread helpers for the OpenVectorBlur GUI.
// Header-only, depends on nothing but the C++ standard library, so it can be tested alone
// (tests/worker_test.cpp).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace ovb_gui {

// A worker thread that always works on the NEWEST request. While it is busy, a newer request
// replaces an older one that has not started yet, so dragging a slider never builds up a queue.
//
//   Req must be movable. Res must be default-constructible and movable.
//   compute(req, res) runs on the worker thread and must report its own errors inside `res`
//   (an exception that escapes it is swallowed so that the thread stays alive).
//   wake() (optional) is called on the worker thread after every finished request, e.g.
//   glfwPostEmptyEvent() to wake the UI loop.
template <class Req, class Res>
class LatestRequestWorker {
public:
    using Compute = std::function<void(const Req&, Res&)>;
    using Wake = std::function<void()>;

    explicit LatestRequestWorker(Compute compute, Wake wake = Wake())
        : compute_(std::move(compute)), wake_(std::move(wake)) {
        thread_ = std::thread([this] { loop(); });
    }

    ~LatestRequestWorker() { stop(); }

    LatestRequestWorker(const LatestRequestWorker&) = delete;
    LatestRequestWorker& operator=(const LatestRequestWorker&) = delete;

    // Queues a request (replacing a pending one that has not started). Returns its id: 1, 2, 3, ...
    uint64_t post(Req req) {
        uint64_t id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            id = ++lastId_;
            pending_ = std::move(req);
            pendingId_ = id;
            hasPending_ = true;
        }
        cv_.notify_one();
        return id;
    }

    // Takes the newest finished result, if there is one. `id` receives the id of the request it
    // answers; compare it with lastPostedId() to recognise a stale answer.
    bool tryTake(uint64_t& id, Res& out) {
        std::lock_guard<std::mutex> lock(m_);
        if (!hasResult_) return false;
        out = std::move(result_);
        id = resultId_;
        hasResult_ = false;
        return true;
    }

    uint64_t lastPostedId() const {
        std::lock_guard<std::mutex> lock(m_);
        return lastId_;
    }

    // True while a request is queued or being computed.
    bool busy() const {
        std::lock_guard<std::mutex> lock(m_);
        return hasPending_ || running_;
    }

    // Drops a queued request that has not started yet (one that is running still finishes).
    void cancelPending() {
        std::lock_guard<std::mutex> lock(m_);
        hasPending_ = false;
    }

    // Stops the thread; waits for a running request to finish. Safe to call more than once.
    void stop() {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (stopped_) return;
            stopped_ = true;
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            cv_.wait(lock, [this] { return stop_ || hasPending_; });
            if (stop_) return;

            Req req = std::move(pending_);
            const uint64_t id = pendingId_;
            hasPending_ = false;
            running_ = true;
            lock.unlock();

            Res res{};
            try {
                compute_(req, res);
            } catch (...) {
                // compute_ is expected to report errors through `res`; never let the thread die.
            }

            lock.lock();
            result_ = std::move(res);
            resultId_ = id;
            hasResult_ = true;
            running_ = false;
            lock.unlock();

            if (wake_) wake_();
            lock.lock();
        }
    }

    Compute compute_;
    Wake wake_;
    std::thread thread_;

    mutable std::mutex m_;
    std::condition_variable cv_;
    Req pending_{};
    uint64_t pendingId_ = 0;
    uint64_t lastId_ = 0;
    uint64_t resultId_ = 0;
    Res result_{};
    bool hasPending_ = false;
    bool hasResult_ = false;
    bool running_ = false;
    bool stop_ = false;
    bool stopped_ = false;
};

// One cancellable background job (the export). Usage:
//   job.start([](const std::atomic<bool>& cancel) { ... check cancel regularly ... });
//   each UI frame:  if (job.joinIfFinished()) { /* the job is done, read its result */ }
class BackgroundJob {
public:
    using Fn = std::function<void(const std::atomic<bool>& cancel)>;

    BackgroundJob() = default;
    ~BackgroundJob() {
        requestCancel();
        join();
    }

    BackgroundJob(const BackgroundJob&) = delete;
    BackgroundJob& operator=(const BackgroundJob&) = delete;

    // Starts fn on a new thread. Returns false if a previous job has not been joined yet.
    // wake() (optional) is called on the job thread when fn returns.
    bool start(Fn fn, std::function<void()> wake = std::function<void()>()) {
        if (thread_.joinable()) return false;
        cancel_.store(false);
        running_.store(true);
        thread_ = std::thread([this, fn, wake] {
            try {
                fn(cancel_);
            } catch (...) {
                // fn reports its own errors; keep the process alive
            }
            running_.store(false);
            if (wake) wake();
        });
        return true;
    }

    void requestCancel() { cancel_.store(true); }
    bool cancelRequested() const { return cancel_.load(); }

    // True from start() until fn has returned.
    bool running() const { return running_.load(); }

    // Joins the thread if fn has returned. True if a job was joined (it is finished now).
    bool joinIfFinished() {
        if (thread_.joinable() && !running_.load()) {
            thread_.join();
            return true;
        }
        return false;
    }

    // Blocks until the job has finished (no-op without a job).
    void join() {
        if (thread_.joinable()) thread_.join();
    }

private:
    std::thread thread_;
    std::atomic<bool> cancel_{false};
    std::atomic<bool> running_{false};
};

}  // namespace ovb_gui
