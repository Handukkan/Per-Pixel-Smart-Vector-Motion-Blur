// worker_test.cpp - tests the thread helpers of the GUI (gui/worker.h). No GPU, no libraries.
//
// Exit code: 0 all checks passed, 1 a check failed.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "worker.h"

namespace {

using Clock = std::chrono::steady_clock;
using ovb_gui::BackgroundJob;
using ovb_gui::LatestRequestWorker;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

template <class Pred>
bool waitUntil(Pred pred, int timeoutMs = 10000) {
    const auto end = Clock::now() + std::chrono::milliseconds(timeoutMs);
    while (Clock::now() < end) {
        if (pred()) return true;
        sleepMs(2);
    }
    return pred();
}

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string str(const std::vector<int>& v) {
    std::string s = "{";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "}";
}

// ---------------------------------------------------------------------------------------

void testCoalescing() {
    std::printf("LatestRequestWorker: newest request wins\n");
    std::mutex m;
    std::vector<int> computed;
    LatestRequestWorker<int, int> w([&](const int& r, int& out) {
        sleepMs(80);
        std::lock_guard<std::mutex> lock(m);
        computed.push_back(r);
        out = r * 10;
    });

    w.post(1);
    sleepMs(25);   // request 1 is running now
    w.post(2);
    w.post(3);
    w.post(4);
    const uint64_t last = w.post(5);
    check(last == 5 && w.lastPostedId() == 5, "ids count up: 1, 2, 3, 4, 5");
    check(w.busy(), "busy() is true while work is queued");
    check(waitUntil([&] { return !w.busy(); }), "worker becomes idle");

    {
        std::lock_guard<std::mutex> lock(m);
        check(computed == std::vector<int>({1, 5}), "only the running and the newest request were computed: " + str(computed));
    }
    uint64_t id = 0;
    int value = 0;
    check(w.tryTake(id, value) && id == 5 && value == 50, "the result belongs to request 5 (id and value)");
    check(!w.tryTake(id, value), "a result can only be taken once");
}

void testNewestResultOnly() {
    std::printf("LatestRequestWorker: untaken results are replaced by newer ones\n");
    LatestRequestWorker<int, int> w([](const int& r, int& out) { out = r + 100; });
    w.post(1);
    waitUntil([&] { return !w.busy(); });
    w.post(2);
    waitUntil([&] { return !w.busy(); });
    uint64_t id = 0;
    int value = 0;
    check(w.tryTake(id, value) && id == 2 && value == 102, "only the newest result is delivered (id 2)");
    check(!w.tryTake(id, value), "nothing else is left");
}

void testCancelPending() {
    std::printf("LatestRequestWorker: cancelPending\n");
    std::mutex m;
    std::vector<int> computed;
    LatestRequestWorker<int, int> w([&](const int& r, int&) {
        sleepMs(80);
        std::lock_guard<std::mutex> lock(m);
        computed.push_back(r);
    });
    w.post(1);
    sleepMs(25);
    w.post(2);
    w.cancelPending();
    waitUntil([&] { return !w.busy(); });
    sleepMs(30);
    std::lock_guard<std::mutex> lock(m);
    check(computed == std::vector<int>({1}), "the queued request was dropped, the running one finished: " + str(computed));
}

void testWake() {
    std::printf("LatestRequestWorker: wake callback\n");
    std::atomic<int> wakes{0};
    LatestRequestWorker<int, int> w([](const int& r, int& out) { out = r; }, [&] { ++wakes; });
    for (int i = 1; i <= 3; ++i) {
        w.post(i);
        waitUntil([&] { return !w.busy() && wakes.load() >= i; });
    }
    check(wakes.load() == 3, "wake() ran once per finished request (" + std::to_string(wakes.load()) + ")");
}

void testException() {
    std::printf("LatestRequestWorker: an exception does not kill the worker\n");
    LatestRequestWorker<int, int> w([](const int& r, int& out) {
        if (r == 2) throw 42;
        out = r * 10;
    });
    const uint64_t failingId = w.post(2);   // ids count posts: this is the first post, so its id is 1
    waitUntil([&] { return !w.busy(); });
    uint64_t id = 0;
    int value = -1;
    const bool got = w.tryTake(id, value);
    check(got && id == failingId, "the failed request still produces an (empty) answer");
    const uint64_t okId = w.post(3);
    waitUntil([&] { return !w.busy(); });
    check(w.tryTake(id, value) && id == okId && value == 30, "the next request is processed normally");
}

void testShutdown() {
    std::printf("LatestRequestWorker: shutdown\n");
    {
        const auto t0 = Clock::now();
        {
            LatestRequestWorker<int, int> idle([](const int&, int&) {});
        }
        check(msSince(t0) < 500, "destroying an idle worker is quick");
    }
    {
        std::atomic<bool> finished{false};
        const auto t0 = Clock::now();
        {
            LatestRequestWorker<int, int> busy([&](const int&, int&) {
                sleepMs(200);
                finished = true;
            });
            busy.post(1);
            sleepMs(40);   // it is computing now
        }
        const double ms = msSince(t0);
        check(finished.load(), "destroying a busy worker waits for the running request");
        check(ms < 3000, "...and does not hang (" + std::to_string(static_cast<int>(ms)) + " ms)");
    }
    {
        LatestRequestWorker<int, int> w([](const int& r, int& out) { out = r; });
        w.stop();
        w.stop();
        check(true, "stop() twice is harmless");
    }
}

void testStress() {
    std::printf("LatestRequestWorker: stress\n");
    {
        std::atomic<int> computed{0};
        LatestRequestWorker<int, int> w([&](const int& r, int& out) {
            ++computed;
            out = r;
        });
        for (int i = 0; i < 3000; ++i) w.post(i);
        check(waitUntil([&] { return !w.busy(); }), "idle after 3000 posts");
        uint64_t id = 0;
        int value = 0;
        check(w.tryTake(id, value) && id == w.lastPostedId() && id == 3000, "the final answer is for the last request");
        check(computed.load() >= 1 && computed.load() <= 3000, "computed " + std::to_string(computed.load()) + " of 3000 posted");
    }
    {
        LatestRequestWorker<int, int> w([](const int& r, int& out) { out = r; });
        std::vector<std::thread> posters;
        for (int t = 0; t < 4; ++t)
            posters.emplace_back([&] {
                for (int i = 0; i < 500; ++i) w.post(i);
            });
        for (std::thread& t : posters) t.join();
        check(waitUntil([&] { return !w.busy(); }), "idle after 4 threads posted 500 each");
        uint64_t id = 0;
        int value = 0;
        check(w.tryTake(id, value) && id == w.lastPostedId() && w.lastPostedId() == 2000,
              "ids stay unique under concurrent posting (last id 2000)");
    }
}

void testBackgroundJob() {
    std::printf("BackgroundJob\n");
    {
        BackgroundJob job;
        std::atomic<int> wakes{0};
        std::atomic<bool> release{false};
        const bool started = job.start([&](const std::atomic<bool>&) {
            while (!release.load()) sleepMs(2);
        }, [&] { ++wakes; });
        check(started && job.running(), "start() runs the job");
        check(!job.joinIfFinished(), "joinIfFinished() is false while it runs");
        check(!job.start([](const std::atomic<bool>&) {}), "a second start() is refused while the first is not joined");
        release = true;
        check(waitUntil([&] { return !job.running(); }), "running() becomes false when the job returns");
        check(wakes.load() == 1, "wake() was called once");
        check(job.joinIfFinished(), "joinIfFinished() joins the finished job");
        check(job.start([](const std::atomic<bool>&) {}), "a new job can start after joining");
        job.join();
    }
    {
        BackgroundJob job;
        std::atomic<bool> sawCancel{false};
        job.start([&](const std::atomic<bool>& cancel) {
            while (!cancel.load()) sleepMs(2);
            sawCancel = true;
        });
        sleepMs(30);
        check(!job.cancelRequested(), "no cancel yet");
        job.requestCancel();
        check(job.cancelRequested(), "cancelRequested() is true after requestCancel()");
        job.join();
        check(sawCancel.load() && !job.running(), "the job saw the cancel flag and finished");
        check(job.start([&](const std::atomic<bool>& cancel) { sawCancel = cancel.load(); }) && (job.join(), !sawCancel.load()),
              "the cancel flag is cleared for the next job");
    }
    {
        BackgroundJob job;
        job.start([](const std::atomic<bool>&) { throw 1; });
        check(waitUntil([&] { return !job.running(); }) && job.joinIfFinished(), "an exception in the job is contained");
    }
    {
        std::atomic<bool> sawCancel{false};
        {
            BackgroundJob job;
            job.start([&](const std::atomic<bool>& cancel) {
                while (!cancel.load()) sleepMs(2);
                sawCancel = true;
            });
            sleepMs(20);
        }   // destructor: request cancel + join
        check(sawCancel.load(), "destroying a running job cancels it and waits");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    testCoalescing();
    testNewestResultOnly();
    testCancelPending();
    testWake();
    testException();
    testShutdown();
    testStress();
    testBackgroundJob();
    std::printf("%s (%d failed check%s)\n", failures == 0 ? "WORKER TESTS PASSED" : "WORKER TESTS FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
