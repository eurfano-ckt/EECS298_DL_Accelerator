// Native (g++/clang) stand-in for Vitis HLS <hls_stream.h>, used ONLY by dataflow/scripts/build_native.sh
// (-I dataflow/native -DDF_NATIVE). Vitis csim/csynth never see this file and use the real header.
//
// Two modes, picked at run time by the testbench:
//   sequential (default): dataflow processes run one after another to completion, streams are unbounded.
//                         Same semantics as Vitis C simulation. Fast; used for numerical checks.
//   threaded:             every process runs in its own thread and every stream is BOUNDED to the depth
//                         declared in the code (hls::stream<T, DEPTH>, default 2 like Vitis). Reads block
//                         on empty, writes block on full. If all live processes are blocked -> deadlock,
//                         reported with the state of every blocked stream.
//
// Why the threaded mode is meaningful: processes with blocking reads/writes on bounded FIFOs form a
// Kahn process network (a bounded FIFO = a data channel + a reverse "credit" channel). Such networks are
// determinate, so WHETHER the design deadlocks depends only on the FIFO depths and on each process's
// order of stream accesses, never on timing. The hardware has the same access order, so a depth that
// deadlocks here deadlocks in RTL, and one that passes here can't deadlock in RTL for that reason.
// (Throughput is a different question: a deadlock-free depth can still cause stalls.)
#pragma once
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace df_native {

struct Deadlock {};

struct StreamBase {
    std::string name;
    int depth = 2;
    bool reader_blocked = false, writer_blocked = false;
    std::condition_variable cv;
    virtual size_t occupancy() const = 0;
    virtual ~StreamBase() {}
};

struct State {
    std::mutex m;
    bool threaded = false;
    int active = 0, blocked = 0;
    bool deadlock = false;
    std::string report;                         // filled when a deadlock is detected
    std::map<std::string, int> depth_override;  // stream name -> depth (FIFO-size search)
    std::set<StreamBase *> live;
};
inline State &st() { static State s; return s; }

// Call with st().m held.
inline void declare_deadlock() {
    State &S = st();
    if (S.deadlock) return;
    S.deadlock = true;
    S.report.clear();
    for (StreamBase *s : S.live)
        if (s->reader_blocked || s->writer_blocked) {
            char buf[256];
            snprintf(buf, sizeof buf, "    %-12s depth %6d  occupancy %6zu  %s\n", s->name.c_str(), s->depth,
                     s->occupancy(), s->reader_blocked ? "reader blocked (empty)" : "writer blocked (full)");
            S.report += buf;
        }
    for (StreamBase *s : S.live) s->cv.notify_all();
}

// Block the calling process on stream s until the other side wakes it. Call with lock held.
// The waker (wake_other) clears the flag and decrements `blocked` itself, at the moment it makes this
// thread runnable. (Decrementing here, after re-acquiring the lock, would count woken-but-not-yet-running
// threads as blocked and report false deadlocks.) Every stream has exactly one reader and one writer.
inline void block_on(StreamBase *s, std::unique_lock<std::mutex> &lk, bool is_reader) {
    State &S = st();
    if (S.deadlock) throw Deadlock();
    bool &flag = is_reader ? s->reader_blocked : s->writer_blocked;
    flag = true;
    S.blocked++;
    if (S.blocked == S.active) declare_deadlock();
    while (flag && !S.deadlock) s->cv.wait(lk);
    if (S.deadlock) throw Deadlock();
}

// After a write (wake the reader) or a read (wake the writer). Call with lock held.
inline void wake_other(StreamBase *s, bool wake_reader) {
    bool &flag = wake_reader ? s->reader_blocked : s->writer_blocked;
    if (flag) {
        flag = false;
        st().blocked--;
        s->cv.notify_all();
    }
}

// Runs dataflow processes: inline (sequential mode) or one thread each (threaded mode).
// Threaded: processes are only collected by run(); join() counts them ALL as active first and then starts
// them, so an early process blocking on a full FIFO is never mistaken for a deadlock while its consumers
// haven't been started yet.
class ProcGroup {
    std::vector<std::function<void()>> procs_;
public:
    template <typename F> void run(F f) {
        if (!st().threaded) { f(); return; }
        procs_.emplace_back(f);
    }
    void join() {
        if (procs_.empty()) return;
        State &S = st();
        { std::lock_guard<std::mutex> g(S.m); S.active += (int)procs_.size(); }
        std::vector<std::thread> threads;
        for (auto &f : procs_)
            threads.emplace_back([f]() {
                try { f(); } catch (Deadlock &) {}
                State &S2 = st();
                std::lock_guard<std::mutex> g(S2.m);
                S2.active--;
                if (S2.active > 0 && S2.blocked == S2.active) declare_deadlock();
            });
        for (auto &t : threads) t.join();
        procs_.clear();
    }
    ~ProcGroup() { join(); }
};

inline void reset(bool threaded) {
    State &S = st();
    std::lock_guard<std::mutex> g(S.m);
    S.threaded = threaded; S.active = 0; S.blocked = 0; S.deadlock = false; S.report.clear();
}

}  // namespace df_native

namespace hls {

template <typename T, int DEPTH = 0> class stream;

template <typename T> class stream<T, 0> : public df_native::StreamBase {
    std::deque<T> q_;
public:
    explicit stream(const char *name = "unnamed", int depth = 2) {
        this->name = name;
        auto &S = df_native::st();
        std::lock_guard<std::mutex> g(S.m);
        auto it = S.depth_override.find(this->name);
        this->depth = (it != S.depth_override.end()) ? it->second : depth;
        S.live.insert(this);
    }
    ~stream() {
        auto &S = df_native::st();
        std::lock_guard<std::mutex> g(S.m);
        S.live.erase(this);
        if (!q_.empty() && !S.deadlock)
            printf("WARNING: hls::stream '%s' destroyed with %zu unread values\n", this->name.c_str(), q_.size());
    }
    stream(const stream &) = delete;
    stream &operator=(const stream &) = delete;

    size_t occupancy() const override { return q_.size(); }

    void write(const T &v) {
        auto &S = df_native::st();
        std::unique_lock<std::mutex> lk(S.m);
        if (S.threaded)
            while ((int)q_.size() >= this->depth) df_native::block_on(this, lk, false);
        q_.push_back(v);
        df_native::wake_other(this, true);
    }
    T read() {
        auto &S = df_native::st();
        std::unique_lock<std::mutex> lk(S.m);
        if (S.threaded) {
            while (q_.empty()) df_native::block_on(this, lk, true);
        } else if (q_.empty()) {
            printf("ERROR: read from empty hls::stream '%s' (sequential mode)\n", this->name.c_str());
            throw df_native::Deadlock();
        }
        T v = q_.front();
        q_.pop_front();
        df_native::wake_other(this, false);
        return v;
    }
    void read(T &v) { v = read(); }
    void operator<<(const T &v) { write(v); }
    void operator>>(T &v) { v = read(); }
    bool empty() { std::lock_guard<std::mutex> g(df_native::st().m); return q_.empty(); }
    bool full() { std::lock_guard<std::mutex> g(df_native::st().m); return (int)q_.size() >= this->depth; }
    size_t size() { std::lock_guard<std::mutex> g(df_native::st().m); return q_.size(); }
};

// hls::stream<T, DEPTH>: same object, DEPTH as its FIFO depth (as in Vitis HLS 2020.2+).
template <typename T, int DEPTH> class stream : public stream<T, 0> {
public:
    explicit stream(const char *name = "unnamed") : stream<T, 0>(name, DEPTH) {}
};

}  // namespace hls
