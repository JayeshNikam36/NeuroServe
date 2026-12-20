#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "neuroserve/core/kv_memory.hpp"
#include "neuroserve/core/decision_log.hpp"
#include "neuroserve/core/inference_backend.hpp"
#include "neuroserve/core/latency_histogram.hpp"
#include "neuroserve/core/telemetry.hpp"
#include "neuroserve/core/request.hpp"
#include "neuroserve/core/scheduler.hpp"

namespace neuroserve::core {

// What a caller asks for.
struct GenerationParams {
    std::vector<TokenId> prompt;
    int max_new_tokens = 16;
    std::vector<TokenId> stop_token_ids;  // generation ends on (and includes) the first of these
    std::string client_request_id;        // caller's id (e.g. HTTP X-Request-ID), only for logs
    int priority = kNormalPriority;       // 0 low, 1 normal, 2 high; used by the "priority" policy
    bool stream = false;                  // tokens can be read while it runs (RequestHandle::read_tokens)
};

enum class FinishReason : std::uint8_t { kStop, kLength };
std::string_view to_string(FinishReason reason) noexcept;

// What a caller gets back when the request completes.
struct GenerationResult {
    std::string request_id;
    std::vector<TokenId> tokens;  // generated tokens, including the stop token if one was hit
    FinishReason finish_reason = FinishReason::kLength;
    int prompt_tokens = 0;
    double queue_ms = 0.0;  // first QUEUED -> ADMITTED
    double ttft_ms = 0.0;   // RECEIVED -> first token (time to first token)
    double e2e_ms = 0.0;    // RECEIVED -> COMPLETED
    double itl_ms = 0.0;      // mean inter-token latency: time between consecutive new tokens (0 with < 2)
    double max_itl_ms = 0.0;  // the longest gap between two new tokens (a preemption shows up here)
};

// The request was cancelled because the engine is stopping, or submit() was called after stop().
class EngineStopped : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The request was cancelled by EngineLoop::cancel_request (e.g. the client disconnected).
class RequestCancelled : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// submit() refused the request: max_queue requests are already waiting. Retry later.
class QueueFull : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The request waited longer than queue_timeout_ms without being admitted and was REJECTED.
class QueueTimeout : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The caller's side of one request. Copyable; all copies refer to the same request.
class RequestHandle {
public:
    struct State;  // shared with the engine thread; defined in engine_loop.cpp

    explicit RequestHandle(std::shared_ptr<State> state);

    const std::string& id() const noexcept;

    // Waits up to `timeout`; true once the request has finished (successfully or not).
    bool wait_for(std::chrono::milliseconds timeout) const;

    // Blocks until the request finishes. Returns the result, or rethrows the request's error
    // (the backend's exception for FAILED, EngineStopped for CANCELLED).
    GenerationResult wait() const;

    // Streaming (GenerationParams::stream). Waits up to `timeout` for tokens not read yet and
    // returns them in order (none if the timeout passed first). `finished` is true once the request
    // has finished and every token has been read; wait() then returns the result or rethrows the
    // error. Each token is returned once, even if a preemption makes the engine generate it again.
    // Meant for one reader per request. Throws std::logic_error for a request without stream.
    struct TokenBatch {
        std::vector<TokenId> tokens;
        bool finished = false;
    };
    TokenBatch read_tokens(std::chrono::milliseconds timeout) const;

private:
    std::shared_ptr<State> state_;
};

// What one engine step did (for the on_step hook, tests and metrics).
struct StepStats {
    std::size_t prefill_requests = 0;  // requests admitted and prefilled in this step
    int prefill_tokens = 0;            // their prompt tokens
    int decode_tokens = 0;             // one per request decoded in this step
    std::size_t preempted = 0;
};

// One engine step's time, split by phase (docs/profiling.md). Host clock: the backend's prefill and
// decode calls return their tokens to the host, so their time includes the GPU work they launch
// and wait for.
struct StepRecord {
    double start_ms = 0.0;         // since the profile was reset
    double housekeeping_ms = 0.0;  // cancellations, queue timeouts, the backend's free pages, own pages
    double schedule_ms = 0.0;      // the policy's decision, the loop's checks and the explanations
    double preempt_ms = 0.0;       // releasing the preempted requests' sequences
    double prefill_ms = 0.0;       // the backend's prefill calls (one per admitted request)
    double decode_ms = 0.0;        // the backend's batched decode call
    double host_ms = 0.0;          // the rest on the host: sequences, tokens, streams, completions, stats
    double invariants_ms = 0.0;    // check_invariants
    double total_ms = 0.0;         // the whole step: the sum of the above
    int prefill_requests = 0;
    int prefill_tokens = 0;        // prompt (and resumed) tokens prefilled
    int decode_batch = 0;          // sequences decoded
};

// Every step since the last reset_step_profile(): totals, and the newest steps one by one.
struct StepProfile {
    double elapsed_ms = 0.0;     // since the reset
    double idle_ms = 0.0;        // the engine thread waiting for work
    std::uint64_t steps = 0;     // steps taken (with or without work)
    std::uint64_t busy_steps = 0;  // steps that prefilled or decoded
    StepRecord totals;           // per-phase sums over all steps (start_ms unused)
    std::vector<StepRecord> records;  // the newest steps, oldest first; up to step_profile_capacity
    std::uint64_t dropped = 0;   // older steps whose records were overwritten
};

// Whether EngineLoopOptions::check_invariants is on by default: the NS_CHECK_INVARIANTS build
// option (CMake), on unless turned off for a release build.
#ifdef NS_CHECK_INVARIANTS
inline constexpr bool kCheckInvariantsByDefault = true;
#else
inline constexpr bool kCheckInvariantsByDefault = false;
#endif

struct EngineLoopOptions {
    int max_batch = 8;             // most sequences in one decode step
    int max_batch_tokens = 512;    // most tokens one step processes (prefill + decode); see scheduler.hpp
    // Chunked prefill (Day 52): at most this many of one request's prefill tokens per step; a longer
    // prompt continues in the next steps from its cached offset while the running requests keep
    // decoding. 0 = a prompt is prefilled in one step. Needs a backend that supports it
    // (InferenceBackend::supports_chunked_prefill); otherwise prompts are prefilled whole.
    int prefill_chunk_tokens = 0;
    // Mixed steps (Day 53): a step's prefills and decodes go to the backend in one call
    // (InferenceBackend::mixed_step), which a backend that supports it runs as one forward pass.
    // false = two calls, prefill then decode.
    bool mixed_steps = true;
    KvAdmission admission = KvAdmission::kOnDemand;  // how much KV memory a request needs to start (kv_memory.hpp)
    std::string policy = "fcfs";   // scheduling policy by name (see make_policy)
    PolicyOptions policy_options{};  // settings for the policy named in `policy`
    int max_queue = 1024;          // most requests waiting in the queue; submit() throws QueueFull beyond it
    int queue_timeout_ms = 0;      // a request not admitted within this time is REJECTED (QueueTimeout); 0 = never
    int decision_log_capacity = 4096;  // explanations kept for decisions() (the newest; older ones are dropped)
    // After every step, check the KV bookkeeping (docs/kv-cache.md, "Invariants"): the backend's own
    // (the block manager's I1-I6, engine vs manager) and the loop's view against the backend's
    // (I11, I12). A violation stops the engine loudly: corrupted KV state must not keep serving.
    bool check_invariants = kCheckInvariantsByDefault;
    // Called on the engine thread after every step that did work. Must be fast and must not throw.
    std::function<void(const StepStats&)> on_step{};
    // Steps whose records step_profile() keeps (the newest); 0 keeps only the totals.
    int step_profile_capacity = 8192;
    // Telemetry (Day 66, docs/telemetry.md): the engine thread reports every step, every gap
    // between tokens and every finished request into a lock-free ring; a collector thread drains it
    // once per interval into windows (telemetry()). enabled = false: no collector, no events.
    TelemetryOptions telemetry{};
};

// Latency of completed requests (queue, TTFT, e2e: one sample per request) and of every gap
// between two new tokens (ITL: one sample per token after the first). A consistent snapshot.
struct LatencyStats {
    LatencySummary queue_ms;
    LatencySummary ttft_ms;
    LatencySummary itl_ms;
    LatencySummary e2e_ms;
};

// Counters for monitoring and tests. A consistent snapshot, safe to read from any thread.
struct EngineLoopStats {
    std::uint64_t submitted = 0;  // accepted into the queue
    std::uint64_t rejected = 0;   // refused by submit() (invalid, queue full, or engine stopped)
    std::uint64_t timed_out = 0;  // REJECTED after waiting longer than queue_timeout_ms
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t preemptions = 0;  // times a running request was preempted (it resumes from its tokens)
    std::uint64_t decode_steps = 0;
    std::uint64_t mixed_steps = 0;  // steps whose prefills and decode went to the backend in one mixed pass
    std::uint64_t prefill_tokens = 0;  // prompt tokens processed (including restarts after preemption)
    std::uint64_t decode_tokens = 0;
    int max_step_tokens = 0;           // most tokens any single step processed
    std::size_t pending = 0;         // waiting in the queue
    std::size_t active = 0;          // admitted and generating
    std::size_t max_batch_seen = 0;  // largest decode batch so far
};

// Runs generation for many requests on one dedicated engine thread.
//
//   caller threads ── submit() ──► pending queue ──► engine thread: admit ► prefill ► decode steps
//   caller threads ◄── RequestHandle::wait() ◄──────── result / error per request
//
// Only the engine thread touches the backend. Callers only enqueue and wait.
// Each step decodes all active requests together (one decode_step call for the whole batch),
// and a request finishes on the step that produces its stop token or its last allowed token.
// Logs one JSON line per finished request (logger "neuroserve.engine"); never logs token ids.
// A step prefills the requests admitted in it and decodes one token for every request that was
// already running; its token count is bounded by max_batch_tokens.
// KV pages are allocated on demand as requests grow. Once per step a SchedulingPolicy
// (scheduler.hpp) decides which running requests to preempt when the batch cannot grow, and which
// queued requests to admit; the loop checks each decision and applies it. A preempted request
// frees its pages, goes back to the front of the queue and later restarts from its prompt
// (usually regenerating the same tokens: decoding is deterministic, not batch-invariant; ADR-0006).
class EngineLoop {
public:
    // Starts the engine thread. The backend must outlive the loop. Without an explicit `policy`,
    // the one named in options.policy is created (std::invalid_argument for an unknown name).
    explicit EngineLoop(InferenceBackend& backend, EngineLoopOptions options = {},
                        std::unique_ptr<SchedulingPolicy> policy = nullptr);
    ~EngineLoop();  // stop()

    EngineLoop(const EngineLoop&) = delete;
    EngineLoop& operator=(const EngineLoop&) = delete;

    // Thread-safe. Validates and enqueues; never waits for generation.
    // Throws std::invalid_argument for a bad request and EngineStopped after stop().
    RequestHandle submit(GenerationParams params);

    // Thread-safe. Cancels one request by its id (ns-...): at the start of the next engine step it
    // leaves the queue or the running batch, its sequence and KV pages are freed, and its caller gets
    // RequestCancelled (a stream ends after the tokens generated so far). Returns false if no
    // unfinished request has this id.
    bool cancel_request(const std::string& request_id);

    // Thread-safe and idempotent. Cancels queued and running requests, then joins the engine thread.
    void stop();
    bool stop_requested() const;

    EngineLoopStats stats() const;

    // Thread-safe. Latency percentiles since the engine started (fixed-bucket histograms).
    LatencyStats latency() const;

    // Thread-safe. Why requests were admitted, deferred, rejected or preempted: up to `limit`
    // explanations newer than `since` (0 = from the oldest kept), oldest first.
    DecisionPage decisions(std::uint64_t since, std::size_t limit) const;

    // Thread-safe. Name of the policy currently deciding.
    std::string policy_name() const;

    // Thread-safe. Replaces the scheduling policy from the next engine step on (for A/B comparisons
    // on a running engine). Requests already admitted are not affected.
    void set_policy(std::unique_ptr<SchedulingPolicy> policy);

    // KV-cache usage as of the engine thread's last change. Safe from any thread; up to date for a
    // request's pages by the time its wait() returns.
    KvCacheStats kv_stats() const;

    // Thread-safe. Where the engine thread's time went since the last reset (or the start), by
    // phase; with `with_records`, each of the newest steps too (docs/profiling.md).
    StepProfile step_profile(bool with_records) const;
    // Thread-safe. Starts a new profile: totals to zero, records dropped.
    void reset_step_profile();

    // Thread-safe. The telemetry's windows and totals as of its last interval; collect_now drains
    // the engine's ring and closes a window first (tests, and readers that cannot wait an interval).
    TelemetrySnapshot telemetry(bool collect_now = false) const;

private:
    struct Entry;
    using EntryPtr = std::unique_ptr<Entry>;

    void validate(const GenerationParams& params) const;
    int pages_for_tokens(long long tokens) const noexcept;  // KV pages that hold this many tokens

    // Engine thread only.
    void run() noexcept;
    void loop();
    void apply_cancellations();
    void expire_queued();  // queue_timeout_ms: reject requests that waited too long for admission
    void schedule_locked(int free_pages, std::vector<EntryPtr>& admitted, std::vector<EntryPtr>& preempted);
    void preempt(std::vector<EntryPtr> victims);
    // A step's backend work, in three parts: the prefills (the next chunk of every running request
    // still prefilling, then the requests admitted in this step), the decode (the running requests
    // that are not prefilling), and one backend call for both, or two (run_step). Finishing leaves
    // null slots in active_, erased once both are done.
    struct PrefillPlan;
    struct DecodePlan;
    PrefillPlan plan_prefill(std::vector<EntryPtr> admitted);
    DecodePlan plan_decode();
    void run_step(PrefillPlan& prefill, DecodePlan& decode);
    void finish_prefill(PrefillPlan& prefill, std::vector<EntryPtr>& joining);  // each that fails fails alone
    void finish_decode(DecodePlan& decode);  // a failed decode fails its whole batch
    // Chunked prefill: this step's chunk for every request still prefilling (Entry::next_chunk),
    // within the step's token budget. Returns the tokens they add beyond one per request.
    long long plan_chunks_locked();
    bool append_token(Entry& entry, TokenId token);
    void publish_token(Entry& entry, TokenId token);  // stream: hand a new token to the reader
    void flush_itl_samples_locked();  // itl_samples_ -> itl_hist_; caller holds mu_
    // Decision log; caller holds mu_.
    void explain_locked(const SchedulerInput& input, const ScheduleDecision& decision);
    void record_locked(const Entry& entry, DecisionAction action, std::string reason,
                       std::vector<std::pair<std::string, std::int64_t>> numbers);
    void complete(EntryPtr entry) noexcept;
    void fail(EntryPtr entry, std::exception_ptr error) noexcept;
    void cancel(Entry& entry, std::exception_ptr error) noexcept;
    void reject(Entry& entry, std::exception_ptr error) noexcept;  // a queued request that was never admitted
    void release(Entry& entry) noexcept;
    void cancel_all() noexcept;
    void refresh_kv_snapshot() noexcept;
    void refresh_own_pages();  // each running request's exclusive pages, for this step's decision
    void check_kv_bookkeeping() const;  // options_.check_invariants; throws KvInvariantViolation
    // Adds one step to the profile; caller holds mu_.
    void record_step_locked(std::chrono::steady_clock::time_point waited_from,
                            std::chrono::steady_clock::time_point started, StepRecord record);

    InferenceBackend& backend_;
    const EngineLoopOptions options_;
    const ModelInfo model_info_;
    std::unique_ptr<SchedulingPolicy> policy_;  // used only on the engine thread (swapped under mu_)
    int page_size_ = 0;
    int total_pages_ = 0;
    int max_sequence_tokens_ = 0;
    RequestIdGenerator ids_;

    mutable std::mutex mu_;  // guards everything down to stats_
    std::condition_variable cv_;
    bool stop_ = false;
    std::uint64_t next_order_ = 0;  // arrival order of submitted requests
    std::unique_ptr<SchedulingPolicy> next_policy_;  // set_policy(): taken at the next step
    std::string policy_name_;
    std::unordered_set<std::string> unfinished_;      // ids of submitted requests not finished yet
    DecisionLog decision_log_;  // guarded by mu_
    std::uint64_t step_ = 0;    // scheduling passes so far (the "step" of an explanation)
    LatencyHistogram queue_hist_;  // guarded by mu_, like the stats
    LatencyHistogram ttft_hist_;
    LatencyHistogram itl_hist_;
    LatencyHistogram e2e_hist_;
    std::vector<double> itl_samples_;  // engine thread only: gaps of this step, added to itl_hist_ under mu_
    std::unordered_set<std::string> cancel_requests_;  // cancel_request(): applied at the next step
    std::deque<EntryPtr> pending_;
    EngineLoopStats stats_;
    KvCacheStats kv_snapshot_;

    std::vector<EntryPtr> active_;  // engine thread only; in admission order (prefilling ones too)
    int chunk_tokens_ = 0;          // options_.prefill_chunk_tokens if the backend supports it, else 0
    bool mixed_ = false;            // options_.mixed_steps and the backend supports them

    // Step profile. Guarded by mu_, except the two backend-call timers, which the engine thread
    // alone uses within one step.
    std::chrono::steady_clock::time_point profile_origin_ = std::chrono::steady_clock::now();
    StepProfile profile_;          // totals and counters; records live in profile_ring_
    std::vector<StepRecord> profile_ring_;
    std::size_t profile_next_ = 0;  // where the next record goes once the ring is full
    double step_prefill_ms_ = 0.0;  // engine thread only: this step's backend prefill calls
    double step_decode_ms_ = 0.0;   // engine thread only: this step's backend decode call

    // Telemetry: the collector, and the engine thread's producer (null when disabled). emit()
    // only from the engine thread: the ring has one producer.
    std::unique_ptr<Telemetry> telemetry_;
    std::shared_ptr<TelemetryProducer> producer_;
    void emit_request_done(const Entry& entry, TelemetryEvent::Outcome outcome, double queue_ms, double ttft_ms,
                           double e2e_ms, std::size_t generated) noexcept;

    std::mutex join_mu_;
    std::thread thread_;  // last member: started after everything above is initialised
};

}  // namespace neuroserve::core
