// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// rokaiko-lb-run: drive the LittleBit engine (LB-1 CPU reference, LB-2 Metal, LB-9 Vulkan).
//
//   rokaiko-lb-run --model model.gguf [--backend metal|vulkan|cpu]
//   rokaiko-lb-run --model model.safetensors --vocab vocab.gguf [--backend metal|vulkan|cpu]
//       (--chat TEXT | --text TEXT | --tokens 1,2,3)
//       [--greedy N] [--dump out.json] [--threads T] [--ctx C]
//   rokaiko-lb-run --model ... --vocab ... --ppl wiki.test.raw [--ctx 2048] [--chunks K]
//   rokaiko-lb-run --model ... --vocab ... (--chat TEXT | --prompt-file F) --bench REPS
//       [--warmup W] [--max-tokens 128]
//   rokaiko-lb-run --model ... --score fixtures.json
//
// --score (LB-4) reads a JSON array of {"id", "prompt", "solution"} items.
// For each, the prompt goes through the chat template and the reference
// solution is appended as the assistant's reply; the whole sequence runs
// teacher-forced and the solution's tokens are scored. Prints per item and in
// total: the negative log-likelihood per token, its exponential (solution
// perplexity) and the share of tokens where the greedy choice equals the
// reference (top-1 accuracy).
//
// --bench prints JSON: load time, the first prefill after load (it includes
// paging the mapped weights in), then per repetition the prefill and a fixed
// 128-token greedy decode, plus resident and footprint memory at the end.
// --prompt-file reads the chat message from a file.
// The default backend is metal where built, else cpu; vulkan needs a build with
// LB_VULKAN and a Vulkan 1.2 device. --threads applies to the CPU backend and to
// the perplexity log-softmax loop.
// --model takes a LittleBit GGUF (docs/LITTLEBIT-GGUF.md) or an HF LittleBit
// safetensors file. Tokenization and the chat template come from llama.cpp,
// loading a vocab-only GGUF: for a LittleBit GGUF it is derived from the
// model's own tokenizer keys and cached (~/Library/Caches/rokaiko/littlebit);
// for safetensors, give --vocab (scripts/make_vocab_gguf.py). Greedy
// generation ignores EOS so fixture lengths are fixed. --dump writes the
// prompt and generated ids plus, for every position of the teacher-forced
// sequence, the top-16 logits and the logsumexp, for comparison with the
// NumPy reference.

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
// After windows.h.
#include <psapi.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "lb_gguf.hpp"
#include "lb_platform.hpp"
#if defined(LB_HAVE_METAL)
#include "lb_metal.hpp"
#endif
#if defined(LB_HAVE_VULKAN)
#include "lb_vulkan.hpp"
#endif
#include "lb_model.hpp"
#include "llama.h"

// The release version, set by CMake.
#if !defined(LB_VERSION)
#define LB_VERSION "dev"
#endif

using namespace rokaiko::lb;
using json = nlohmann::ordered_json;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int32_t> tokenize(const llama_vocab * vocab, const std::string & text, bool parse_special) {
    std::vector<int32_t> out(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(),
                           static_cast<int32_t>(out.size()), false, parse_special);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(),
                           static_cast<int32_t>(out.size()), false, parse_special);
    }
    out.resize(std::max(n, 0));
    return out;
}

std::string piece(const llama_vocab * vocab, int32_t t) {
    if (!vocab) return " " + std::to_string(t);
    char buf[256];
    int  n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true);
    return n > 0 ? std::string(buf, n) : std::string();
}

json position_record(const float * lg, int n_vocab) {
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    double mx = lg[idx[0]], s = 0;
    for (int i = 0; i < n_vocab; i++) s += std::exp(static_cast<double>(lg[i]) - mx);
    json top = json::array();
    for (int i = 0; i < 16; i++) top.push_back({idx[i], lg[idx[i]]});
    return {{"top", top}, {"lse", mx + std::log(s)}};
}

std::unique_ptr<Engine> load_engine(const std::string & backend, const std::string & path, int threads, int ctx,
                                    std::string & err) {
    if (backend == "cpu") return Model::load(path, threads, ctx, err);
#if defined(LB_HAVE_METAL)
    if (backend == "metal") return MetalModel::load(path, ctx, err);
#endif
#if defined(LB_HAVE_VULKAN)
    if (backend == "vulkan") return VulkanModel::load(path, ctx, err);
#endif
    (void) ctx;
    if (backend == "metal" || backend == "vulkan") err = "this build has no " + backend + " backend";
    else err = "unknown backend " + backend + " (metal, vulkan or cpu)";
    return nullptr;
}

// "tensor" or "simdgroup" for Metal; the device for Vulkan; for the CPU backend,
// its SIMD and GEMM ("cpu neon/accelerate").
const char * prefill_kernels(Engine * e) {
#if defined(LB_HAVE_METAL)
    if (auto * mm = dynamic_cast<MetalModel *>(e)) return mm->prefill_kernels();
#endif
#if defined(LB_HAVE_VULKAN)
    if (auto * vm = dynamic_cast<VulkanModel *>(e)) {
        static std::string s;
        s = "vulkan " + vm->prefill_path() + " on " + vm->device_name();
        return s.c_str();
    }
#endif
    (void) e;
    static const std::string cpu = std::string("cpu ") + simd_name() + "/" + gemm_name();
    return cpu.c_str();
}

#if defined(LB_HAVE_METAL)
constexpr const char * kDefaultBackend = "metal";
#else
constexpr const char * kDefaultBackend = "cpu";
#endif

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

// Resident set and physical footprint (the figure Activity Monitor shows as Memory).
// Windows: working set, and private bytes as the footprint.
std::pair<int64_t, int64_t> memory_now() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc)))
        return {0, 0};
    return {static_cast<int64_t>(pmc.WorkingSetSize), static_cast<int64_t>(pmc.PrivateUsage)};
#elif !defined(__APPLE__)
    long          pages = 0, rss = 0;  // /proc/self/statm: size resident ...; no footprint figure, so RSS twice
    std::ifstream f("/proc/self/statm");
    if (!(f >> pages >> rss)) return {0, 0};
    const int64_t b = static_cast<int64_t>(rss) * sysconf(_SC_PAGESIZE);
    return {b, b};
#else
    task_vm_info_data_t    info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return {0, 0};
    return {static_cast<int64_t>(info.resident_size), static_cast<int64_t>(info.phys_footprint)};
#endif
}

int argmax(const float * lg, int n) {
    return static_cast<int>(std::max_element(lg, lg + n) - lg);
}

// The test text joined the way Hugging Face's wikitext-2-raw-v1 rows are joined
// ("\n\n".join(rows)); rows are the raw file's lines, blank lines as "".
std::string wikitext_join(const std::string & raw) {
    std::vector<std::string> rows;
    std::stringstream        ss(raw);
    std::string              line;
    while (std::getline(ss, line)) {
        const bool blank = line.find_first_not_of(' ') == std::string::npos;
        rows.push_back(blank ? std::string() : line + "\n");
    }
    std::string out;
    for (size_t i = 0; i < rows.size(); i++) out += (i ? "\n\n" : "") + rows[i];
    return out;
}

const char * const kHelp =
    "rokaiko-lb-run runs LittleBit models (not ordinary GGUF files).\n"
    "\n"
    "  rokaiko-lb-run --model model.gguf --chat \"Write a haiku.\" --greedy 64\n"
    "\n"
    "Input (one of):\n"
    "  --chat TEXT         a message, formatted with the model's chat template\n"
    "  --prompt-file F     the same, read from a file (with --bench)\n"
    "  --text TEXT         plain text\n"
    "  --tokens 1,2,3      token ids\n"
    "  --ppl FILE          measure perplexity on a text file [--chunks K]\n"
    "  --score FILE        score reference solutions from a JSON file\n"
    "\n"
    "Options:\n"
    "  --model FILE        LittleBit GGUF, or a LittleBit model.safetensors with --vocab\n"
    "  --vocab FILE        vocab-only GGUF (needed for safetensors)\n"
    "  --backend NAME      "
#if defined(LB_HAVE_METAL)
    "metal, "
#endif
#if defined(LB_HAVE_VULKAN)
    "vulkan, "
#endif
    "cpu\n"
    "  --greedy N          generate N tokens\n"
    "  --ctx C             context length\n"
    "  --threads T         CPU threads (default 8)\n"
    "  --bench REPS        print timings as JSON [--warmup W] [--max-tokens N]\n"
    "  --dump FILE         write token ids and top logits as JSON\n"
    "  --version, --help\n";

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path, vocab_path, chat, text, tokens_arg, dump, ppl_path, backend = kDefaultBackend;
    int         greedy = 0, threads = 8, ctx = 0, chunks = 0, bench = 0, warmup = 1, max_tokens = 128;
    std::string prompt_file, score_path;
    for (int i = 1; i < argc; i++) {
        std::string a    = argv[i];
        auto        next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--vocab") vocab_path = next();
        else if (a == "--chat") chat = next();
        else if (a == "--text") text = next();
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--greedy") greedy = std::stoi(next());
        else if (a == "--dump") dump = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--ppl") ppl_path = next();
        else if (a == "--chunks") chunks = std::stoi(next());
        else if (a == "--backend") backend = next();
        else if (a == "--bench") bench = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--prompt-file") prompt_file = next();
        else if (a == "--score") score_path = next();
        else if (a == "--version") {
            std::printf("rokaiko-lb-run %s\n", LB_VERSION);
            return 0;
        } else if (a == "--help" || a == "-h") {
            std::fputs(kHelp, stdout);
            return 0;
        }
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "--model is required (--help lists the options)\n");
        return 2;
    }
    // --vocab none: no tokenizer (synthetic test models); only --tokens works and output is token ids.
    const bool no_vocab = vocab_path == "none";
    if (no_vocab && tokens_arg.empty()) {
        std::fprintf(stderr, "--vocab none needs --tokens\n");
        return 2;
    }
    if (vocab_path.empty()) {
        Gguf        g;
        std::string err;
        if (!g.open(model_path, err)) {
            std::fprintf(stderr, "--vocab is required unless --model is a LittleBit GGUF (%s)\n", err.c_str());
            return 2;
        }
        vocab_path = ensure_vocab_cache(g, default_cache_dir(), err);
        if (vocab_path.empty()) {
            std::fprintf(stderr, "cannot prepare the tokenizer: %s\n", err.c_str());
            return 1;
        }
    }

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto mp       = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * vm = no_vocab ? nullptr : llama_model_load_from_file(vocab_path.c_str(), mp);
    if (!vm && !no_vocab) {
        std::fprintf(stderr, "cannot load vocab %s\n", vocab_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = vm ? llama_model_get_vocab(vm) : nullptr;

    // ---------------------------------------------------------------- perplexity
    if (!ppl_path.empty()) {
        if (ctx == 0) ctx = 2048;
        std::ifstream f(u8path(ppl_path), std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "cannot read %s\n", ppl_path.c_str());
            return 1;
        }
        std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto        toks = tokenize(vocab, wikitext_join(raw), false);
        const int   total_chunks = static_cast<int>(toks.size() / ctx);
        const int   use          = chunks > 0 ? std::min(chunks, total_chunks) : total_chunks;
        std::fprintf(stderr, "ppl: %zu tokens, ctx %d, %d of %d chunks\n", toks.size(), ctx, use, total_chunks);
        std::string err;
        auto        model = load_engine(backend, model_path, threads, ctx, err);
        if (!model) {
            std::fprintf(stderr, "load failed: %s\n", err.c_str());
            return 1;
        }
        const int          V = model->config().n_vocab;
        ThreadPool         pool(threads);
        double             nll = 0;
        long               count = 0;
        std::vector<float> lg;
        const double       t0 = now_s();
        for (int c = 0; c < use; c++) {
            const int32_t * chunk = toks.data() + static_cast<size_t>(c) * ctx;
            model->eval(chunk, ctx, 0, true, lg);
            std::vector<double> row_nll(ctx - 1);
            pool.parallel_for(ctx - 1, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; i++) {
                    const float * row = lg.data() + static_cast<size_t>(i) * V;
                    const float   mx  = *std::max_element(row, row + V);
                    double        s   = 0;
                    for (int j = 0; j < V; j++) s += std::exp(static_cast<double>(row[j]) - mx);
                    row_nll[i] = (mx + std::log(s)) - row[chunk[i + 1]];
                }
            });
            for (double x : row_nll) nll += x;  // fixed order: the sum does not depend on the thread count
            count += ctx - 1;
            std::fprintf(stderr, "chunk %d/%d  running ppl %.4f  (%.1f s/chunk)\n", c + 1, use,
                         std::exp(nll / count), (now_s() - t0) / (c + 1));
        }
        json out = {{"backend", model->name()}, {"prefill_kernels", prefill_kernels(model.get())},
                    {"tokens", toks.size()}, {"ctx", ctx}, {"chunks", use}, {"chunks_total", total_chunks},
                    {"scored", count}, {"ppl", std::exp(nll / count)}, {"seconds", now_s() - t0}};
        std::printf("%s\n", out.dump(2).c_str());
        if (vm) llama_model_free(vm);
        return 0;
    }

    // ---------------------------------------------------------------- score
    auto chat_prompt = [&](const std::string & user, std::string & rendered) -> bool {
        const char *       tmpl = llama_model_chat_template(vm, nullptr);
        llama_chat_message msg{"user", user.c_str()};
        std::vector<char>  buf(user.size() * 4 + 4096);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
        if (n < 0 || n > static_cast<int>(buf.size())) return false;
        rendered = std::string(buf.data(), n);
        return true;
    };
    if (!score_path.empty()) {
        std::ifstream f(u8path(score_path));
        if (!f) {
            std::fprintf(stderr, "cannot read %s\n", score_path.c_str());
            return 1;
        }
        const json items = json::parse(f);
        struct Seq {
            std::string          id;
            std::vector<int32_t> toks;
            int                  first = 0;  // index of the first solution token
        };
        std::vector<Seq> seqs;
        int              longest = 0;
        for (const auto & it : items) {
            Seq         q;
            std::string rendered;
            q.id = it.at("id").get<std::string>();
            if (!chat_prompt(it.at("prompt").get<std::string>(), rendered)) {
                std::fprintf(stderr, "chat template failed\n");
                return 1;
            }
            q.toks  = tokenize(vocab, rendered, true);
            q.first = static_cast<int>(q.toks.size());
            const auto sol = tokenize(vocab, it.at("solution").get<std::string>(), false);
            q.toks.insert(q.toks.end(), sol.begin(), sol.end());
            longest = std::max(longest, static_cast<int>(q.toks.size()));
            seqs.push_back(std::move(q));
        }
        std::string err;
        auto        model = load_engine(backend, model_path, threads, ctx > 0 ? ctx : longest, err);
        if (!model) {
            std::fprintf(stderr, "load failed: %s\n", err.c_str());
            return 1;
        }
        const int          V = model->config().n_vocab;
        std::vector<float> lg;
        double             nll_all = 0;
        long               n_all = 0, hit_all = 0;
        json               per   = json::array();
        const double       t0    = now_s();
        for (const Seq & q : seqs) {
            model->eval(q.toks.data(), static_cast<int>(q.toks.size()), 0, true, lg);
            double nll = 0;
            long   hit = 0;
            for (size_t i = q.first; i < q.toks.size(); i++) {  // logits row i-1 predicts token i
                const float * row = lg.data() + (i - 1) * V;
                const float   mx  = *std::max_element(row, row + V);
                double        s   = 0;
                for (int j = 0; j < V; j++) s += std::exp(static_cast<double>(row[j]) - mx);
                nll += (mx + std::log(s)) - row[q.toks[i]];
                hit += argmax(row, V) == q.toks[i];
            }
            const long n = static_cast<long>(q.toks.size()) - q.first;
            nll_all += nll, n_all += n, hit_all += hit;
            per.push_back({{"id", q.id}, {"tokens", n}, {"nll_per_token", nll / n}, {"top1", static_cast<double>(hit) / n}});
        }
        json out = {{"backend", model->name()}, {"prefill_kernels", prefill_kernels(model.get())},
                    {"items", seqs.size()}, {"tokens", n_all}, {"nll_per_token", nll_all / n_all},
                    {"solution_ppl", std::exp(nll_all / n_all)}, {"top1", static_cast<double>(hit_all) / n_all},
                    {"seconds", now_s() - t0}, {"per_item", per}};
        std::printf("%s\n", out.dump(2).c_str());
        if (vm) llama_model_free(vm);
        return 0;
    }

    // ---------------------------------------------------------------- prompt
    if (!prompt_file.empty()) {
        std::ifstream pf(u8path(prompt_file), std::ios::binary);
        if (!pf) {
            std::fprintf(stderr, "cannot read %s\n", prompt_file.c_str());
            return 1;
        }
        chat.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    }
    std::vector<int32_t> prompt;
    std::string          rendered;
    if (!chat.empty()) {
        const char *       tmpl = llama_model_chat_template(vm, nullptr);
        llama_chat_message msg{"user", chat.c_str()};
        std::vector<char>  buf(chat.size() * 4 + 4096);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
        if (n < 0 || n > static_cast<int>(buf.size())) {
            std::fprintf(stderr, "chat template failed\n");
            return 1;
        }
        rendered = std::string(buf.data(), n);
        prompt   = tokenize(vocab, rendered, true);
    } else if (!text.empty()) {
        rendered = text;
        prompt   = tokenize(vocab, text, false);
    } else if (!tokens_arg.empty()) {
        std::stringstream ss(tokens_arg);
        std::string       t;
        while (std::getline(ss, t, ',')) prompt.push_back(std::stoi(t));
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "empty prompt: give --chat, --text or --tokens\n");
        return 2;
    }
    if (bench > 0) greedy = max_tokens;
    if (ctx == 0) ctx = static_cast<int>(prompt.size()) + greedy + 8;

    std::string err;
    const double t_load = now_s();
    auto         model  = load_engine(backend, model_path, threads, ctx, err);
    if (!model) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int V = model->config().n_vocab;
    const double load_s = now_s() - t_load;

    // ---------------------------------------------------------------- bench
    if (bench > 0) {
        const int          P = static_cast<int>(prompt.size());
        std::vector<float> lg;
        double             t = now_s();
        model->eval(prompt.data(), P, 0, false, lg);
        const double        first_prefill = now_s() - t;
        std::vector<double> prefill_ms, decode_tps;
        for (int r = 0; r < warmup + bench; r++) {
            t = now_s();
            model->eval(prompt.data(), P, 0, false, lg);
            const double pf  = now_s() - t;
            int32_t      tok = argmax(lg.data(), V);
            t                = now_s();
            for (int s = 1; s < max_tokens; s++) {  // fixed length: EOS is not a stop here
                model->eval(&tok, 1, P + s - 1, false, lg);
                tok = argmax(lg.data(), V);
            }
            const double dc = now_s() - t;
            std::fprintf(stderr, "%s %d: prefill %d tok %.1f ms (%.1f tok/s), decode %d tok %.2f tok/s\n",
                         r < warmup ? "warmup" : "rep", r < warmup ? r : r - warmup, P, pf * 1e3, P / pf,
                         max_tokens - 1, (max_tokens - 1) / dc);
            if (r >= warmup) {
                prefill_ms.push_back(pf * 1e3);
                decode_tps.push_back((max_tokens - 1) / dc);
            }
        }
        const auto      mem = memory_now();
        std::error_code ec;
        const auto      file_bytes = std::filesystem::file_size(u8path(model_path), ec);
        json out = {{"backend", model->name()},
                    {"model_file_bytes", ec ? int64_t(0) : static_cast<int64_t>(file_bytes)},
                    {"prompt_tokens", P},
                    {"max_tokens", max_tokens},
                    {"ctx", ctx},
                    {"load_ms", load_s * 1e3},
                    {"first_prefill_ms", first_prefill * 1e3},
                    {"prefill_ms", prefill_ms},
                    {"prefill_ms_median", median(prefill_ms)},
                    {"prefill_tok_s_median", P / (median(prefill_ms) / 1e3)},
                    {"decode_tok_s", decode_tps},
                    {"decode_tok_s_median", median(decode_tps)},
                    {"rss_bytes", mem.first},
                    {"phys_footprint_bytes", mem.second}};
#if defined(LB_HAVE_METAL)
        if (auto * mm = dynamic_cast<MetalModel *>(model.get())) out["metal_allocated_bytes"] = mm->allocated_bytes();
#endif
#if defined(LB_HAVE_VULKAN)
        if (auto * vm = dynamic_cast<VulkanModel *>(model.get())) out["vulkan_allocated_bytes"] = vm->allocated_bytes();
#endif
        out["prefill_kernels"] = prefill_kernels(model.get());
        out["cpu_simd"]        = simd_name();
        out["cpu_gemm"]        = gemm_name();
        std::printf("%s\n", out.dump(2).c_str());
        if (vm) llama_model_free(vm);
        return 0;
    }
    std::fprintf(stderr, "%s backend, prefill kernels %s loaded in %.2f s; prompt %zu tokens\n", model->name(),
                 prefill_kernels(model.get()), load_s, prompt.size());

    json               positions = json::array();
    std::vector<float> lg;
    const double       t0 = now_s();
    model->eval(prompt.data(), static_cast<int>(prompt.size()), 0, !dump.empty(), lg);
    const double t_prefill = now_s() - t0;
    if (!dump.empty())
        for (size_t i = 0; i < prompt.size(); i++) positions.push_back(position_record(lg.data() + i * V, V));
    const float *        last = lg.data() + (dump.empty() ? 0 : (prompt.size() - 1) * V);
    std::vector<int32_t> gen;
    std::string          out_text;
    const double         t1 = now_s();
    if (greedy > 0) {
        int32_t tok = argmax(last, V);
        for (int s = 0; s < greedy; s++) {
            gen.push_back(tok);
            out_text += piece(vocab, tok);
            if (s + 1 == greedy) break;
            model->eval(&tok, 1, static_cast<int>(prompt.size()) + s, false, lg);
            if (!dump.empty()) positions.push_back(position_record(lg.data(), V));
            tok = argmax(lg.data(), V);
        }
    }
    const double t_decode = now_s() - t1;
    std::fprintf(stderr, "prefill %.2f s (%.1f tok/s); decode %d tokens %.2f s (%.2f tok/s)\n", t_prefill,
                 prompt.size() / t_prefill, std::max(0, greedy - 1), t_decode,
                 greedy > 1 ? (greedy - 1) / t_decode : 0.0);
    std::printf("%s", out_text.c_str());
    std::printf("\n");

    if (!dump.empty()) {
        json d = {{"prompt_text", rendered},
                  {"prompt_ids", prompt},
                  {"generated_ids", gen},
                  {"generated_text", out_text},
                  {"backend", model->name()},
                  {"threads", threads},
                  {"positions", positions}};
        std::ofstream(u8path(dump)) << d.dump() << "\n";
    }
    if (vm) llama_model_free(vm);
    return 0;
}
