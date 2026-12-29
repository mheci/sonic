#include "sonic/cuda_utils.h"
#include "sonic/engine.h"
#include "sonic/kernels.h"
#include "sonic/muse_eagle.h"
#include "sonic/muse_kernels.h"
#include "sonic/sonic_format.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

void print_usage(const char* argv0) {
    std::printf(
        "SonicMuseEagle v3 — Pure-CUDA Multi-Layer Direct-Latent EAGLE-3 Drafter Trainer\n"
        "\n"
        "Usage:\n"
        "  %s --model <model.sonic|gguf> --out <eagle.bin> [options]\n"
        "\n"
        "Options:\n"
        "  --model <path>         Target Muse-Glimmer model (.sonic or .gguf) [required]\n"
        "  --lora <path>          Optional GGUF LoRA adapter (or \"AUTO\")\n"
        "  --lora-scale <float>   LoRA adapter scaling factor (default: 1.0)\n"
        "  --corpus <file|dir>    Repeatable corpus file or directory (.md,.txt,.cpp,.cu,.h,.py,.rs,.json)\n"
        "  --self-gen <N>         Generate N diverse batched on-policy rollouts (B=16) from the model (default: 0)\n"
        "  --self-gen-frac <f>    Fraction of --tokens allocated to --self-gen when --corpus is also set (default: 0.50)\n"
        "  --out <path>           Output SNCE v3 EAGLE drafter file (.bin) [required]\n"
        "  --tokens <N>           Maximum total training tokens (default: 96000)\n"
        "  --seq-len <L>          Sequence chunk length (default: 128)\n"
        "  --epochs <E>           Training epochs (default: 14)\n"
        "  --lr <float>           Peak AdamW learning rate (default: 5e-4)\n"
        "  --weight-decay <float> AdamW weight decay (default: 0.04)\n"
        "  --batch <B>            Sequences per batch (default: 16)\n"
        "  --d-e <int>            EAGLE decoder latent width (default: 1024)\n"
        "  --n-layers <int>       EAGLE decoder Transformer depth 1..4 (default: 1)\n"
        "  --n-heads <int>        EAGLE query attention heads (default: d_e / 64 = 16)\n"
        "  --n-kv-heads <int>     EAGLE KV attention heads (default: 4)\n"
        "  --n-ff <int>           EAGLE SwiGLU hidden width (default: 2560)\n"
        "  --no-multi-layer       Disable 3-layer target fusion (L2+L25+L51); use L51 only\n"
        "  --l1-weight <float>    SmoothL1 hidden-state anchor loss weight (default: 0.00, pure EAGLE-3 KL)\n"
        "  --cos-weight <float>   Cosine hidden-state alignment loss weight (default: 0.00, pure EAGLE-3 KL)\n"
        "  --ce-weight <float>    Hot-LM soft-target KL distillation loss weight (default: 1.0)\n"
        "  --kl-temp <float>      KL distillation softmax temperature (default: 1.0)\n"
        "  --noise <float>        Gaussian training noise std on g_0 (default: 0.05)\n"
        "  --dropout <float>      Inverted latent dropout prob on g_0 during training (default: 0.10)\n"
        "  --rollout-steps <int>  Direct-latent BPTT rollout steps 1..3 (default: 3)\n"
        "  --step2-weight <float> Step-2 direct-latent rollout loss weight (default: 0.80)\n"
        "  --step3-weight <float> Step-3 direct-latent rollout loss weight (default: 0.60)\n"
        "  --draft-hot-k <K>      Top Hot-LM prefix rows used for KL & drafting (default: 57344)\n"
        "  --help                 Show this help message\n",
        argv0);
}

std::string lower_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

bool is_supported_corpus_ext(const fs::path& p) {
    const std::string ext = lower_ext(p);
    return ext == ".md" || ext == ".txt" || ext == ".cpp" || ext == ".cu" ||
           ext == ".h" || ext == ".hpp" || ext == ".c" || ext == ".py" ||
           ext == ".rs" || ext == ".json";
}

int ext_family_id(const fs::path& p) {
    const std::string ext = lower_ext(p);
    if (ext == ".md" || ext == ".txt") return 0;
    if (ext == ".cpp" || ext == ".cu" || ext == ".h" || ext == ".hpp" || ext == ".c") return 1;
    if (ext == ".rs") return 2;
    if (ext == ".py") return 3;
    return 4;
}

bool is_ignored_dir_name(const std::string& name) {
    return name == ".git" || name == ".worktrees" || name == "build" ||
           name == "target" || name == "node_modules" || name == "__pycache__" ||
           name == ".cache";
}

void collect_corpus_files(const std::string& input_path, std::vector<fs::path>& out_files) {
    std::error_code ec;
    fs::path p(input_path);
    if (!fs::exists(p, ec)) {
        std::fprintf(stderr, "[EAGLE-Train] Warning: corpus path does not exist: %s\n", input_path.c_str());
        return;
    }
    if (fs::is_regular_file(p, ec)) {
        out_files.push_back(p);
        return;
    }
    if (!fs::is_directory(p, ec)) return;

    fs::recursive_directory_iterator it(p, fs::directory_options::skip_permission_denied, ec);
    fs::recursive_directory_iterator end;
    while (!ec && it != end) {
        const fs::directory_entry& entry = *it;
        if (entry.is_directory(ec)) {
            if (is_ignored_dir_name(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
        } else if (entry.is_regular_file(ec) && is_supported_corpus_ext(entry.path())) {
            const auto sz = entry.file_size(ec);
            if (!ec && sz > 0 && sz <= 4ULL * 1024 * 1024) {
                out_files.push_back(entry.path());
            }
        }
        it.increment(ec);
    }
}

bool read_text_file(const fs::path& p, std::string& out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return !out.empty();
}

struct TrainSeq {
    std::vector<int32_t> tokens;
    int32_t loss_start_t = 0; // Masks out prompt + system header tokens on self-gen chunks
};

struct CorpusBucket {
    std::string label;
    std::vector<fs::path> files;
    size_t file_idx = 0;
    std::vector<int32_t> stream_buf;
    int chunks_drawn = 0;
};

void draw_round_robin_corpus(std::vector<CorpusBucket>& buckets,
                             const sonic::Tokenizer& tok,
                             int seq_len,
                             int target_chunks,
                             std::vector<TrainSeq>& out_seqs) {
    int drawn = 0;
    bool made_progress = true;
    while (drawn < target_chunks && made_progress) {
        made_progress = false;
        for (auto& b : buckets) {
            if (drawn >= target_chunks) break;
            while (static_cast<int>(b.stream_buf.size()) < seq_len && b.file_idx < b.files.size()) {
                std::string text;
                const fs::path& fp = b.files[b.file_idx++];
                if (!read_text_file(fp, text)) continue;
                std::vector<int32_t> toks = tok.encode(text, /*add_bos=*/true, /*parse_special=*/false);
                b.stream_buf.insert(b.stream_buf.end(), toks.begin(), toks.end());
            }
            if (static_cast<int>(b.stream_buf.size()) >= seq_len) {
                TrainSeq ts;
                ts.tokens.assign(b.stream_buf.begin(), b.stream_buf.begin() + seq_len);
                ts.loss_start_t = 0;
                b.stream_buf.erase(b.stream_buf.begin(), b.stream_buf.begin() + seq_len);
                out_seqs.push_back(std::move(ts));
                ++b.chunks_drawn;
                ++drawn;
                made_progress = true;
            }
        }
    }
}

// 1,020 100% UNIQUE, ZERO-DUPLICATE held-out prompts across Python, Rust, C++20/CUDA, TypeScript,
// Go, SQL, Bash/Linux/PowerShell, algorithms, debugging, API/JSON/Markdown design, math, science,
// history, economics, and technical Q&A. Strictly ZERO overlap with evaluation prompts.
const std::vector<std::string>& self_gen_prompts() {
    static const std::vector<std::string> kPrompts = {
        // 1. Physics, Astronomy & Chemistry (25)
        "Describe why the sky appears blue during midday and reddish-orange at sunset using Rayleigh scattering.",
        "Explain the difference between nuclear fission and nuclear fusion, including why fusion requires extreme temperatures.",
        "Explain how lithium-ion batteries store and release electrical energy during charge and discharge cycles.",
        "Explain the Doppler effect for both sound waves and astronomical redshift in expanding space.",
        "What is the difference between laminar and turbulent fluid flow, and how does the Reynolds number predict the transition?",
        "Describe how superconductors achieve zero electrical resistance below their critical temperature.",
        "Explain how gravitational lensing bends light around massive galaxy clusters and helps map dark matter.",
        "Compare covalent, ionic, and metallic chemical bonds in terms of electron behavior and material conductivity.",
        "Describe the life cycle of a Sun-like star from molecular cloud collapse to white dwarf cooling.",
        "Explain how a Michelson interferometer measures tiny changes in distance using wave interference.",
        "What causes acoustic resonance in wind instruments, and how do overtones shape timbre?",
        "Explain the photoelectric effect and why classical wave theory failed to predict the threshold frequency.",
        "Describe how catalysis lowers activation energy without altering the overall thermodynamic equilibrium of a reaction.",
        "Explain how pulsars emit regular radio beams and why millisecond pulsars spin so rapidly.",
        "Compare adiabatic, isothermal, and isobaric processes on a pressure-volume diagram for an ideal gas.",
        "Explain how polaroid sunglasses block glare from horizontal surfaces like water or asphalt.",
        "Describe the mechanism of nuclear magnetic resonance and how MRI scanners form soft-tissue images.",
        "Explain why water expands when it freezes and how ice density protects aquatic ecosystems in winter.",
        "What distinguishes a Bose-Einstein condensate from an ordinary gas at ultra-low temperatures?",
        "Explain how spectrometers identify chemical elements in distant exoplanet atmospheres during transits.",
        "Explain how semiconductor p-n junctions rectify alternating current and emit light in LEDs.",
        "Describe the Carnot heat engine cycle and why no real heat engine can exceed Carnot efficiency.",
        "Explain how Bragg diffraction of X-rays reveals atomic spacing inside crystalline solids.",
        "Compare paramagnetic, diamagnetic, and ferromagnetic materials in terms of electron spin alignment.",
        "Explain how adaptive optics telescopes compensate for atmospheric turbulence in real time.",

        // 2. Biology, Medicine & Earth Science (25)
        "Explain how photosynthesis converts sunlight, water, and carbon dioxide into glucose inside chloroplasts.",
        "How does CRISPR-Cas9 locate and edit a specific DNA sequence, and what are the main off-target risks?",
        "What causes antibiotic resistance in bacteria, and how does horizontal gene transfer accelerate it?",
        "Describe the greenhouse effect in Earth's atmosphere and compare the warming potentials of CO2 and methane.",
        "How do mRNA vaccines train the adaptive immune system without introducing a live pathogen?",
        "Explain enzyme kinetics using the Michaelis-Menten model and the role of competitive inhibitors.",
        "Describe how action potentials propagate along myelinated axons via saltatory conduction.",
        "Explain how plate tectonics formed the Himalayan mountain range and why it continues to rise today.",
        "Explain the causes of ocean currents like the Gulf Stream and their influence on regional climates.",
        "How do kidneys regulate blood osmolarity and electrolyte balance across the loop of Henle?",
        "Describe the carbon cycle between oceans, soils, vegetation, and the atmosphere over millennial timescales.",
        "Explain how circadian rhythms are synchronized by light through the suprachiasmatic nucleus.",
        "What is the difference between homologous and analogous structures in evolutionary biology?",
        "Explain how volcanic aerosols injected into the stratosphere can temporarily cool global surface temperatures.",
        "Describe how mycorrhizal fungi form symbiotic nutrient-exchange networks with forest trees.",
        "Explain the stages of mitotic cell division and the checkpoints that guard against chromosomal errors.",
        "How do deep-sea hydrothermal vent ecosystems survive without sunlight through chemosynthesis?",
        "Explain how soil microbiomes fix atmospheric nitrogen into ammonia usable by legumes.",
        "Describe how coral bleaching occurs under thermal stress and what factors aid reef recovery.",
        "Explain how epigenetic DNA methylation alters gene expression without changing the underlying sequence.",
        "Describe how hemoglobin's cooperative oxygen binding produces a sigmoidal dissociation curve.",
        "Explain how seismographs triangulate earthquake epicenters using P-wave and S-wave arrival gaps.",
        "Describe how bacteriophages replicate through lytic versus lysogenic cycles inside bacterial hosts.",
        "Explain how El Nino and La Nina oscillations shift Pacific trade winds and global rainfall patterns.",
        "How does the blood-brain barrier regulate molecular transport while allowing essential nutrients through?",

        // 3. History, Geography, Civics & Economics (25)
        "Summarize the causes and global consequences of the Silk Road trade network between Asia and the Mediterranean.",
        "Explain how the printing press transformed literacy, science, and politics in fifteenth-century Europe.",
        "Compare the geography and climate of the Amazon Basin with the Congo Basin.",
        "What economic factors led to the Bretton Woods agreement in 1944, and why did the gold standard end in 1971?",
        "Describe the engineering achievements of Roman aqueducts and hydraulic concrete construction.",
        "Outline the key technological breakthroughs of the Industrial Revolution in textiles, steam power, and metallurgy.",
        "Compare parliamentary and presidential democracies in terms of executive accountability and coalition building.",
        "Discuss how maritime navigation improved with the invention of the marine chronometer in the eighteenth century.",
        "Explain how the monsoon wind patterns shaped Indian Ocean maritime trade for over a millennium.",
        "Compare demand-pull inflation with cost-push inflation and how central banks respond to each.",
        "Describe how the Hanseatic League organized merchant guilds and shipping law across Northern Europe.",
        "Explain the concept of comparative advantage in international trade with a two-country numerical example.",
        "How did the construction of the Suez and Panama Canals reshape global shipping routes and geopolitics?",
        "Describe the administrative innovations of the Song Dynasty, including paper currency and civil service exams.",
        "Explain how terraced agriculture enabled Andean civilizations to farm steep mountain microclimates.",
        "Compare progressive, proportional, and regressive tax structures using household income examples.",
        "Discuss how the telegraph separated communication speed from physical transportation for the first time.",
        "Explain how glacial retreat carved fjords in Norway and the Great Lakes basin in North America.",
        "Describe the role of double-entry bookkeeping in the rise of Renaissance banking houses in Florence and Venice.",
        "Explain what the tragedy of the commons means and how Elinor Ostrom showed communities govern shared resources.",
        "Explain how containerization in the 1950s reduced global freight costs and reshaped port cities.",
        "Compare fixed exchange rate regimes with floating currencies in terms of monetary policy autonomy.",
        "Describe how the Library of Alexandria organized scrolls, translation, and Hellenistic scholarship.",
        "Explain how river deltas form fertile agricultural plains and why upstream dams alter delta erosion.",
        "Summarize the causes of the 1970s stagflation episode and how supply shocks complicated fiscal policy.",

        // 4. Literature, Philosophy, Essays & Creative Writing (25)
        "Analyze the theme of hubris and responsibility in Mary Shelley's Frankenstein.",
        "Compare utilitarianism and Kantian deontology when evaluating an ethical dilemma in autonomous vehicles.",
        "Write a vivid opening paragraph of a mystery novel set inside a snowbound mountain observatory.",
        "Explain the difference between deductive, inductive, and abductive reasoning with clear everyday examples.",
        "Write a short essay arguing why public libraries remain vital community infrastructure in the digital era.",
        "Describe how unreliable narrators create suspense in classic and modern fiction.",
        "Write a dialogue between two architects debating whether to restore an aging steel bridge or replace it.",
        "Explain Stoic philosophy's distinction between things within our control and things outside our control.",
        "Compose a concise travelogue describing an early morning walk through Kyoto's historic wooden districts.",
        "Discuss how metaphor and cadence shape persuasive speechwriting.",
        "Write a moody noir scene where a night-shift harbor watchman discovers an unmarked brass compass on a foggy pier.",
        "Write a short science-fiction vignette about a lone botanist tending the last citrus grove aboard a generation ship.",
        "Compare Aristotle's virtue ethics with existentialist ideas of personal authenticity.",
        "Write an atmospheric description of an antique clockmaker's workshop just before midnight.",
        "Explain Occam's razor and discuss a situation where a simpler hypothesis turned out to be wrong.",
        "Write a brief letter from an eighteenth-century cartographer explaining why an island was erased from his map.",
        "Analyze how epistolary structure shapes intimacy and dramatic irony in classic novels.",
        "Write a crisp suspense scene in which a museum conservator notices a hidden cipher beneath a fresco's varnish.",
        "Compare how tragedy and satire critique political power in classical theater.",
        "Write a reflective journal entry by an archaeologist uncovering a sealed granary after a desert storm.",
        "Explain Karl Popper's falsifiability criterion and how it distinguishes scientific theories from dogma.",
        "Write a short dialogue between a lighthouse keeper and a radio operator tracking an unscheduled vessel in a gale.",
        "Discuss how translation choices between literal fidelity and idiom transform classic poetry.",
        "Write an evocative paragraph describing a winter train crossing a high stone viaduct at dusk.",
        "Compare Plato's allegory of the cave with modern debates over media echo chambers.",

        // 5. Math, Probability, Linear Algebra & Logic (40)
        "Solve step by step: A train leaves town A at 9:00 AM at 80 km/h and another leaves town B 300 km away at 10:00 AM at 100 km/h. When do they meet?",
        "Explain Bayes' theorem with a concrete medical screening example showing the base-rate fallacy.",
        "Prove that there are infinitely many prime numbers using Euclid's proof by contradiction.",
        "Explain the intuition behind eigenvectors and eigenvalues and how PCA uses them for dimensionality reduction.",
        "Solve this combinatorics problem: How many distinct ways can 5 identical apples be distributed among 3 baskets?",
        "Explain why the harmonic series diverges even though its terms approach zero.",
        "Describe the birthday paradox and derive the approximate probability that two people in a room of 23 share a birthday.",
        "Explain Lagrange multipliers and solve a simple constrained optimization problem maximizing area for fixed perimeter.",
        "Walk through the Monty Hall problem and explain clearly why switching doors doubles the probability of winning.",
        "Derive the closed-form formula for the sum of the first n squares and verify it by mathematical induction.",
        "Explain singular value decomposition (SVD) geometrically and show how truncated SVD compresses an image matrix.",
        "Prove by induction that a convex polygon with n sides has interior angles summing to (n - 2) * 180 degrees.",
        "Explain the Central Limit Theorem and why sample means approach a normal distribution regardless of population shape.",
        "Show how the Euclidean algorithm computes the greatest common divisor and extend it to find modular inverses.",
        "Explain Simpson's paradox with a concrete table of two hospitals comparing recovery rates.",
        "Derive the expected number of coin flips needed to observe two consecutive heads using Markov states.",
        "Explain the difference between convergence in probability and almost sure convergence with an intuitive example.",
        "Show how Fourier series decompose a square wave into odd harmonics and explain the Gibbs phenomenon.",
        "Explain why matrix multiplication is associative but not commutative, giving a 2x2 counterexample.",
        "Solve the coupon collector problem for n = 4 distinct cards and state the asymptotic expectation.",
        "Derive the quadratic formula by completing the square and explain what the discriminant reveals geometrically.",
        "Explain the pigeonhole principle and use it to prove that any 10 points inside a 3x3 square have two within distance sqrt(2).",
        "Compute the derivative of x^x for x > 0 using logarithmic differentiation and explain each step.",
        "Explain what makes a matrix positive definite and connect it to Cholesky factorization and convex bowls.",
        "Solve this recurrence relation: a_n = 3*a_{n-1} - 2*a_{n-2} with a_0 = 1 and a_1 = 4.",
        "Explain Jensen's inequality and use it to prove that the arithmetic mean is at least the geometric mean.",
        "Show how Gram-Schmidt orthogonalization turns a basis of linearly independent vectors into an orthonormal basis.",
        "Explain the difference between Type I and Type II errors in hypothesis testing and how statistical power relates to sample size.",
        "Derive the variance of a binomial random variable using indicator variables and linearity of expectation.",
        "Prove that sqrt(2) is irrational by assuming a reduced fraction p/q and deriving a parity contradiction.",
        "Explain how Newton-Raphson iteration converges quadratically to a root and illustrate it finding sqrt(10).",
        "Describe the Chinese Remainder Theorem and solve x = 2 (mod 3), x = 3 (mod 5), x = 2 (mod 7).",
        "Explain Shannon entropy and cross-entropy for discrete probability distributions with a biased coin example.",
        "Show why the determinant of a 2x2 matrix equals the signed area of the parallelogram spanned by its columns.",
        "Explain Markov chains, stationary distributions, and what conditions guarantee convergence to a unique steady state.",
        "Solve a linear system of three equations using Gaussian elimination with partial pivoting and explain why pivoting reduces rounding error.",
        "Explain Catalan numbers and show how they count valid balanced parenthesis strings of length 2n.",
        "Derive the Taylor series of ln(1 + x) around x = 0 and determine its radius of convergence.",
        "Explain the Cauchy-Schwarz inequality and prove it using a non-negative quadratic polynomial.",
        "Describe how Monte Carlo integration estimates high-dimensional integrals and why its error scales as 1/sqrt(N).",

        // 6. Python Functions, Algorithms & Data Engineering (60)
        "Implement Dijkstra's shortest-path algorithm in Python using heapq, with type annotations and complexity analysis.",
        "Write a Python decorator that memoizes function calls with a bounded LRU cache and optional expiration TTL.",
        "Build a Python async generator that reads a large NDJSON log file in chunks and yields parsed error events.",
        "Explain Python's Global Interpreter Lock (GIL), how multiprocessing bypasses it, and what PEP 703 changes.",
        "Write a Python class implementing a disjoint-set union (Union-Find) with path compression and union by rank.",
        "Implement a clean Python token bucket rate limiter supporting burst capacity and refill rate per second.",
        "Show how to use Python dataclasses and Protocol to build a testable pluggable storage backend.",
        "Write a Python script using sqlite3 to create an FTS5 full-text search index and rank matches with BM25.",
        "Explain the differences between shallow copy, deep copy, and copy-on-write semantics in Python.",
        "Implement an A* pathfinder on a 2D grid with obstacles in Python using Manhattan distance as the heuristic.",
        "Write a Python context manager that safely writes a file atomically via a temporary file and os.replace.",
        "Implement topological sorting of a directed acyclic graph in Python using Kahn's algorithm with cycle detection.",
        "Write a Python streaming reservoir sampler that selects k uniform random lines from an unknown-length file.",
        "Explain how Python's descriptor protocol powers properties, bound methods, and classmethod.",
        "Implement a Python sliding-window median calculator using two heaps and lazy deletion.",
        "Write a Python CLI using argparse and pathlib that deduplicates files by SHA-256 hash in two passes.",
        "Explain how Python's asyncio event loop schedules coroutines, tasks, and non-blocking socket I/O.",
        "Implement a compact trie in Python that supports prefix autocompletion ranked by word frequency.",
        "Write a Python function using struct to parse a little-endian binary packet header with CRC32 verification.",
        "Compare Python's __slots__ classes with standard dict-backed instances for memory footprint and attribute speed.",
        "Write a Python function to merge overlapping half-open intervals [start, end) and return the sorted minimal list.",
        "Implement merge sort in Python for a singly linked list in O(n log n) time and O(1) extra heap space.",
        "Write a Python function that computes the Levenshtein edit distance between two strings using O(min(m, n)) memory.",
        "Implement a Fenwick tree (Binary Indexed Tree) in Python supporting point updates and prefix range sums.",
        "Write a Python function that finds all strongly connected components in a directed graph using Tarjan's algorithm.",
        "Implement a segment tree in Python supporting range minimum queries and lazy range additions.",
        "Write a Python recursive-descent arithmetic expression parser handling +, -, *, /, parentheses, and unary minus.",
        "Implement Kruskal's minimum spanning tree algorithm in Python with edge sorting and cycle rejection.",
        "Write a Python function that detects and returns the longest increasing subsequence in O(n log n) time.",
        "Implement a Python KMP substring matcher with prefix-function construction and linear worst-case time.",
        "Write a Python coroutine-based producer-consumer pipeline using asyncio.Queue with backpressure and clean cancellation.",
        "Implement a Python consistent hash ring using hashlib and sorted ring positions with virtual nodes.",
        "Write a Python function that flattens arbitrarily nested dictionaries into dot-separated keys with cycle protection.",
        "Implement a Python thread-safe circuit breaker decorator with closed, open, and half-open states.",
        "Write a Python generator that performs an external k-way merge of sorted CSV files using heapq.merge.",
        "Implement a Python Bloom filter backed by bytearray using double hashing and configurable false-positive rate.",
        "Write a Python function to serialize and deserialize a binary tree to a compact preorder string with null markers.",
        "Implement Bellman-Ford shortest paths in Python with negative-weight cycle detection and path reconstruction.",
        "Write a Python function that finds articulation points (cut vertices) in an undirected graph in O(V + E) time.",
        "Implement a Python LFU cache with O(1) get and put using frequency-indexed doubly linked lists.",
        "Write a Python parser for INI configuration files supporting sections, comments, multiline values, and interpolation.",
        "Implement a Python suffix array builder using prefix doubling in O(n log n) time.",
        "Write a Python function that solves the 0/1 knapsack problem and reconstructs the exact list of chosen items.",
        "Implement a Python concurrent HTTP health checker using asyncio.Semaphore and exponential backoff retries.",
        "Write a Python function using itertools to batch an iterable into fixed-size tuples without materializing the input.",
        "Implement a Python Robin Hood hash table from scratch with linear probing and backward-shift deletion.",
        "Write a Python function that validates balanced brackets (), [], {} and reports the exact line and column of any mismatch.",
        "Implement a Python min-max heap or priority queue supporting decrease-key via an index map.",
        "Write a Python class implementing an immutable persistent singly linked list with structural sharing.",
        "Implement a Python dynamic-programming word-wrap algorithm that minimizes raggedness squared across lines.",
        "Write a Python function that computes the convex hull of 2D points using Andrew's monotone chain algorithm.",
        "Implement a Python JSON-Lines diff tool that streams two sorted files and emits added, removed, and changed records.",
        "Write a Python contextlib ExitStack example that safely acquires multiple dynamic locks or file handles.",
        "Implement a Python skip list supporting O(log n) average search, insert, and delete with seeded randomness.",
        "Write a Python function that converts an infix boolean expression into Reverse Polish Notation via shunting-yard.",
        "Implement a Python deterministic finite automaton (DFA) matcher supporting character classes and Kleene star.",
        "Write a Python helper using mmap to count pattern occurrences across multi-gigabyte text files without RAM spikes.",
        "Implement a Python topological scheduler that executes dependent tasks concurrently up to max_workers.",
        "Write a Python function that packs 2D rectangles into a shelf bin and reports packing utilization percentage.",
        "Explain Python's garbage collector combining reference counting with generational cycle detection and weakrefs.",

        // 7. C++20/23 & CUDA GPU Systems (55)
        "Implement a single-producer single-consumer lock-free ring buffer in C++ using std::atomic with acquire-release ordering.",
        "Explain how CUDA warp-level shuffle reductions work on modern GPUs and show a minimal block-sum reduction kernel.",
        "Debug this concurrency bug: a multi-threaded C++ worker loop spins forever reading a non-atomic boolean stop flag.",
        "Explain cache-line false sharing on multi-core CPUs and how alignas(64) padding eliminates the slowdown.",
        "Compare memory-bandwidth-bound matrix-vector products with compute-bound tiled matrix-matrix multiplication on GPUs.",
        "Implement a C++20 arena bump allocator supporting arbitrary alignment and O(1) reset.",
        "Explain CUDA shared memory bank conflicts on 32-bank architectures and show how +1 padding eliminates 32-way conflicts.",
        "Write a C++20 concept-constrained fixed-capacity static vector class that avoids heap allocation.",
        "Explain how CUDA streams and cudaEventRecord overlap host-to-device DMA transfers with kernel execution.",
        "Implement an intrusive doubly linked list in C++20 suitable for an O(1) LRU page cache.",
        "Explain how CUDA Graphs eliminate host kernel-launch overhead for repetitive low-latency decode loops.",
        "Write a C++20 thread pool with a work queue, std::jthread, and graceful shutdown on destruction.",
        "Explain register pressure and local memory spilling in CUDA PTX and how __launch_bounds__ guides occupancy.",
        "Implement a C++20 string splitter returning a lazy range of std::string_view slices without allocations.",
        "Explain how vectorized float4 and int4 global loads maximize memory coalescing on NVIDIA Ada Lovelace GPUs.",
        "Write a C++ RAII wrapper around POSIX file descriptors with move-only semantics and explicit error handling.",
        "Explain the difference between std::memory_order_relaxed, acquire-release, and seq_cst on x86-64 versus ARM64.",
        "Show how CUDA cooperative warp ballot and __popc compress sparse non-zero indices into a contiguous array.",
        "Implement a C++20 small-buffer-optimized function wrapper storing callables up to 32 bytes inline.",
        "Explain how L2 cache persistence windows (cudaAccessPolicyWindow) keep hot weights resident across GPU kernels.",
        "Write a CUDA kernel implementing a tiled matrix transpose using shared memory without bank conflicts.",
        "Explain how warp divergence happens on SIMT GPUs and how Independent Thread Scheduling reconverges lanes.",
        "Implement a C++20 expected<T, E> result type supporting value(), error(), and monadic and_then chaining.",
        "Write a CUDA Blelloch work-efficient parallel prefix sum (exclusive scan) kernel for a 1024-element block.",
        "Explain how pinned host memory (cudaHostAlloc) accelerates PCIe DMA compared to pageable malloc buffers.",
        "Implement a C++20 flat open-addressing hash map with linear probing and tombstone compaction.",
        "Explain how CUDA __dp4a packed 4xINT8 dot-product instructions speed up quantized inference kernels.",
        "Write a C++20 constexpr CRC32 lookup table generator and runtime checksum function over std::span<const uint8_t>.",
        "Explain the difference between CUDA global, constant, shared, local, and texture memory caches.",
        "Implement a C++20 slab allocator for fixed-size 64-byte objects with an intrusive free list.",
        "Write a CUDA online softmax kernel that computes max and sum in a single pass with warp shuffles.",
        "Explain C++20 coroutines: promise_type, coroutine_handle, co_yield, and how a lazy generator avoids heap frames.",
        "Explain how cp.async asynchronous global-to-shared copies hide DRAM latency via double-buffered pipelines on GPUs.",
        "Implement a C++20 lock-free Treiber stack using std::atomic and explain the ABA problem with tagged pointers.",
        "Write a CUDA histogram kernel using per-block shared-memory privatization to avoid global atomic contention.",
        "Explain strict aliasing rules in C++, why type-punning via pointer casts is UB, and how std::bit_cast fixes it.",
        "Implement a C++20 compile-time ring buffer over std::array with consteval bounds checks.",
        "Explain how CUDA Occupancy Calculator balances threads/block, registers/thread, and shared memory per SM.",
        "Write a C++20 memory-mapped read-only file wrapper supporting both POSIX mmap and Win32 MapViewOfFile.",
        "Explain how double-buffering with two CUDA streams overlaps NVMe disk reads, H2D PCIe copies, and compute.",
        "Implement a C++20 priority timer wheel for scheduling millions of millisecond-precision network timeouts.",
        "Write a CUDA warp-level bitonic sort kernel that sorts 32 float keys in registers using __shfl_xor_sync.",
        "Explain why virtual function calls inside tight inner loops hinder inlining and SIMD auto-vectorization in C++.",
        "Implement a C++20 UTF-8 decoder validating overlong encodings, surrogates, and out-of-range code points.",
        "Explain how Unified Memory page faults work in CUDA and when explicit cudaMemPrefetchAsync beats demand paging.",
        "Write a C++20 scope_exit RAII guard template that runs a cleanup lambda on early return or exception.",
        "Explain how PTX ld.global.cs streaming loads prevent single-use weight matrices from polluting GPU L2 cache.",
        "Implement a C++20 bitset-backed sparse set with O(1) insert, erase, lookup, and cache-friendly iteration.",
        "Write a CUDA fused RMSNorm + residual addition kernel and analyze its arithmetic intensity vs DRAM bandwidth.",
        "Explain how C++20 std::span and std::mdspan express non-owning strided multi-dimensional views safely.",
        "Implement a C++20 deterministic xoshiro256** PRNG with jump() for independent parallel stream generation.",
        "Explain how hardware branch predictors, BTB, and cmov instructions affect branchy vs branchless C++ code.",
        "Write a CUDA kernel that computes per-row symmetric INT8 quantization scales and packed int8 values in one pass.",
        "Explain how C++ link-time optimization (LTO) and profile-guided optimization (PGO) improve branch layout and inlining.",
        "Implement a C++20 compact varint (LEB128) encoder and decoder with buffer-overrun bounds checks.",

        // 8. Rust, Go & TypeScript Engineering (45)
        "Write a Rust module using thiserror that parses a key-value config file and validates TCP port and timeout bounds.",
        "Implement a concurrent worker pool in Go using goroutines, context cancellation, and bounded buffered channels.",
        "Write a TypeScript generic Result<T, E> helper library with map, flatMap, and exhaustive pattern matching.",
        "Implement a radix tree (trie) in Rust for prefix routing of HTTP URL paths with parameter extraction.",
        "Write a Go HTTP middleware that enforces per-IP sliding-window rate limits with background map cleanup.",
        "Implement a TypeScript typed event emitter using mapped types so listener payloads are checked at compile time.",
        "Write a Rust iterator adapter that groups consecutive elements sharing the same key without extra allocations.",
        "Explain Go's escape analysis and show three code patterns that unexpectedly move values from stack to heap.",
        "Implement a TypeScript deterministic state machine for a multi-step checkout wizard with discriminated unions.",
        "Write a Rust binary frame codec using bytes::BytesMut that encodes length-prefixed messages with checksums.",
        "Implement a Go singleflight deduplicator that coalesces concurrent cache misses for the same key.",
        "Write a TypeScript debounce and throttle utility with proper AbortSignal cancellation and strict types.",
        "Explain how Rust's Pin<P> enables self-referential async futures safely in state machines.",
        "Write a Go pipeline that fans out log parsing across workers and merges ordered results using errgroup.",
        "Implement a Rust bounded MPMC ring queue using Mutex and Condvar with clean close semantics.",
        "Show how TypeScript conditional types and infer extract route parameter names from a URL template literal.",
        "Write a Rust command-line tool skeleton that streams stdin line-by-line and formats JSON diagnostics.",
        "Explain Go's GMP scheduler model and how work stealing balances goroutines across OS threads.",
        "Write a TypeScript LRU cache with O(1) get and put backed by Map insertion order.",
        "Compare Rust's enum-based static dispatch with Box<dyn Trait> dynamic dispatch for plugin architectures.",
        "Write a Rust zero-copy CSV line parser returning slices into the input buffer while handling quoted commas.",
        "Implement a Go graceful HTTP server shutdown handler that drains in-flight requests with context.WithTimeout.",
        "Write a TypeScript async semaphore and work queue limiting concurrent fetch requests to N in flight.",
        "Implement a Rust Merkle tree builder over SHA-256 chunks with inclusion proof generation and verification.",
        "Write a Go generic priority queue implementing container/heap with typed Push, Pop, and Peek methods.",
        "Explain how TypeScript branded nominal types prevent accidentally mixing UserId and OrderId strings.",
        "Write a Rust proc-macro-free builder pattern using typestate generics so missing required fields fail at compile time.",
        "Implement a Go io.Reader wrapper that computes a streaming SHA-256 digest and enforces a maximum byte cap.",
        "Write a TypeScript recursive DeepReadonly<T> and DeepPartial<T> utility type pair preserving tuples and functions.",
        "Implement a Rust arena-allocated graph using typed slot indices instead of reference-counted cycles.",
        "Explain Go's tri-color concurrent mark-and-sweep garbage collector and how GOGC and GOMEMLIMIT tune pause latency.",
        "Write a TypeScript SSE (Server-Sent Events) stream parser over ReadableStream<Uint8Array> handling partial chunks.",
        "Implement a Rust structured logger that writes append-only hash-chained JSONL audit records.",
        "Write a Go token-bucket rate limiter using sync.Mutex and monotonic time without spawning background goroutines.",
        "Implement a TypeScript schema validator builder with inferred static types for objects, arrays, and unions.",
        "Explain how Rust's Tokio runtime multiplexes tasks onto worker threads and why blocking calls must use spawn_blocking.",
        "Write a Go binary protocol framing reader and writer with deadline propagation over net.Conn.",
        "Implement a TypeScript Myers diff algorithm for arrays of text lines returning minimal insert and delete hunks.",
        "Write a Rust finite-state lexer for a miniature JSON tokenizer producing spans without allocating strings.",
        "Explain how Go interfaces are represented at runtime (itab + data pointer) and why typed nil interfaces surprise callers.",
        "Write a TypeScript Web Worker RPC bridge with typed request IDs, timeouts, and transferable ArrayBuffers.",
        "Implement a Rust sliding-window histogram for tracking p50, p95, and p99 latencies in fixed memory.",
        "Write a Go concurrent cache with sharded RWMutex buckets to minimize lock contention across CPU cores.",
        "Implement a TypeScript dependency-graph topological runner that executes independent build targets in parallel.",
        "Compare Rust's serde zero-copy deserialization with streaming visitor implementations for huge JSON files.",

        // 9. Databases, SQL, OS, Compilers & Networking (50)
        "Write a PostgreSQL query using window functions and CTEs to calculate a 7-day rolling retention rate.",
        "Explain how B+ trees optimize disk page reads compared to in-memory balanced trees in relational databases.",
        "Describe how write-ahead logging (WAL) and MVCC allow concurrent readers and writers in SQLite and Postgres.",
        "Explain the difference between TCP congestion control algorithms Reno, CUBIC, and BBR.",
        "Walk through how a JIT compiler uses inline caches and hidden classes to speed up dynamic property lookups.",
        "Explain how virtual memory page tables, TLBs, and huge pages affect memory-intensive server workloads.",
        "Design a compact JSON schema and state machine for a resumable chunked file upload HTTP API.",
        "Explain Raft consensus leader election, log replication, and why a majority quorum prevents split-brain.",
        "Compare epoll, kqueue, and io_uring for high-throughput asynchronous socket I/O on Linux and BSD.",
        "Describe how bloom filters achieve sub-linear membership tests and derive the optimal number of hash functions.",
        "Explain how HTTP/3 uses QUIC over UDP to eliminate head-of-line blocking across multiplexed streams.",
        "Compare LSM-trees with B-trees in terms of write amplification, read amplification, and compaction overhead.",
        "Explain how TLS 1.3 completes a handshake in one round trip and guarantees forward secrecy.",
        "Describe how Static Single Assignment (SSA) form simplifies dead-code elimination and constant propagation in compilers.",
        "Write a SQL query that detects gaps and islands in consecutive daily user login streaks.",
        "Explain how DNS recursive resolution, authoritative nameservers, and TTL caching work end to end.",
        "Describe how copy-on-write filesystems like ZFS and Btrfs implement instant snapshots and checksums.",
        "Explain how Linux cgroups v2 and user namespaces isolate CPU, memory, and filesystem access for sandboxes.",
        "Compare hash joins, merge joins, and nested-loop joins in a relational query planner.",
        "Explain how consistent hashing with virtual nodes minimizes key movement when cluster servers join or leave.",
        "Explain how CPU out-of-order execution uses a reorder buffer, reservation stations, and register renaming.",
        "Write a PostgreSQL query using LATERAL JOIN to fetch the top 3 recent orders per active customer efficiently.",
        "Explain how LLVM's register allocator lowers infinite virtual SSA registers onto physical x86-64 registers with spilling.",
        "Describe how Linux seccomp-bpf filters system calls inside a container or sandboxed child process.",
        "Explain how database isolation levels (Read Committed, Repeatable Read, Snapshot, Serializable) differ on write skew.",
        "Walk through what happens inside the OS kernel during a system call, context switch, and hardware timer interrupt.",
        "Explain how ELF dynamic linking resolves shared library symbols lazily via the PLT and GOT.",
        "Compare row-oriented storage with columnar formats like Parquet for analytical queries and dictionary compression.",
        "Explain how NAT traversal works with STUN, TURN, and ICE hole punching in peer-to-peer UDP protocols.",
        "Describe how garbage-collected runtimes implement write barriers for generational and concurrent collectors.",
        "Write a SQL recursive CTE that walks an adjacency-list org chart while detecting cycles and computing depth.",
        "Explain how NVMe command submission and completion queues achieve million-IOPS parallelism over PCIe.",
        "Describe how a Pratt parser handles operator precedence and right-associative operators cleanly.",
        "Explain how Linux hugepage transparent compaction and NUMA memory policies affect multi-socket database latency.",
        "Compare pessimistic two-phase locking (2PL) with optimistic concurrency control (OCC) under high contention.",
        "Explain how BGP autonomous systems exchange prefix routes and why route leaks cause global outages.",
        "Describe how vector clocks and CRDTs resolve concurrent edits in eventually consistent distributed systems.",
        "Explain how CPU MESI cache coherence invalidates cache lines across cores during atomic compare-and-swap.",
        "Write a SQLite schema and pragma configuration optimized for concurrent WAL readers and durable crash recovery.",
        "Explain how peephole optimization, strength reduction, and loop-invariant code motion speed up compiled loops.",
        "Describe how gRPC multiplexes protobuf streams over HTTP/2 with flow control and deadline propagation.",
        "Explain how Windows AppContainer and Job Objects restrict filesystem, network, and process limits for sandboxes.",
        "Compare ARIES crash recovery's analysis, redo, and undo phases using LSNs on dirty database pages.",
        "Explain how BPF/eBPF verifies kernel programs for termination and memory safety before JIT compilation.",
        "Describe how SIMD instruction sets (AVX2, AVX-512, NEON) accelerate UTF-8 validation and JSON parsing.",
        "Explain how Paxos and Raft differ in leader stability, log compaction via snapshots, and membership changes.",
        "Write a SQL query using FILTER and GROUPING SETS to build a single-pass multi-level sales rollup report.",
        "Explain how zero-copy sendfile and splice move bytes from disk to network sockets without userspace copies.",
        "Describe how differential dataflow and incremental view maintenance update query results in sub-millisecond time.",
        "Explain how modern branch target buffers and speculative execution interact with Spectre mitigations.",

        // 10. ML Systems, Architecture, Debugging & DevOps (50)
        "Explain how grouped-query attention (GQA) reduces KV-cache memory bandwidth while preserving model quality.",
        "Describe how rotary positional embeddings (RoPE) encode relative token distances in attention dot products.",
        "Explain how speculative decoding with tree verification guarantees exact mathematical equivalence to the target model.",
        "Compare BPE and Unigram subword tokenization, focusing on whitespace handling and code indentation.",
        "Explain the mathematics of RMSNorm versus LayerNorm and why modern transformers prefer pre-norm residual blocks.",
        "Describe how vector quantization maps high-dimensional weight blocks to compact codebook indices.",
        "Write a practical checklist for diagnosing a sudden p99 latency spike in a production microservice.",
        "Explain how property-based testing with shrinking uncovers edge cases that hand-written unit tests miss.",
        "Compare trunk-based development and git-flow for a small engineering team shipping daily desktop releases.",
        "Explain how zero-copy memory mapping (mmap) speeds up cold startup when loading multi-gigabyte model files.",
        "Describe how content-addressed SHA-256 build caches avoid redundant compilation across CI runs.",
        "Write a clear incident postmortem template covering timeline, root cause, blast radius, and preventive action items.",
        "Explain how FlashAttention tiles Q, K, and V in on-chip SRAM to avoid materializing the N-by-N attention matrix.",
        "Describe how paged KV-cache allocation eliminates internal memory fragmentation during variable-length serving.",
        "Explain the difference between per-tensor, per-channel, and group-wise symmetric INT8/INT4 weight quantization.",
        "Explain how AdamW decouples weight decay from adaptive gradient scaling compared to classic L2-regularized Adam.",
        "Describe how LoRA adapts large frozen weight matrices using low-rank A and B projections and merges at inference.",
        "Explain how continuous batching improves LLM serving throughput compared to static padding batches.",
        "Describe how flame graphs reveal CPU hotspots and how to distinguish on-CPU compute from off-CPU lock contention.",
        "Explain how deterministic fuzz testing with seed corpora catches parser crashes in binary file readers.",
        "Explain how knowledge distillation with soft-target KL divergence transfers dark knowledge beyond hard argmax labels.",
        "Describe how Walsh-Hadamard incoherent rotation spreads activation outliers evenly before 2-bit or 4-bit quantization.",
        "Explain why FP16 mixed-precision training uses dynamic loss scaling to prevent small gradients from underflowing to zero.",
        "Describe how Mixture-of-Experts (MoE) routing layers balance token load across experts with auxiliary losses.",
        "Explain how KV-cache quantization to FP8 E4M3 halves memory footprint while preserving long-context attention accuracy.",
        "Compare cosine annealing learning-rate schedules with warmup-stable-decay (WSD) schedules for transformer training.",
        "Explain how gradient checkpointing trades extra forward recomputation for sub-linear activation memory.",
        "Describe how SwiGLU feed-forward blocks differ from standard ReLU/GELU MLPs in parameter count and expressivity.",
        "Explain how prefix KV caching (radix attention) reuses shared system prompts across multi-turn agent conversations.",
        "Describe how to design a reproducible benchmark harness that separates warmup, cold-start, and steady-state latency.",
        "Explain how structured JSON decoding via grammar-constrained token masks guarantees valid schema output.",
        "Describe how semantic versioning, changelog automation, and reproducible lockfiles prevent supply-chain breakage.",
        "Explain how canary rollouts and automated error-budget rollbacks limit blast radius during service upgrades.",
        "Describe how OpenTelemetry distributed traces correlate spans across HTTP gateways, queues, and database calls.",
        "Explain how sliding-window attention (SWA) bounds KV-cache memory while full-attention layers retain global recall.",
        "Describe how multi-token prediction (MTP) heads are trained jointly and used for self-speculative decoding.",
        "Explain how to debug a subtle NaN divergence in a custom CUDA backward kernel using deterministic finite checks.",
        "Describe how Docker multi-stage builds and Nix flakes produce hermetic, minimal, bit-reproducible artifacts.",
        "Explain how top-p (nucleus), top-k, and min-p sampling reshape next-token probability distributions.",
        "Describe how blue-green database migrations safely evolve schemas without breaking live readers during rollout.",
        "Explain how roofline modeling separates compute-bound prefill kernels from memory-bandwidth-bound decode kernels.",
        "Describe how git bisect combined with an automated reproducer script pinpoints a regression commit in O(log N) runs.",
        "Explain how Activation-Aware Weight Quantization (AWQ) protects salient input channels using per-channel scaling.",
        "Describe how Chaos Engineering fault injection validates timeout budgets, retries, and circuit breakers.",
        "Explain how cosine similarity and L2 normalization enable fast hybrid BM25 + dense vector retrieval.",
        "Describe how to detect and prevent training-validation data leakage when splitting chunked document corpora.",
        "Explain how CUDA Nsight Compute metrics (DRAM throughput, L2 hit rate, warp stall reasons) guide kernel tuning.",
        "Describe how idempotency keys and transactional outbox tables prevent duplicate side effects under network retries.",
        "Explain how weight tying between input token embeddings and the output LM head saves memory and regularizes logits.",
        "Describe how software bill of materials (SBOM) generation and artifact signing verify binary provenance in CI.",

        // 11. Wave-9 Python Engineering, Stdlib, Async & Data Processing (100)
        "Write a Python function using collections.deque to compute the moving average over a fixed sliding window.",
        "Implement a Python class for an interval tree that queries all intervals intersecting a target point.",
        "Write a Python function that parses RFC 3339 timestamps into timezone-aware datetime objects with strict validation.",
        "Implement a Python context manager that captures stdout and stderr into separate in-memory string buffers.",
        "Write a Python script using csv.DictReader to aggregate monthly revenue by region and emit a sorted summary table.",
        "Implement a Python priority job scheduler using heapq that supports delayed execution timestamps and cancellation.",
        "Write a Python function that validates IPv4 and IPv6 CIDR subnets and checks whether an address belongs to a block.",
        "Implement a Python recursive directory tree printer that respects glob ignore patterns and maximum depth limits.",
        "Write a Python helper using functools.singledispatch to serialize custom domain records into canonical JSON.",
        "Implement a Python ring buffer backed by array.array for fixed-capacity float32 telemetry samples.",
        "Write a Python function that converts camelCase and PascalCase identifiers into snake_case while handling acronyms.",
        "Implement a Python retry decorator with jittered exponential backoff and configurable retryable exception types.",
        "Write a Python async TCP echo server using asyncio.start_server with per-connection idle timeouts.",
        "Implement a Python streaming XML parser using xml.etree.ElementTree.iterparse that clears processed elements to bound RAM.",
        "Write a Python function that computes cosine similarity between two sparse term-frequency dictionaries.",
        "Implement a Python weighted random sampler using prefix sums and the alias method for O(1) draws.",
        "Write a Python function that normalizes POSIX paths containing dot, double-dot, and redundant slash segments.",
        "Implement a Python multi-producer bounded queue wrapper that tracks high-water marks and drop statistics.",
        "Write a Python function that formats byte counts into human-readable KiB, MiB, and GiB strings with fixed precision.",
        "Implement a Python simple template engine supporting {{variable}} substitution and nested dot lookups.",
        "Write a Python function that finds the shortest transformation ladder between two equal-length words via BFS.",
        "Implement a Python immutable Matrix2D class supporting matrix addition, transposition, and determinant calculation.",
        "Write a Python function that decodes base32 and base64url strings while rejecting malformed padding.",
        "Implement a Python dependency injection container using type annotations and inspect.signature.",
        "Write a Python script using subprocess.run with timeouts to capture exit codes and merged logs safely.",
        "Implement a Python streaming gzip line reader that tracks decompressed byte offsets for checkpointing.",
        "Write a Python function that partitions a list of tasks across k workers to minimize the maximum load greedily.",
        "Implement a Python bi-directional dictionary class that enforces unique values and supports O(1) reverse lookup.",
        "Write a Python function that computes the Jaccard similarity and MinHash signature of two token sets.",
        "Implement a Python rate-limited async HTTP client wrapper with per-host concurrency caps.",
        "Write a Python function that detects duplicate images or files by first grouping on file size before hashing.",
        "Implement a Python state machine for parsing HTTP/1.1 chunked transfer-encoding frames incrementally.",
        "Write a Python function that generates all valid IPv4 addresses from an unpunctuated digit string using backtracking.",
        "Implement a Python event bus supporting weak-reference subscribers so callbacks do not leak memory.",
        "Write a Python function that performs run-length encoding and decoding on arbitrary byte sequences.",
        "Implement a Python immutable TrieMap supporting longest-prefix match for routing tables.",
        "Write a Python function that merges k sorted Python lists into a single sorted list without flattening first.",
        "Implement a Python deterministic UUIDv5 generator using hashlib.sha1 and namespace bytes.",
        "Write a Python function that detects cycles in a directed dependency graph and returns the exact cycle path.",
        "Implement a Python stopwatch and hierarchical profiler context manager that prints nested timing percentages.",
        "Write a Python function that extracts Markdown fenced code blocks along with their declared language tags.",
        "Implement a Python leaky-bucket traffic shaper that outputs smoothed send timestamps for bursty packets.",
        "Write a Python function that computes Pearson correlation and linear regression slope in a single streaming pass.",
        "Implement a Python thread-safe object pool with checkout timeouts and automatic health validation on return.",
        "Write a Python function that solves a 9x9 Sudoku grid using constraint propagation and minimum-remaining-values backtracking.",
        "Implement a Python tokenizer for arithmetic and comparison expressions producing typed Token dataclasses.",
        "Write a Python function that computes the longest common subsequence of two strings and reconstructs the alignment.",
        "Implement a Python hierarchical configuration loader merging defaults, TOML files, and environment overrides.",
        "Write a Python function that detects anomalies in a numeric time series using rolling z-scores and median absolute deviation.",
        "Implement a Python memoized dynamic-programming coin change solver returning the fewest coins and exact denomination counts.",
        "Write a Python function that wraps long plain-text paragraphs to a target column width while preserving indented lists.",
        "Implement a Python deterministic topological sort that breaks ties lexicographically using a min-heap.",
        "Write a Python function that computes edit scripts (insert, delete, keep) between two lists of lines.",
        "Implement a Python in-memory SQLite fixture helper for fast isolated pytest integration tests.",
        "Write a Python function that parses Cron 5-field expressions and yields the next N matching UTC timestamps.",
        "Implement a Python fixed-point Decimal money class that enforces matching currency codes on addition and subtraction.",
        "Write a Python function that compresses a sorted list of integers into delta-varint bytes and decodes it back.",
        "Implement a Python cooperative async barrier and latch using asyncio.Event.",
        "Write a Python function that computes Floyd-Warshall all-pairs shortest paths and reconstructs intermediate hops.",
        "Implement a Python LRU disk cache that stores serialized blobs by key hash and evicts oldest files above a byte quota.",
        "Write a Python function that validates Semantic Versioning 2.0 strings and implements total ordering comparison.",
        "Implement a Python streaming median estimator using the P-squared quantile algorithm in O(1) memory.",
        "Write a Python function that extracts unique hyperlinks from an HTML document using html.parser without third-party packages.",
        "Implement a Python cooperative task group with structured error aggregation and cancellation on first failure.",
        "Write a Python function that computes the minimum number of meeting rooms required for a list of booking intervals.",
        "Implement a Python graph coloring solver using DSATUR heuristic to assign registers to interfering variables.",
        "Write a Python function that checks whether a directed graph is a rooted tree and identifies the unique root.",
        "Implement a Python rolling hash (Rabin-Karp) substring searcher that handles multiple equal-length patterns.",
        "Write a Python function that transposes a sparse matrix stored in Compressed Sparse Row (CSR) format.",
        "Implement a Python safe path joiner that rejects path traversal escapes outside a configured workspace root.",
        "Write a Python function that evaluates a postfix Reverse Polish Notation expression with error reporting on underflow.",
        "Implement a Python write-behind batcher that flushes accumulated records either at N items or every T milliseconds.",
        "Write a Python function that computes the edit distance with Damerau transpositions for spellcheck suggestions.",
        "Implement a Python lightweight pub-sub broker over asyncio queues with topic wildcards like metrics.*.latency.",
        "Write a Python function that builds a Huffman coding tree from byte frequencies and encodes and decodes payloads.",
        "Implement a Python thread-safe expiring key-value store with lazy eviction and periodic background sweeping.",
        "Write a Python function that parses HTTP Cache-Control headers into a structured directive dictionary.",
        "Implement a Python bipartite graph checker using two-coloring BFS that returns an odd cycle if non-bipartite.",
        "Write a Python function that samples stratified train, validation, and test splits preserving class proportions.",
        "Implement a Python compact bit-array class supporting set, clear, test, popcount, and bitwise range scans.",
        "Write a Python function that reconciles two directory manifests and produces a minimal sync plan of copies and deletes.",
        "Implement a Python async connection pool with max size, idle reaping, and clean drain on shutdown.",
        "Write a Python function that solves the N-Queens placement problem using bitmask pruning and counts all solutions.",
        "Implement a Python deterministic seeded shuffle and weighted reservoir sampling helper.",
        "Write a Python function that converts nested JSON objects into flattened Parquet-friendly tabular rows.",
        "Implement a Python parser for simple S-expressions returning nested tuples, numbers, and symbols.",
        "Write a Python function that computes the maximum flow in a directed capacity network using Edmonds-Karp.",
        "Implement a Python diagnostic logger that redacts secret tokens and API keys using compiled regex patterns.",
        "Write a Python function that builds a balanced AVL tree from a sorted array and verifies height bounds.",
        "Implement a Python multi-key composite index over in-memory dataclass records for fast range filtering.",
        "Write a Python function that computes TF-IDF weights over a corpus of short documents and returns top-k matches.",
        "Implement a Python watchdog timer class that invokes a callback if not reset before its deadline.",
        "Write a Python function that detects palindromic substrings in linear time using Manacher's algorithm.",
        "Implement a Python deterministic finite state machine for validating floating-point number literals.",
        "Write a Python function that computes the minimum window substring containing all characters of a target multiset.",
        "Implement a Python immutable Directed Acyclic Graph (DAG) with ancestor and descendant queries.",
        "Write a Python function that converts Markdown tables into aligned plain-text ASCII tables.",
        "Implement a Python streaming checksum verifier supporting SHA-256 and BLAKE2b over chunked file reads.",
        "Write a Python function that finds the k most frequent elements in a stream using bucket sort in O(n) time.",
        "Implement a Python clean plugin registry using entry points or class decorators with duplicate-name rejection.",

        // 12. Wave-9 Rust Systems, Traits, Async & Parsers (60)
        "Write a Rust trait and generic implementation for an append-only write-ahead log with CRC32 record framing.",
        "Implement a Rust custom Iterator over UTF-8 lines from a BufRead source that reuses a single String buffer.",
        "Write a Rust module implementing a fixed-size circular buffer over [MaybeUninit<T>; N] with safe drop logic.",
        "Explain how Rust's Send and Sync marker traits interact with Arc, Mutex, Rc, and RefCell.",
        "Write a Rust nom-free hand-written parser for key=value environment files supporting quoted escapes.",
        "Implement a Rust async Tokio TCP proxy that forwards bidirectional streams with graceful half-close handling.",
        "Write a Rust newtype wrapper for validated filesystem paths that prevents directory traversal outside a root.",
        "Explain how Rust's Drop order works for struct fields, local variables, tuples, and ManuallyDrop.",
        "Implement a Rust arena-backed N-ary tree supporting preorder traversal and subtree removal by handle.",
        "Write a Rust CLI subcommand dispatcher using enums and exhaustive match with structured exit codes.",
        "Implement a Rust streaming SHA-256 hash-chained audit log verifier that detects tampered entries.",
        "Explain how Rust's From, TryFrom, Into, and AsRef traits keep API boundaries ergonomic without hidden clones.",
        "Write a Rust bounded actor mailbox using tokio::sync::mpsc with backpressure and oneshot reply channels.",
        "Implement a Rust bit-packed bloom filter with configurable hash count and zero heap reallocations after creation.",
        "Write a Rust procedural-macro-free state machine using enum transitions for an HTTP/1.1 keep-alive connection.",
        "Explain how Rust's Cow<'a, str> eliminates unnecessary heap allocations when most strings need no escaping.",
        "Implement a Rust comparison-free LSD radix sort for slices of u32 keys using four 8-bit counting passes.",
        "Write a Rust JSON-RPC 2.0 request and response frame codec handling Content-Length headers for LSP servers.",
        "Explain how Rust's PhantomData communicates variance and drop-check invariants in generic wrapper types.",
        "Implement a Rust token bucket rate limiter protected by a Mutex using std::time::Instant monotonic clocks.",
        "Write a Rust small-string interner that maps unique strings to compact u32 symbols with O(1) lookup.",
        "Explain how Rust's #[non_exhaustive] attribute protects library crates against breaking semver on enum additions.",
        "Implement a Rust parallel directory walker using std::thread::scope and a shared work-stealing queue.",
        "Write a Rust typed error hierarchy with thiserror that preserves source error chains and machine-readable codes.",
        "Implement a Rust interval map that merges adjacent and overlapping [u64, u64) ranges inside a BTreeMap.",
        "Explain how Rust's orphan rule governs trait implementations and when the newtype pattern is required.",
        "Write a Rust lock-free sequence counter (seqlock) for single-writer multi-reader telemetry snapshots.",
        "Implement a Rust streaming gzip or RLE frame decoder implementing std::io::Read.",
        "Write a Rust generic LRU cache using a Vec-backed doubly linked list and HashMap index table.",
        "Explain how Rust's MIRI interpreter detects undefined behavior in raw pointer arithmetic and Stacked Borrows.",
        "Implement a Rust async rate-limited batch flusher using tokio::select! and tokio::time::interval.",
        "Write a Rust deterministic seeded PRNG (SplitMix64 + Xoshiro256PlusPlus) implementing a clean Rng trait.",
        "Implement a Rust zero-allocation glob pattern matcher supporting *, ?, and character classes [a-z].",
        "Explain how Rust's dyn Trait object safety rules work and why generic methods cannot be dispatched dynamically.",
        "Write a Rust slab allocator returning generational indices (index + generation) to prevent ABA handle reuse.",
        "Implement a Rust persistent immutable stack with Arc nodes supporting O(1) push, pop, and cheap forks.",
        "Write a Rust structured diff engine comparing two slices of lines using patience diff heuristics.",
        "Explain how Rust's Cargo workspace resolver unifies feature flags and how to audit duplicate crate versions.",
        "Implement a Rust mmap-friendly binary file header parser with explicit little-endian byte decoding.",
        "Write a Rust async graceful shutdown coordinator using tokio::sync::watch channels across background tasks.",
        "Implement a Rust trie-based autocomplete engine storing UTF-8 byte prefixes and top-k frequency weights.",
        "Explain how Rust's std::sync::OnceLock and LazyLock enable safe one-time global initialization.",
        "Write a Rust fixed-point Q16.16 arithmetic type implementing Add, Sub, Mul, Div, and Saturating ops.",
        "Implement a Rust deterministic simulation clock trait so timeout-heavy networking code tests run in milliseconds.",
        "Write a Rust incremental line-buffered stdout/stderr multiplexer for supervising child processes.",
        "Explain how Rust's MaybeUninit allows initializing large fixed arrays on the stack without default values.",
        "Implement a Rust compact bitset over Vec<u64> supporting set, union, intersect, and trailing-zero iteration.",
        "Write a Rust HTTP query-string parser and percent-decoder returning key-value pairs cleanly.",
        "Implement a Rust circuit breaker wrapper around fallible async closures with configurable failure thresholds.",
        "Explain how Rust's #[repr(C)], #[repr(transparent)], and #[repr(align(64))] control struct memory layout.",
        "Write a Rust thread-safe metrics registry supporting atomic counters, gauges, and logarithmic histograms.",
        "Implement a Rust simple TOML subset parser handling sections, arrays, strings, integers, and booleans.",
        "Write a Rust streaming NDJSON filter that evaluates field predicates and writes matching lines to a BufWriter.",
        "Explain how Rust's std::io::IoSlice enables vectored write_vectored syscalls to avoid buffer concatenation.",
        "Implement a Rust topological task runner that detects circular dependencies and runs ready nodes concurrently.",
        "Write a Rust custom Debug formatter that masks sensitive credential fields while displaying public metadata.",
        "Implement a Rust bounded priority queue that keeps only the top-k highest scoring items from a stream.",
        "Write a Rust atomic file writer that flushes to a sibling temp file, calls sync_all, and renames atomically.",
        "Explain how Rust's panic=abort versus panic=unwind affects binary size, FFI safety, and stack unwinding.",
        "Implement a Rust minimal RESP (Redis Serialization Protocol) incremental frame parser over byte slices.",

        // 13. Wave-9 C++20/23 & CUDA GPU Architecture (70)
        "Write a CUDA kernel that computes row-wise LayerNorm in a single pass using Welford's online variance algorithm.",
        "Explain how CUDA warp-level __shfl_down_sync reductions avoid shared-memory synchronization inside a 32-lane warp.",
        "Implement a C++20 thread-safe bounded blocking queue using std::mutex and two std::condition_variable instances.",
        "Write a CUDA kernel implementing a fused bias-add + GELU activation with vectorized float4 loads and stores.",
        "Explain how NVIDIA Ada Lovelace L2 cache line allocation, sector fetches (32B), and coalesced 128B transactions work.",
        "Implement a C++20 move-only unique_resource RAII template suitable for wrapping CUDA streams and events.",
        "Write a CUDA kernel that performs quantized INT4-to-FP16 unpacking in registers using bitwise shift and mask ops.",
        "Explain how CUDA asynchronous memory allocation (cudaMallocAsync and memory pools) reduces allocation stalls.",
        "Implement a C++20 lock-free ring buffer for variable-length binary frames with wrap-around padding markers.",
        "Write a CUDA warp-cooperative top-k selection kernel for small k (k <= 8) over a 4096-element logit vector.",
        "Explain the differences between CUDA PTX virtual registers and SASS physical hardware registers on sm_89.",
        "Implement a C++20 fixed-capacity inline string class supporting SSO up to 23 bytes with constexpr construction.",
        "Write a CUDA block-level parallel stream compaction kernel using warp ballot and exclusive prefix sums.",
        "Explain how CUDA __ldg read-only cache loads differ from __ldcs streaming loads on memory-bound GEMV kernels.",
        "Implement a C++20 intrusive reference-counted smart pointer with atomic acquire-release destruction ordering.",
        "Write a CUDA kernel that fuses rotary positional embedding (RoPE) directly into Q and K KV-cache writes.",
        "Explain how C++20 std::atomic_ref allows atomic operations on existing aligned non-atomic memory regions.",
        "Write a CUDA segmented reduction kernel that sums variable-length contiguous segments in parallel.",
        "Explain how NVIDIA Nsight Systems timelines reveal CPU launch gaps, PCIe stalls, and idle GPU bubbles.",
        "Implement a C++20 compile-time perfect hash table over a small static list of protocol command strings.",
        "Write a CUDA kernel computing pairwise Euclidean distances between two small point clouds using shared-memory tiling.",
        "Explain how CUDA cooperative groups (cg::tiled_partition<16>) simplify sub-warp reductions cleanly.",
        "Implement a C++20 generic object pool backed by chunked slabs that never invalidates pointers on growth.",
        "Write a CUDA kernel implementing an in-place 64-point Fast Walsh-Hadamard Transform using warp __shfl_xor_sync.",
        "Explain how C++20 concepts and requires clauses produce clearer template diagnostics than SFINAE enable_if.",
        "Write a CUDA kernel that converts FP32 tensors to FP8 E4M3 with per-block scaling and clamping to finite max.",
        "Explain how PCIe Gen4 x8 versus x16 bandwidth caps host-to-device streaming for large out-of-core LLM layers.",
        "Implement a C++20 zero-copy binary reader over std::span<const std::byte> using std::memcpy for unaligned fields.",
        "Write a CUDA warp-specialized producer-consumer kernel pattern using shared memory ring buffers.",
        "Explain how CUDA persistent kernels reduce grid launch overhead when processing many tiny work items.",
        "Implement a C++20 hierarchical timing wheel or min-heap scheduler for cancelling timed callbacks.",
        "Write a CUDA kernel implementing parallel radix sort pass over 4-bit digits using shared-memory histograms.",
        "Explain why C++ exception unwinding tables affect binary size and how noexcept enables move optimizations in std::vector.",
        "Write a CUDA kernel that computes per-group (G=32) symmetric Q8_1 quantization blocks with scale and sum.",
        "Explain how CUDA L1/shared memory carveout (cudaFuncAttributePreferredSharedMemoryCarveout) trades cache for SRAM.",
        "Implement a C++20 flat_map over sorted contiguous std::vector storage for cache-friendly small lookups.",
        "Write a CUDA kernel computing a 2D separable Gaussian blur using shared-memory halo loading.",
        "Explain how C++20 three-way comparison (<=>) synthesizes relational operators and handles strong vs partial ordering.",
        "Write a CUDA kernel that gathers scattered embedding rows and applies RMSNorm in one fused global pass.",
        "Explain how warp scheduler issue stalls (long scoreboard, barrier, math pipe throttle) diagnose GPU bottlenecks.",
        "Implement a C++20 deterministic arena-backed JSON DOM parser with zero per-node malloc calls.",
        "Write a CUDA kernel that fuses SwiGLU activation directly with Q8_1 quantization to cut memory traffic in half.",
        "Explain how C++20 std::latch and std::barrier coordinate multi-threaded phases without manual mutexes.",
        "Write a CUDA kernel performing batched dot products for grouped-query attention (GQA) decode with online softmax.",
        "Explain how GPU instruction-level parallelism (ILP) via 2x or 4x loop unrolling hides FMA and load latency.",
        "Implement a C++20 bit-stream reader and writer for variable-width Huffman or Golomb-Rice codes.",
        "Write a CUDA kernel that computes cross-entropy and softmax backward gradients in registers without extra passes.",
        "Explain how C++ template explicit instantiation reduces compile times and duplicate symbols across translation units.",
        "Write a CUDA kernel implementing sparse matrix-vector multiplication (SpMV) in CSR format with warp-per-row mapping.",
        "Explain how cudaHostAllocMapped zero-copy host memory works over PCIe for small random-access lookup tables.",
        "Implement a C++20 thread-local scratchpad allocator that resets automatically at the end of each request scope.",
        "Write a CUDA kernel that computes L2 norm squared across a large parameter vector with two-stage reduction.",
        "Explain how C++20 std::jthread and std::stop_token enable cooperative thread cancellation cleanly.",
        "Write a CUDA kernel implementing AdamW weight updates with decoupled decay and global gradient norm clipping.",
        "Explain how memory coalescing breaks down on strided column accesses and how shared-memory staging restores bandwidth.",
        "Implement a C++20 compact Robin Hood hash set using power-of-two capacity and Fibonacci hashing.",
        "Write a CUDA kernel that dequantizes 2-bit lookup-table weights using constant or shared-memory 4-entry palettes.",
        "Explain how C++20 designated initializers and aggregate initialization eliminate fragile positional constructors.",
        "Write a CUDA kernel that fuses residual addition, RMSNorm, and FP16 conversion for transformer block boundaries.",
        "Explain how CUDA dynamic parallelism differs from CUDA Graphs and when each is appropriate.",
        "Implement a C++20 lock-free single-writer multi-reader double buffer for live configuration hot-reloading.",
        "Write a CUDA kernel computing cosine similarity and SmoothL1 loss + backward gradient in a single block reduction.",
        "Explain how MSVC /W3 /WX and nvcc -Xptxas=-v help catch silent truncation bugs and register spills early.",
        "Write a CUDA kernel that packs 8-bit quantized weights into 4-bit nibbles with per-32-element FP16 scales.",
        "Explain how C++20 std::format achieves type-safe formatting without iostream locale overhead.",
        "Write a CUDA kernel implementing multi-head attention score masking for tree-structured speculative verification.",
        "Explain how GPU occupancy drops when a kernel allocates per-thread local arrays that spill to local memory.",
        "Implement a C++20 high-resolution benchmark timer using std::chrono::steady_clock with warmup and percentile stats.",
        "Write a CUDA kernel that checks a float buffer for NaN or Inf values and writes the first offending index atomically.",
        "Explain how CUDA stream priorities allow latency-critical inference kernels to preempt background weight transfers.",

        // 14. Wave-9 TypeScript, JavaScript & Web Engineering (60)
        "Write a TypeScript discriminated union and exhaustive assertNever helper for modeling async data loading states.",
        "Implement a TypeScript bounded concurrent promise mapper (pMap) that preserves input order and supports AbortSignal.",
        "Write a TypeScript immutable store with selector memoization and fine-grained subscription notifications.",
        "Explain how the JavaScript event loop prioritizes microtasks (Promises) ahead of macrotasks (setTimeout, I/O).",
        "Implement a TypeScript recursive JSON schema type guard generator for runtime validation of API payloads.",
        "Write a TypeScript custom iterable class that paginates cursor-based REST API endpoints lazily with async generators.",
        "Explain how TypeScript template literal types can enforce strict CSS spacing token names at compile time.",
        "Implement a TypeScript virtualized list window calculator that maps scroll offset to visible item indices.",
        "Write a TypeScript retry-with-backoff fetch wrapper that respects HTTP Retry-After headers and jitter.",
        "Explain how JavaScript WeakMap and WeakRef prevent memory leaks in DOM metadata caches.",
        "Implement a TypeScript undo-redo command history stack with command coalescing for rapid text edits.",
        "Write a TypeScript URL router supporting static segments, dynamic :id parameters, and wildcard * fallbacks.",
        "Explain how TypeScript's satisfies operator validates object shapes without widening literal property types.",
        "Implement a TypeScript streaming NDJSON decoder using TransformStream<Uint8Array, unknown>.",
        "Write a TypeScript keyboard shortcut manager supporting modifier chords, scopes, and platform Meta/Ctrl normalization.",
        "Explain how ES module static imports enable tree-shaking in bundlers like Vite, esbuild, and Rollup.",
        "Implement a TypeScript deterministic topological sort for computing reactive spreadsheet cell recalculation order.",
        "Write a TypeScript deep-equal comparison function handling plain objects, arrays, Dates, Maps, and Sets.",
        "Explain how Web Cryptography API (crypto.subtle) computes HMAC-SHA256 signatures and AES-GCM encryption.",
        "Implement a TypeScript priority task queue with cancellation tokens and concurrency limits.",
        "Write a TypeScript CSS design token compiler that turns a nested JSON token tree into CSS custom properties.",
        "Explain how browser layout thrashing happens when DOM reads and writes interleave, and how requestAnimationFrame fixes it.",
        "Implement a TypeScript ring buffer logger that retains the last N structured telemetry entries for crash reports.",
        "Write a TypeScript class implementing a reactive observable signal with automatic dependency tracking.",
        "Explain how TypeScript variance annotations (in T, out T) document and speed up generic type checking.",
        "Implement a TypeScript multipart/form-data streaming serializer without loading entire files into memory.",
        "Write a TypeScript trie-based command palette fuzzy matcher that scores consecutive character runs and highlights indices.",
        "Explain how Content Security Policy (CSP) nonces and strict-dynamic mitigate XSS attacks in modern web apps.",
        "Implement a TypeScript WebSocket client with automatic reconnection, heartbeat pings, and outbound message queuing.",
        "Write a TypeScript utility that parses semantic version ranges (^1.2.3, ~1.2.3, >=1.0.0 <2.0.0) and selects max match.",
        "Explain how JavaScript Structured Clone transfers ArrayBuffers across postMessage boundaries with zero copy.",
        "Implement a TypeScript typed PubSub channel where publish and subscribe enforce payload types per topic key.",
        "Write a TypeScript date-range interval merger that combines overlapping calendar availability blocks.",
        "Explain how React reconciliation uses stable keys to preserve component state and avoid unnecessary DOM remounts.",
        "Implement a TypeScript sliding-window rate limiter suitable for an edge worker or API gateway middleware.",
        "Write a TypeScript Markdown inline parser converting **bold**, *italic*, `code`, and [links](url) into an AST.",
        "Explain how IntersectionObserver implements infinite scrolling and lazy image loading without scroll event jank.",
        "Implement a TypeScript finite-state machine for drag-and-drop reordering with pointer capture and keyboard fallback.",
        "Write a TypeScript generic binary heap (min-heap) with custom comparator and O(n) heapify construction.",
        "Explain how TypeScript's noUncheckedIndexedAccess compiler flag catches subtle array and record undefined bugs.",
        "Implement a TypeScript batched GraphQL or RPC DataLoader that coalesces per-tick key lookups into one request.",
        "Write a TypeScript helper that sanitizes user-provided URLs by allowing only https, http, and mailto protocols.",
        "Explain how IndexedDB transactions, object stores, and cursor indexes persist structured offline client data.",
        "Implement a TypeScript structured diff viewer model that groups unchanged context lines around edited hunks.",
        "Write a TypeScript strict CSV serializer and parser handling RFC 4180 doubled quotes and embedded newlines.",
        "Explain how ResizeObserver tracks element box changes cleanly for responsive canvas charts and split panes.",
        "Implement a TypeScript dependency injection registry with typed tokens and scoped child containers.",
        "Write a TypeScript async mutex and read-write lock to coordinate concurrent IndexedDB or cache updates.",
        "Explain how Source Maps encode VLQ mappings from minified bundle columns back to original TypeScript lines.",
        "Implement a TypeScript color contrast checker computing WCAG 2.1 relative luminance and AA/AAA pass ratios.",
        "Write a TypeScript deterministic hash function (FNV-1a 32-bit) for stable client-side feature flag bucketing.",
        "Explain how HTTP CORS preflight OPTIONS requests work and which headers trigger a preflight check.",
        "Implement a TypeScript streaming Server-Sent Events (SSE) client with Last-Event-ID resumption.",
        "Write a TypeScript typed query-builder helper for composing safe URL search parameters from optional filters.",
        "Explain how BroadcastChannel synchronizes session state and theme updates across open browser tabs.",
        "Implement a TypeScript bidirectional RTL/LTR text direction utility for internationalized UI layouts.",
        "Write a TypeScript lightweight virtual DOM diffing sketch comparing element tags, attributes, and keyed children.",
        "Explain how JavaScript Proxy traps intercept property reads and writes for reactive state or validation layers.",
        "Implement a TypeScript stopwatch and performance mark collector reporting frame-time p95 metrics.",
        "Write a TypeScript AST walker that extracts all TODO and FIXME annotations with line numbers from source text.",

        // 15. Wave-9 Go Backend, Networking & Systems (50)
        "Write a Go HTTP reverse proxy handler that injects request IDs, enforces upstream timeouts, and logs status codes.",
        "Implement a Go context-aware fan-in multiplexer that merges N input channels into one without goroutine leaks.",
        "Write a Go struct validator using reflection to check required fields, string length bounds, and numeric ranges.",
        "Explain how Go's sync.Pool reduces GC allocation pressure for short-lived byte buffers under high HTTP load.",
        "Implement a Go consistent hash ring supporting weighted nodes and O(log N) key lookup via sort.Search.",
        "Write a Go CLI subcommand runner using flag.FlagSet with structured JSON or human-readable output modes.",
        "Explain how Go's race detector instruments memory accesses using ThreadSanitizer vector clocks.",
        "Implement a Go bounded worker pool that processes jobs concurrently and returns ordered results or the first error.",
        "Write a Go net.Conn wrapper that tracks total bytes read/written atomically and enforces per-operation idle deadlines.",
        "Explain how Go slices share backing arrays and why appending to a subslice can silently overwrite parent elements.",
        "Implement a Go file-backed write-ahead log with length-prefixed CRC32 records and crash-recovery truncation.",
        "Write a Go HTTP middleware for structured request logging with response status capture and latency histograms.",
        "Explain how Go's context.Context tree propagates cancellation signals and deadlines across RPC boundaries.",
        "Implement a Go generic ring buffer over a fixed slice supporting Push, Pop, Peek, and Len.",
        "Write a Go TCP line-protocol server with per-client read limits, idle timeouts, and clean WaitGroup shutdown.",
        "Explain how Go's embed package bundles static templates and assets directly into a single self-contained binary.",
        "Implement a Go circuit breaker state machine using atomic operations and monotonic timestamps.",
        "Write a Go streaming JSON array decoder using json.NewDecoder to process gigabyte payloads in constant memory.",
        "Explain how Go's sync.Once and sync.OnceValue guarantee thread-safe lazy initialization.",
        "Implement a Go concurrent directory tree hasher that walks files and computes deterministic Merkle digests.",
        "Write a Go retry helper with exponential backoff, full jitter, and immediate exit on context cancellation.",
        "Explain how Go's pprof CPU, heap, goroutine, and mutex profiles diagnose production bottlenecks.",
        "Implement a Go generic thread-safe TTL cache with background expiration sweeping and manual invalidation.",
        "Write a Go HTTP chunked file downloader with range resume support and SHA-256 integrity verification.",
        "Explain how Go's io.Pipe connects an io.Writer producer directly to an io.Reader consumer without buffering.",
        "Implement a Go sliding-window log rate limiter per API key backed by a sharded map.",
        "Write a Go structured slog handler that masks secret keys and emits compact single-line JSON.",
        "Explain how Go's errgroup.WithContext cancels sibling goroutines automatically when one worker fails.",
        "Implement a Go generic doubly linked list and O(1) LRU cache with eviction callback hooks.",
        "Write a Go DNS wire-format header and domain-name label encoder/decoder with compression pointer handling.",
        "Explain how Go's select statement picks pseudo-randomly among multiple ready channels and how default enables non-blocking ops.",
        "Implement a Go batched database writer that flushes accumulated events on batch size or timer tick.",
        "Write a Go health-check aggregator that probes multiple dependencies in parallel with individual timeouts.",
        "Explain how Go's errors.Is, errors.As, and %w wrapping enable inspecting nested error chains.",
        "Implement a Go bloom filter with FNV-1a double hashing and serialization to an io.Writer.",
        "Write a Go graceful signal handler using signal.NotifyContext for SIGINT and SIGTERM.",
        "Explain how Go's memory model defines happens-before edges across channel sends, receives, and sync primitives.",
        "Implement a Go generic topological sorter for DAG tasks that reports exact cycle members on failure.",
        "Write a Go SSE (Server-Sent Events) HTTP handler that streams heartbeats and flushes via http.Flusher.",
        "Explain how Go's build tags and internal/ packages enforce clean architecture boundaries across modules.",
        "Implement a Go concurrent port scanner or TCP reachability checker with bounded semaphore concurrency.",
        "Write a Go deterministic mock clock interface so retry and rate-limiter unit tests run instantaneously.",
        "Explain how Go's interface satisfaction is implicit and how compile-time var _ Interface = (*Impl)(nil) assertions work.",
        "Implement a Go multipart file upload HTTP handler that streams directly to disk with a max-size limit.",
        "Write a Go zero-allocation byte-slice tokenizer for splitting key=value logfmt lines.",
        "Explain how Go's table-driven tests and t.Parallel() catch concurrency issues and scale test coverage.",
        "Implement a Go bounded semaphore using a buffered struct{} channel with Acquire(ctx) and Release().",
        "Write a Go simple cron schedule parser that computes the next run duration from a given time.Time.",
        "Explain how Go's cgo boundary incurs thread-switching overhead and when pure-Go implementations win.",
        "Implement a Go binary varint framing codec over bufio.Reader and bufio.Writer with max-frame protection.",

        // 16. Wave-9 SQL, Databases & Data Modeling (50)
        "Write a PostgreSQL query using DENSE_RANK to find the second highest salary in every department without subqueries.",
        "Explain how composite B-tree index column ordering affects equality predicates versus range predicates.",
        "Write a SQL query using LAG and LEAD to compute session duration and idle gaps from clickstream timestamps.",
        "Explain how PostgreSQL VACUUM, autovacuum, and visibility maps reclaim dead tuples and prevent XID wraparound.",
        "Write a SQLite schema using WITHOUT ROWID and STRICT tables for a compact key-value metadata store.",
        "Explain how covering indexes (INCLUDE columns) enable index-only scans that skip heap table fetches.",
        "Write a PostgreSQL query using JSONB operators and GIN indexes to filter nested event attributes efficiently.",
        "Explain how database connection poolers like PgBouncer differ between session pooling and transaction pooling.",
        "Write a SQL query that computes a 30-day moving average of daily active users while filling missing calendar dates via generate_series.",
        "Explain how partial indexes reduce index size and write overhead on tables with skewed status columns.",
        "Write a PostgreSQL UPSERT statement using INSERT ... ON CONFLICT DO UPDATE with conditional version checks.",
        "Explain how EXPLAIN (ANALYZE, BUFFERS) distinguishes sequential scans, bitmap heap scans, and cache hits vs disk reads.",
        "Write a SQL query using PERCENTILE_CONT to compute p50, p95, and p99 API latency grouped by endpoint.",
        "Explain how foreign key indexes prevent full table scans during parent row deletes and cascading updates.",
        "Write a SQLite trigger pair that maintains an FTS5 external-content full-text index automatically on insert, update, and delete.",
        "Explain how range partitioning and partition pruning speed up time-series queries and instant old-data drops.",
        "Write a PostgreSQL query using EXCLUDE USING gist with daterange to prevent overlapping room reservations at the DB level.",
        "Explain how correlated subqueries can degrade into O(N*M) nested loops and how rewriting to a JOIN or CTE fixes them.",
        "Write a SQL query that identifies duplicate customer accounts sharing normalized email or phone numbers.",
        "Explain how keyset (cursor) pagination using WHERE (created_at, id) < (?, ?) beats OFFSET on deep pages.",
        "Write a PostgreSQL query using advisory locks to coordinate singleton background jobs across stateless app servers.",
        "Explain how SQLite WAL checkpoint modes (PASSIVE, FULL, RESTART, TRUNCATE) interact with long-running readers.",
        "Write a SQL query that pivots quarterly sales rows into Q1, Q2, Q3, Q4 columns using conditional SUM(CASE WHEN ...).",
        "Explain how histogram buckets and MCV (most common values) statistics in pg_stats guide join selectivity estimates.",
        "Write a PostgreSQL schema for a double-entry financial ledger enforcing balanced debits and credits via constraints.",
        "Explain how SELECT FOR UPDATE SKIP LOCKED implements a reliable concurrent job queue directly inside Postgres.",
        "Write a SQL query that computes cumulative revenue and percentage-of-total contribution per product category.",
        "Explain how bloom, BRIN, GIN, and GiST index types in PostgreSQL serve different data access patterns.",
        "Write a SQL migration strategy for renaming a heavily queried column with zero downtime across rolling deploys.",
        "Explain how write skew occurs under Snapshot Isolation and how Serializable Snapshot Isolation (SSI) detects it.",
        "Write a SQLite query using json_each to normalize a JSON array column into relational rows for aggregation.",
        "Explain how prepared statements reduce parse/plan overhead and prevent SQL injection by separating code from parameters.",
        "Write a PostgreSQL query using recursive CTEs to compute bill-of-materials total component quantities.",
        "Explain how hot-page contention happens with monotonic primary keys and how UUIDv7 compares to UUIDv4 for B-tree locality.",
        "Write a SQL query that detects funnel conversion drop-off across four ordered user onboarding events.",
        "Explain how database deadlocks occur between two transactions updating rows in opposite order and how deterministic locking prevents them.",
        "Write a PostgreSQL query using DISTINCT ON to fetch the single latest status event per device efficiently.",
        "Explain how materialized views with REFRESH CONCURRENTLY trade freshness for sub-millisecond dashboard reads.",
        "Write a SQL query that reconciles two ledger tables with FULL OUTER JOIN and flags mismatched or missing amounts.",
        "Explain how SQLite busy_timeout and BEGIN IMMEDIATE transactions avoid SQLITE_BUSY write-upgrade failures.",
        "Write a PostgreSQL query using array_agg and string_agg with ORDER BY to summarize tags per article.",
        "Explain how toast (The Oversized-Attribute Storage Technique) compresses and stores large text or JSONB values out-of-line.",
        "Write a SQL query that assigns users into decile spending buckets using NTILE(10) and reports bucket bounds.",
        "Explain how logical replication streams row-level WAL changes for zero-downtime upgrades and CDC pipelines.",
        "Write a SQLite query using recursive CTEs to generate a calendar lookup table with weekday and ISO week columns.",
        "Explain how nullable columns affect NOT IN subqueries in three-valued SQL logic and why NOT EXISTS is safer.",
        "Write a PostgreSQL query using MERGE to synchronize a staging CSV table into a production dimension table.",
        "Explain how fillfactor tuning enables Heap-Only Tuple (HOT) updates that avoid index churn on frequently updated rows.",
        "Write a SQL query that finds pairs of products most frequently purchased together in the same order basket.",
        "Explain how temporal tables with valid_from and valid_to ranges support point-in-time historical audits.",

        // 17. Wave-9 Bash, Linux, PowerShell, Git, DevOps & Security (60)
        "Write a POSIX-safe Bash script using set -euo pipefail and trap cleanup to archive logs older than 14 days.",
        "Explain how Linux hard links differ from symbolic links regarding inodes, cross-filesystem targets, and deletion.",
        "Write a PowerShell script that recursively finds the 20 largest files in a directory and prints sizes in MiB.",
        "Explain how git worktree add isolates parallel branches in separate directories while sharing a single object database.",
        "Write a Bash one-liner pipeline using awk and sort to summarize top 10 HTTP 5xx endpoints from an nginx access log.",
        "Explain how Linux file permissions, setuid, sticky bit, and umask control access on shared directories.",
        "Write a GitHub Actions workflow YAML with path filters, dependency caching, and matrix builds on Linux and Windows.",
        "Explain how SSH agent forwarding, ProxyJump, and Ed25519 keys secure access to bastion hosts.",
        "Write a PowerShell function that safely retries a flaky CLI command up to N times while checking $LASTEXITCODE.",
        "Explain how Linux systemd unit files configure restart backoff, WatchdogSec, ProtectSystem, and MemoryMax.",
        "Write a Bash script that validates JSON files in a repository using jq and reports exact failing filenames.",
        "Explain how git rebase --onto moves a feature branch cleanly onto a new upstream base without replaying old commits.",
        "Write a Dockerfile using multi-stage builds, non-root user creation, and distroless final image for a Go or Rust binary.",
        "Explain how Linux strace and lsof diagnose missing shared libraries, permission errors, and leaked file descriptors.",
        "Write a PowerShell script that converts all CRLF line endings in tracked source files to LF without touching binary assets.",
        "Explain how Ed25519 digital signatures and SHA-256 checksum manifests verify release binaries against tampering.",
        "Write a Bash script using find -print0 and xargs -0 to safely process filenames containing spaces and quotes.",
        "Explain how git reflog recovers commits lost after an accidental reset or deleted branch.",
        "Write a Linux iptables or nftables ruleset that allows loopback and established connections while dropping unsolicited inbound traffic.",
        "Explain how OAuth 2.0 Authorization Code flow with PKCE prevents authorization code interception on native desktop apps.",
        "Write a PowerShell script that inspects listening TCP ports and maps each port to its owning process name and PID.",
        "Explain how Linux overlayfs stacks read-only lower layers and a writable upper layer for container filesystems.",
        "Write a Bash script that monitors disk usage across mount points and alerts when any partition exceeds 85 percent.",
        "Explain how git cherry-pick, git revert, and git merge --squash differ in commit history and conflict handling.",
        "Write a Makefile with automatic header dependency tracking (.d files), phony targets, and parallel-safe build dirs.",
        "Explain how mTLS (mutual TLS) authenticates both client and server certificates in zero-trust service meshes.",
        "Write a Bash script that computes a deterministic directory tree checksum ignoring .git and build directories.",
        "Explain how Linux procfs (/proc/<pid>/status, smaps, fd) exposes live process memory maps and open handles.",
        "Write a PowerShell script that verifies SHA-256 hashes of downloaded installer artifacts against a CHECKSUMS file.",
        "Explain how rate limiting, account lockout jitter, and Argon2id password hashing defend login endpoints.",
        "Write a Bash pre-commit hook that blocks commits containing private key headers or high-entropy API tokens.",
        "Explain how Linux cgroups v2 memory.high and memory.max throttle runaway processes before triggering OOM kill.",
        "Write a Nix flake.nix skeleton defining a reproducible devShell and package derivation for a Rust CLI tool.",
        "Explain how DNSSEC signs DNS resource records with RRSIG and DS chains to prevent cache poisoning.",
        "Write a Bash script that rotates a log file atomically using copytruncate versus rename + SIGHUP reload.",
        "Explain how Windows DPAPI and Linux Secret Service / Keyring protect local credentials at rest.",
        "Write a PowerShell script that parses git status --porcelain and summarizes staged, modified, and untracked counts.",
        "Explain how Linux perf stat and perf record measure IPC, LLC cache misses, and branch mispredictions.",
        "Write a Bash script using curl with --fail-with-body and --retry to poll a service readiness endpoint with timeout.",
        "Explain how Supply-chain Levels for Software Artifacts (SLSA) provenance attestations work in CI pipelines.",
        "Write a Linux cron and systemd.timer comparison showing how randomized delay prevents thundering-herd spikes.",
        "Explain how HTTP Strict Transport Security (HSTS), Secure, HttpOnly, and SameSite cookies harden web sessions.",
        "Write a Bash script that diffs two sorted environment dumps while redacting values of variables matching *_KEY or *_TOKEN.",
        "Explain how git shallow clones (--depth=1) and partial clones (--filter=blob:none) accelerate monorepo CI checkouts.",
        "Write a PowerShell script that measures cold and warm execution latency of a CLI binary across 20 runs and prints median.",
        "Explain how Linux pivot_root and mount namespaces build minimal chroot-free filesystem jails.",
        "Write a Bash script that spawns N parallel background jobs, tracks their PIDs, and exits non-zero if any job fails.",
        "Explain how JWT signature verification pitfalls (alg=none, RS256-to-HS256 confusion) happen and how to prevent them.",
        "Write a CMakeLists.txt snippet configuring C++20, strict warnings (/W3 /WX or -Wall -Wextra -Werror), and unit tests.",
        "Explain how Linux TCP SYN cookies defend servers against SYN flood denial-of-service attacks.",
        "Write a Bash script that extracts expiring TLS certificate dates from a list of hostnames using openssl s_client.",
        "Explain how reproducible builds eliminate timestamps, absolute paths, and nondeterministic archive ordering.",
        "Write a PowerShell script that compares two JSON config files recursively and reports added, removed, or changed keys.",
        "Explain how Linux capabilities (CAP_NET_BIND_SERVICE, CAP_SYS_ADMIN) break root privilege into granular grants.",
        "Write a Bash script that parses INI sections and keys cleanly using awk without invoking external interpreters.",
        "Explain how git sparse-checkout restricts a working tree to specific subdirectories in large repositories.",
        "Write a systemd socket-activation example that starts a local daemon on demand when its loopback port receives traffic.",
        "Explain how threat modeling with STRIDE systematically uncovers spoofing, tampering, and privilege escalation risks.",
        "Write a Bash script that verifies ELF or PE binaries have no unexpected dynamic library dependencies.",
        "Explain how audit log hash chaining with SHA-256 detects any post-hoc deletion or reordering of security events.",

        // 18. Wave-9 Debugging, Refactoring, API Design & Documentation (60)
        "Diagnose why a multi-threaded cache suffers a thundering herd when a hot key expires, and propose three concrete fixes.",
        "Design an idempotent REST API for creating payment transfers, including Idempotency-Key storage and conflict responses.",
        "Write a concise Architecture Decision Record (ADR) choosing SQLite WAL over an embedded key-value store for desktop state.",
        "Explain how to refactor a 400-line nested if-else state handler into a clean table-driven state machine.",
        "Write a structured bug report and minimal reproduction template for an intermittent race condition in a background daemon.",
        "Design a clean OpenAPI-style JSON error envelope following RFC 9457 Problem Details with machine-readable error codes.",
        "Explain how to debug a gradual memory leak in a long-running daemon using allocation snapshots and retention paths.",
        "Write a code review checklist focused on concurrency safety, boundary validation, resource cleanup, and blast radius.",
        "Design a backward-compatible binary file header format with magic bytes, version fields, feature flags, and checksums.",
        "Explain how to safely deprecate and remove a public API field across three minor releases without breaking clients.",
        "Write a clear Markdown runbook for recovering a corrupted SQLite WAL file and verifying PRAGMA integrity_check.",
        "Diagnose why an async worker pool deadlocks when tasks recursively submit child tasks to the same bounded queue.",
        "Design a compact JSONL event schema for streaming agent tool calls, partial text deltas, and terminal completion status.",
        "Explain how contract testing verifies HTTP or IPC wire compatibility between a daemon and desktop client.",
        "Write a guide explaining when to use exponential backoff versus fixed-interval polling versus push notifications.",
        "Diagnose why floating-point summation over millions of small prices drifts and how Kahan summation or integer cents fix it.",
        "Design a clean plugin capability manifest declaring explicit filesystem, network, and environment permissions.",
        "Explain how golden-file snapshot tests catch unintended formatter or serializer regressions and how to keep them maintainable.",
        "Write a concise engineering RFC proposing a content-addressed build cache with LRU eviction and lock-free reads.",
        "Diagnose why a desktop app freezes for 200ms every minute when flushing telemetry synchronously on the UI thread.",
        "Design a versioned save-file migration pipeline that upgrades v1 -> v2 -> v3 schemas deterministically with rollback.",
        "Explain how defensive parsing at I/O boundaries makes invalid internal states unrepresentable in core domain modules.",
        "Write a troubleshooting guide for diagnosing stale DNS caches, TLS clock-skew errors, and corporate proxy interception.",
        "Diagnose why an LRU cache hit rate collapses to near zero under a sequential full-table scan and how LRU-K or S3-FIFO helps.",
        "Design a structured CLI flag grammar supporting both human-friendly terminal output and stable --json output for scripts.",
        "Explain how to split a monolithic utility module into deep modules with narrow, well-tested interfaces.",
        "Write a concise changelog entry format following Keep a Changelog with breaking-change callouts and upgrade steps.",
        "Diagnose why a regex with nested quantifiers causes catastrophic backtracking on untrusted input and how to rewrite it.",
        "Design a cursor-based pagination API response format that stays stable while new items are inserted at the top.",
        "Explain how deterministic clock and filesystem injection turns flaky 10-second integration tests into 5-millisecond unit tests.",
        "Write a clear checklist for reviewing a database schema migration before running it against a large table.",
        "Diagnose why a TCP server accumulates thousands of sockets in TIME_WAIT or CLOSE_WAIT and how to fix each state.",
        "Design a webhook delivery system with HMAC-SHA256 signing, replay timestamp tolerance, and dead-letter queues.",
        "Explain how to structure a benchmark report with hardware specs, warmup iterations, median, p95, and memory deltas.",
        "Write a short technical guide explaining how to read a CPU flame graph and identify hidden serialization overhead.",
        "Diagnose why UTF-16 code unit indexing in JavaScript splits emoji surrogate pairs and how code-point iteration fixes it.",
        "Design a minimal YAML configuration schema for defining multi-step local lint, typecheck, and test pipelines.",
        "Explain how feature flags with explicit expiry dates avoid accumulating dead conditional branches across a codebase.",
        "Write a clear migration guide for moving a project from polling file timestamps to OS filesystem watcher events.",
        "Diagnose why a hash map's lookup latency degrades from O(1) to O(n) under adversarial input keys and how SipHash fixes it.",
        "Design an offline-first desktop sync queue using local SQLite persistence and conflict-resolution tombstones.",
        "Explain how invariant assertions and fuzz harnesses complement unit tests for binary decoders and parsers.",
        "Write a concise security review checklist for handling user-uploaded archives (zip bombs, path traversal, symlinks).",
        "Diagnose why a multi-process writer corrupts a shared JSON settings file and how atomic temp-file rename + flock fixes it.",
        "Design a clean terminal progress reporter that renders live bars on TTYs and plain line logs when piped to CI.",
        "Explain how observability differs across structured logs, RED metrics (rate, errors, duration), and distributed traces.",
        "Write a concise README Quick Start section for a local CLI developer tool covering install, verify, and first run.",
        "Diagnose why a build script works on Linux but fails on Windows due to path separators, case sensitivity, and UTF-8 BOMs.",
        "Design a rate-limit response header contract (RateLimit-Limit, Remaining, Reset) with clear client retry semantics.",
        "Explain how to isolate a flaky test caused by shared global state, non-deterministic map iteration, or wall-clock races.",
        "Write a clear JSON Schema Draft 2020-12 example validating a service config with mutually exclusive auth modes.",
        "Diagnose why a streaming HTTP proxy buffers entire responses in RAM instead of flushing chunks immediately.",
        "Design a compact binary IPC frame header supporting multiplexing, stream cancellation, and flow-control credits.",
        "Explain how to choose between composition, small interfaces, and algebraic sum types when modeling domain workflows.",
        "Write a concise onboarding guide explaining a repository's directory layout, build commands, and test strategy.",
        "Diagnose why a background scheduler misses or double-fires jobs across daylight saving time transitions and how UTC fixes it.",
        "Design a deterministic seed-based replay log so stochastic simulations can reproduce rare failures bit-for-bit.",
        "Explain how blast-radius analysis traces transitive callers, wire formats, and teardown paths before shipping a refactor.",
        "Write a practical guide to writing high-signal error messages that state what failed, why, and the next concrete action.",
        "Diagnose why a JSON parser crashes with stack overflow on deeply nested arrays and how iterative parsing with a depth cap fixes it.",

        // 19. Wave-9 Algorithms, Discrete Math & Statistics (50)
        "Explain how Aho-Corasick builds failure links over a trie to match thousands of dictionary keywords in one linear scan.",
        "Derive the time complexity of building a binary heap bottom-up in O(n) rather than O(n log n).",
        "Explain how reservoir sampling (Algorithm R) maintains an exact uniform k-element sample over an unbounded stream.",
        "Show how Johnson's algorithm reweights sparse graphs using Bellman-Ford potentials so Dijkstra handles negative edges.",
        "Explain the intuition and bias-variance tradeoff behind Ridge (L2) versus Lasso (L1) linear regression.",
        "Describe how HyperLogLog estimates cardinality of billion-element sets in a few kilobytes using leading-zero registers.",
        "Show how amortized analysis with the potential method proves dynamic array doubling takes O(1) amortized append time.",
        "Explain how Count-Min Sketch estimates heavy-hitter frequencies in streaming data with probabilistic error bounds.",
        "Describe how Manacher's algorithm avoids quadratic re-scanning by mirroring palindrome radii around the rightmost center.",
        "Explain the difference between Pearson's r and Spearman's rank correlation when data has outliers or monotonic curves.",
        "Show how Z-algorithm computes the Z-array in linear time for exact pattern matching and period detection.",
        "Explain how Fisher-Yates (Knuth) shuffle produces all n! permutations uniformly and why naive sort-by-random is biased.",
        "Describe how Treaps combine ordered tree keys with random heap priorities to stay balanced with high probability.",
        "Explain how bootstrap resampling estimates confidence intervals for medians without assuming Gaussian normality.",
        "Show how dynamic programming over bitmasks solves the small-N Traveling Salesperson Problem in O(n^2 * 2^n) time.",
        "Explain how QR decomposition via Householder reflections solves least-squares problems more stably than normal equations.",
        "Describe how Cuckoo hashing guarantees O(1) worst-case lookups using two hash tables and eviction chains.",
        "Explain the difference between precision, recall, F1 score, ROC-AUC, and PR-AUC on heavily imbalanced datasets.",
        "Show how Hopcroft-Karp finds maximum cardinality matchings in bipartite graphs in O(E sqrt(V)) time.",
        "Explain how exponential moving averages (EMA) weight recent observations and relate alpha to effective window length.",
        "Describe how Quadtrees and R-trees accelerate 2D spatial range queries and nearest-neighbor lookups.",
        "Explain how the Master Theorem classifies divide-and-conquer recurrences T(n) = a T(n/b) + f(n) across its three cases.",
        "Show how heavy-light decomposition (HLD) answers path queries on arbitrary trees in O(log^2 n) time.",
        "Explain how maximum likelihood estimation (MLE) differs from maximum a posteriori (MAP) estimation with priors.",
        "Describe how Boyer-Moore-Horspool bad-character shifts skip multiple text positions per comparison in practice.",
        "Explain how Kalman filters combine noisy linear motion predictions with sensor measurements to minimize variance.",
        "Show how Kosaraju's two-pass DFS finds strongly connected components and why reversing edges isolates sink SCCs.",
        "Explain how power-law (Pareto) distributions behave differently from Gaussian distributions regarding sample means.",
        "Describe how Sparse Tables answer static range minimum queries in O(1) time after O(n log n) preprocessing.",
        "Explain how the Metropolis-Hastings MCMC algorithm samples from an unnormalized probability density.",
        "Show how Graham scan constructs a 2D convex hull by sorting points by polar angle and maintaining left turns.",
        "Explain how Bonferroni and Benjamini-Hochberg (FDR) corrections control false positives in multiple hypothesis testing.",
        "Describe how Dancing Links (DLX) implements Algorithm X cleanly for exact cover problems.",
        "Explain how singular values connect matrix condition numbers to numerical sensitivity in linear solvers.",
        "Show how Floyd's tortoise-and-hare algorithm detects a linked-list cycle and locates its exact entry node in O(1) space.",
        "Explain how KL divergence differs from Jensen-Shannon divergence and why KL is asymmetric.",
        "Describe how Suffix Automata represent every substring of a string in linear O(n) states and transitions.",
        "Explain how A/B test sample size depends on baseline conversion rate, minimum detectable effect, alpha, and power.",
        "Show how Prim's algorithm with a binary heap grows a minimum spanning tree from a single vertex.",
        "Explain how Fast Fourier Transform (Cooley-Tukey radix-2) multiplies two degree-n polynomials in O(n log n) time.",
        "Describe how KD-trees partition k-dimensional space and why they degrade in very high dimensions.",
        "Explain how logistic regression models log-odds linearly and why binary cross-entropy loss is convex.",
        "Show how Dinic's algorithm uses level graphs and blocking flows to accelerate maximum flow computation.",
        "Explain how Poisson processes model random arrival counts and why inter-arrival times follow an exponential distribution.",
        "Describe how Splay trees move accessed nodes to the root to achieve amortized O(log n) bounds and working-set locality.",
        "Explain how principal component analysis relates to minimizing squared reconstruction error over orthogonal subspaces.",
        "Show how Meet-in-the-Middle splits a 40-element subset-sum problem into two 20-element halves to run in O(2^(n/2)).",
        "Explain how Chebyshev's and Markov's inequalities bound tail probabilities using only mean and variance.",
        "Describe how Hungarian (Kuhn-Munkres) algorithm solves minimum-cost bipartite assignment in O(n^3) time.",
        "Explain how numerical stability differs when computing log(sum(exp(x_i))) directly versus with the log-sum-exp shift.",

        // 20. Wave-9 Science, History, Economics & Technical Q&A (60)
        "Explain how photovoltaic solar cells separate electron-hole pairs at a silicon junction to generate direct current.",
        "Describe how the Rosetta Stone enabled Jean-Francois Champollion to decipher Egyptian hieroglyphs.",
        "Explain how central bank open-market operations influence short-term interbank interest rates and bond yields.",
        "Describe how CRISPR prime editing rewrites targeted DNA bases without making double-strand breaks.",
        "Explain how geostationary, medium-Earth, and low-Earth satellite orbits trade coverage area against signal latency.",
        "Compare the architectural principles of Gothic flying buttresses with Roman barrel vaults and domes.",
        "Explain how CRISPR-Cas13 targets RNA transcripts rather than genomic DNA and what applications that unlocks.",
        "Describe how lithium iron phosphate (LFP) batteries differ from NMC chemistries in cycle life, safety, and energy density.",
        "Explain how Doppler weather radar detects hook echoes and wind shear inside supercell thunderstorms.",
        "Compare Keynesian counter-cyclical fiscal stimulus with monetarist rules for stabilizing business cycles.",
        "Describe how carbon-14 radiocarbon dating measures organic artifact age and why calibration curves are required.",
        "Explain how optical fiber cables guide light pulses over thousands of kilometers via total internal reflection and EDFAs.",
        "Describe how the Meiji Restoration rapidly industrialized Japan's infrastructure, education, and manufacturing.",
        "Explain how heat pumps achieve coefficients of performance above 300 percent without violating conservation of energy.",
        "Describe how tectonic subduction zones generate both deep-ocean trenches and explosive stratovolcano arcs.",
        "Explain how bond prices move inversely to prevailing market interest rates and what duration measures.",
        "Describe how cryo-electron microscopy (cryo-EM) resolves atomic protein structures without needing crystal growth.",
        "Explain how phased-array antennas steer radio beams electronically using constructive and destructive interference.",
        "Describe how the Columbian Exchange reshaped global agriculture, demographics, and staple crops across continents.",
        "Explain how thermoelectric Peltier modules convert temperature gradients into voltage via the Seebeck effect.",
        "Describe how nitrogen-fixing Haber-Bosch synthesis works at high pressure and why its energy footprint matters.",
        "Explain how price elasticity of demand determines whether a sales tax falls mostly on buyers or sellers.",
        "Describe how tidal locking arises from gravitational torque and why the Moon always shows one face to Earth.",
        "Explain how lithium extraction from brines versus hard-rock spodumene differs in water use and refining steps.",
        "Describe how the Antikythera mechanism used bronze differential gears to predict lunar phases and eclipses.",
        "Explain how Kalman smoothing and inertial measurement units (IMUs) keep spacecraft attitude oriented between star fixes.",
        "Describe how mRNA splicing removes introns and how alternative splicing expands proteome diversity from one gene.",
        "Explain how inverse-square law attenuation governs radio link budgets, gravity, and photographic flash falloff.",
        "Describe how Dutch water boards and polder dikes reclaimed low-lying farmland from the North Sea over centuries.",
        "Explain how asymmetric information causes adverse selection and moral hazard in insurance markets.",
        "Describe how extreme ultraviolet (EUV) lithography generates 13.5 nm light from tin plasma droplets for 2nm chips.",
        "Explain how coral atolls form around subsiding volcanic islands as proposed by Charles Darwin.",
        "Describe how acoustic echo cancellation and beamforming arrays isolate speech inside noisy conference rooms.",
        "Explain how the Treaty of Westphalia in 1648 shaped modern concepts of territorial sovereignty and diplomacy.",
        "Describe how solid-state electrolytes aim to suppress lithium dendrite growth in next-generation battery cells.",
        "Explain how Brownian motion provided quantitative evidence for the atomic hypothesis via Einstein's 1905 relation.",
        "Describe how permafrost thaw releases trapped organic carbon and alters Arctic hydrology and infrastructure.",
        "Explain how supply-chain bullwhip effects amplify tiny retail demand fluctuations into wild upstream factory swings.",
        "Describe how piezoelectric quartz crystals maintain parts-per-million clock accuracy inside watches and microcontrollers.",
        "Explain how oceanic thermohaline circulation links high-latitude salt rejection to deep abyssal currents.",
        "Describe how medieval Islamic House of Wisdom scholars preserved, translated, and extended Greek and Indian mathematics.",
        "Explain how optical interferometry combines separated radio dishes into Earth-sized baselines like the Event Horizon Telescope.",
        "Describe how bacteriophage therapy offers targeted treatment against multidrug-resistant bacterial infections.",
        "Explain how yield curves invert before some recessions and what term premiums reflect about investor expectations.",
        "Describe how aerodynamic boundary-layer separation causes aircraft wing stall and how vortex generators delay it.",
        "Explain how graphene's hexagonal sp2 carbon lattice produces extreme tensile strength and high electron mobility.",
        "Describe how Mayan Long Count calendars tracked astronomical Venus cycles and solar eclipses with high accuracy.",
        "Explain how desalination plants use reverse osmosis membranes and energy-recovery pressure exchangers.",
        "Describe how dendritic spine plasticity and long-term potentiation (LTP) strengthen synaptic connections during learning.",
        "Explain how network effects create winner-take-most market dynamics and high switching costs in digital platforms.",
        "Describe how geothermal binary-cycle power plants extract heat from moderate-temperature reservoirs cleanly.",
        "Explain how ice-core air bubbles from Antarctica reconstruct 800,000 years of atmospheric CO2 and temperature.",
        "Describe how Venetian glassmakers on Murano standardized soda-lime cristallo glass and lens grinding.",
        "Explain how error-correcting codes like Reed-Solomon and LDPC recover corrupted bits on SSDs and deep-space links.",
        "Describe how CRISPR gene drives bias Mendelian inheritance and what ecological safeguards researchers study.",
        "Explain how opportunity cost and marginal analysis guide resource allocation in both households and firms.",
        "Describe how mass spectrometry separates ionized molecular fragments by mass-to-charge ratio in magnetic or TOF fields.",
        "Explain how urban heat islands form from low-albedo surfaces and waste heat, and how tree canopy mitigates them.",
        "Describe how precision laser gyroscopes use the Sagnac effect to measure angular rotation without spinning rotors.",
        "Explain how open-source permissive licenses (MIT, Apache-2.0) differ from copyleft licenses (GPL, LGPL) for commercial apps."
    };
    return kPrompts;
}

bool dequantize_hot_prefix_to_host_f16(const sonic::HotLmView& hv,
                                       int draft_hot_k,
                                       int d_model,
                                       cudaStream_t stream,
                                       std::vector<uint16_t>& out_h_f16) {
    if (!hv.d_weight || draft_hot_k <= 0 || d_model <= 0) return false;
    const auto fmt = static_cast<sonic::SonicWeightFormat>(hv.format);
    const size_t prefix_elems = static_cast<size_t>(draft_hot_k) * static_cast<size_t>(d_model);
    const size_t prefix_bytes = prefix_elems * sizeof(uint16_t);
    out_h_f16.resize(prefix_elems);

    if (fmt == sonic::SonicWeightFormat::RAW_F16) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_f16.data(), hv.d_weight, prefix_bytes, cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    if (fmt == sonic::SonicWeightFormat::SONIC_VQ8_256 || fmt == sonic::SonicWeightFormat::SONIC_VQ8_128) {
        const int grp = (fmt == sonic::SonicWeightFormat::SONIC_VQ8_128) ? 128 : 256;
        sonic::CudaBuffer d_tmp(prefix_bytes);
        sonic::kernels::dequant_sonic_vq8_to_f16_gpu(
            hv.d_weight, d_tmp.data(), draft_hot_k, d_model, grp, stream, hv.n_hot);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_f16.data(), d_tmp.data(), prefix_bytes, cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    // Planar formats without prefix n_total_rows override: dequant full hot table then copy prefix
    const size_t full_bytes = static_cast<size_t>(hv.n_hot) * static_cast<size_t>(d_model) * sizeof(uint16_t);
    sonic::CudaBuffer d_full(full_bytes);
    switch (fmt) {
        case sonic::SonicWeightFormat::SONIC_Q3_G64:
            sonic::kernels::dequant_sonic_q3_g64_to_f16(hv.d_weight, d_full.data(), hv.n_hot, d_model, stream);
            break;
        case sonic::SonicWeightFormat::SONIC_Q4_G32:
            sonic::kernels::dequant_sonic_q4_g32_to_f16(hv.d_weight, d_full.data(), hv.n_hot, d_model, stream);
            break;
        case sonic::SonicWeightFormat::SONIC_Q2_LM64:
            sonic::kernels::dequant_sonic_q2_lm64_to_f16_gpu(hv.d_weight, d_full.data(), hv.n_hot, d_model, stream);
            break;
        case sonic::SonicWeightFormat::SONIC_Q2_LM128:
            sonic::kernels::dequant_sonic_q2_lm128_to_f16_gpu(hv.d_weight, d_full.data(), hv.n_hot, d_model, stream);
            break;
        case sonic::SonicWeightFormat::SONIC_TQ1_256:
            sonic::kernels::dequant_sonic_tq1_256_to_f16_gpu(hv.d_weight, d_full.data(), hv.n_hot, d_model, stream);
            break;
        default:
            std::fprintf(stderr, "[EAGLE-Train] Warning: unsupported Hot-LM format %u for KL distillation; disabling KL.\n",
                         hv.format);
            out_h_f16.clear();
            return false;
    }
    SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_f16.data(), d_full.data(), prefix_bytes, cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void append_quantized_rows_i8(const std::vector<uint16_t>& src_f16,
                              int n_rows, int dim,
                              std::vector<int8_t>& dst_i8,
                              std::vector<float>& dst_sc) {
    const size_t base_i8 = dst_i8.size();
    const size_t base_sc = dst_sc.size();
    dst_i8.resize(base_i8 + static_cast<size_t>(n_rows) * static_cast<size_t>(dim));
    dst_sc.resize(base_sc + static_cast<size_t>(n_rows));
    std::vector<float> row_buf(static_cast<size_t>(dim));
    for (int r = 0; r < n_rows; ++r) {
        const uint16_t* sr = src_f16.data() + static_cast<size_t>(r) * static_cast<size_t>(dim);
        float amax = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float v = f16_bits_to_f32(sr[d]);
            row_buf[static_cast<size_t>(d)] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst_sc[base_sc + static_cast<size_t>(r)] = sc;
        int8_t* dr = dst_i8.data() + base_i8 + static_cast<size_t>(r) * static_cast<size_t>(dim);
        for (int d = 0; d < dim; ++d) {
            const int q = static_cast<int>(std::lround(row_buf[static_cast<size_t>(d)] * inv_sc));
            dr[d] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

void scale_gpu_f16_inplace(void* d_f16, size_t n_elems, float scale, cudaStream_t stream) {
    if (std::fabs(scale - 1.0f) <= 1e-6f || n_elems == 0) return;
    constexpr size_t kChunk = 4u * 1024u * 1024u; // 16 MiB F32 scratch
    sonic::CudaBuffer d_tmp_f32(std::min(n_elems, kChunk) * sizeof(float));
    auto* ptr = static_cast<uint16_t*>(d_f16);
    for (size_t off = 0; off < n_elems; off += kChunk) {
        const size_t cnt = std::min(kChunk, n_elems - off);
        sonic::kernels::cast_f16_to_f32(ptr + off, d_tmp_f32.as<float>(), static_cast<int64_t>(cnt), stream);
        sonic::kernels::scale_f32(d_tmp_f32.as<float>(), d_tmp_f32.as<float>(), scale, nullptr, static_cast<int64_t>(cnt), stream);
        sonic::kernels::cast_f32_to_f16(d_tmp_f32.as<float>(), ptr + off, static_cast<int64_t>(cnt), stream);
    }
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string lora_path;
    float lora_scale = 1.0f;
    std::vector<std::string> corpus_paths;
    int self_gen_prompts_n = 0;
    float self_gen_frac = -1.0f; // <0 => auto 0.50 when --corpus also set, else 1.0
    std::string rollout_cache_path;
    std::string out_path;
    int max_tokens = 96000;
    int seq_len = 128;
    int epochs = 14;
    float lr = 5e-4f;
    float weight_decay = 0.04f;
    int batch_seqs = 16;
    int d_e = 1024;
    int n_layers = 1;
    int n_heads = -1; // auto = d_e / 64 = 16
    int n_kv_heads = 4;
    int n_ff = 2560;
    int use_multi_layer = 1;
    float l1_weight = 0.0f;
    float cos_weight = 0.0f;
    float ce_weight = 1.0f;
    float kl_temp = 1.0f;
    float noise_std = 0.05f;
    float dropout_prob = 0.10f;
    int rollout_steps = 3;
    float step2_weight = 0.80f;
    float step3_weight = 0.60f;
    int draft_hot_k_opt = 57344;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model") {
            model_path = need_val("--model");
        } else if (arg == "--lora") {
            lora_path = need_val("--lora");
        } else if (arg == "--lora-scale") {
            lora_scale = std::strtof(need_val("--lora-scale"), nullptr);
        } else if (arg == "--corpus") {
            corpus_paths.emplace_back(need_val("--corpus"));
        } else if (arg == "--self-gen") {
            self_gen_prompts_n = std::atoi(need_val("--self-gen"));
        } else if (arg == "--self-gen-frac") {
            self_gen_frac = std::strtof(need_val("--self-gen-frac"), nullptr);
        } else if (arg == "--rollout-cache") {
            rollout_cache_path = need_val("--rollout-cache");
        } else if (arg == "--out") {
            out_path = need_val("--out");
        } else if (arg == "--tokens") {
            max_tokens = std::atoi(need_val("--tokens"));
        } else if (arg == "--seq-len") {
            seq_len = std::atoi(need_val("--seq-len"));
        } else if (arg == "--epochs") {
            epochs = std::atoi(need_val("--epochs"));
        } else if (arg == "--lr") {
            lr = std::strtof(need_val("--lr"), nullptr);
        } else if (arg == "--weight-decay") {
            weight_decay = std::strtof(need_val("--weight-decay"), nullptr);
        } else if (arg == "--batch") {
            batch_seqs = std::atoi(need_val("--batch"));
        } else if (arg == "--d-e") {
            d_e = std::atoi(need_val("--d-e"));
        } else if (arg == "--n-layers") {
            n_layers = std::atoi(need_val("--n-layers"));
        } else if (arg == "--n-heads") {
            n_heads = std::atoi(need_val("--n-heads"));
        } else if (arg == "--n-kv-heads") {
            n_kv_heads = std::atoi(need_val("--n-kv-heads"));
        } else if (arg == "--n-ff") {
            n_ff = std::atoi(need_val("--n-ff"));
        } else if (arg == "--no-multi-layer") {
            use_multi_layer = 0;
        } else if (arg == "--l1-weight") {
            l1_weight = std::strtof(need_val("--l1-weight"), nullptr);
        } else if (arg == "--cos-weight") {
            cos_weight = std::strtof(need_val("--cos-weight"), nullptr);
        } else if (arg == "--ce-weight") {
            ce_weight = std::strtof(need_val("--ce-weight"), nullptr);
        } else if (arg == "--kl-temp") {
            kl_temp = std::strtof(need_val("--kl-temp"), nullptr);
        } else if (arg == "--noise") {
            noise_std = std::strtof(need_val("--noise"), nullptr);
        } else if (arg == "--dropout") {
            dropout_prob = std::strtof(need_val("--dropout"), nullptr);
        } else if (arg == "--rollout-steps") {
            rollout_steps = std::atoi(need_val("--rollout-steps"));
        } else if (arg == "--step2-weight") {
            step2_weight = std::strtof(need_val("--step2-weight"), nullptr);
        } else if (arg == "--step3-weight") {
            step3_weight = std::strtof(need_val("--step3-weight"), nullptr);
        } else if (arg == "--draft-hot-k") {
            draft_hot_k_opt = std::atoi(need_val("--draft-hot-k"));
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (n_heads <= 0) n_heads = d_e / 64;
    if (model_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Error: --model and --out are required.\n\n");
        print_usage(argv[0]);
        return 1;
    }
    if (corpus_paths.empty() && self_gen_prompts_n <= 0) {
        std::fprintf(stderr, "Error: specify at least one --corpus <file|dir> or --self-gen <N>.\n");
        return 1;
    }
    if (seq_len < 4 || max_tokens < seq_len || epochs <= 0 || batch_seqs <= 0 ||
        d_e <= 0 || (d_e % 64) != 0 || n_heads * 64 != d_e || (n_heads % n_kv_heads) != 0 ||
        n_layers < 1 || n_layers > 4) {
        std::fprintf(stderr, "Error: invalid hyperparameters (seq_len=%d, tokens=%d, epochs=%d, batch=%d, d_e=%d, n_layers=%d, n_heads=%d, n_kv=%d).\n",
                     seq_len, max_tokens, epochs, batch_seqs, d_e, n_layers, n_heads, n_kv_heads);
        return 1;
    }

    const auto t_wall0 = std::chrono::steady_clock::now();

    // 1. Load target Muse-Glimmer model (+ optional LoRA)
    // Skip unused M=8/16 verify CUDA Graph warmup (~140 MiB driver VRAM) so 30B extraction
    // & B=12 batched rollouts stay cleanly below RTX 4060's 6.5 GiB physical GDDR6 cliff!
#ifdef _WIN32
    _putenv_s("SONIC_NO_GRAPH_WARMUP", "1");
#else
    setenv("SONIC_NO_GRAPH_WARMUP", "1", 0);
#endif
    sonic::SonicEngine eng;
    sonic::LoadOptions load_opts;
    load_opts.model_path = model_path;
    load_opts.lora_path = lora_path;
    load_opts.lora_scale = lora_scale;
    load_opts.eagle_path = "none";
    load_opts.mmproj_path = "none";
    load_opts.kv_dtype = sonic::KVCacheDType::Q4_0;
    constexpr int kSelfGenBatch = 12;
    std::error_code rc_ec;
    const bool has_rollout_cache = !rollout_cache_path.empty() && fs::exists(rollout_cache_path, rc_ec);
    // Provision exact KV slots for B=12 batched rollouts (or tiny 256-slot KV if loading cached rollouts!)
    load_opts.max_context = (self_gen_prompts_n > 0 && !has_rollout_cache)
                                ? std::max(4608, std::min(6144, kSelfGenBatch * (seq_len * 2 + 128)))
                                : std::max(256, seq_len * 2);

    std::printf("[EAGLE-Train] Loading target model: %s (max_ctx=%d)\n",
                model_path.c_str(), load_opts.max_context);
    if (!lora_path.empty()) {
        std::printf("[EAGLE-Train] Attaching LoRA: %s (scale=%.3f)\n", lora_path.c_str(), lora_scale);
    }
    std::fflush(stdout);

    sonic::Status st = eng.load(load_opts);
    if (!st) {
        std::fprintf(stderr, "Failed to load target model: %s\n", st.message.c_str());
        return 1;
    }

    const sonic::ModelConfig mcfg = eng.model_config();
    const int d_model = mcfg.n_embd;
    const int max_seqs = std::max(1, max_tokens / seq_len);

    // 2. Collect SOURCE-DISJOINT train & val sequences:
    //    - 10% of WHOLE self-gen prompts held out into val_seqs (zero rollout leakage!)
    //    - 10% of WHOLE corpus files per bucket held out into val_seqs (zero file leakage!)
    std::vector<TrainSeq> train_seqs;
    std::vector<TrainSeq> val_seqs;
    train_seqs.reserve(static_cast<size_t>(max_seqs));
    val_seqs.reserve(static_cast<size_t>(std::max(16, max_seqs / 8)));
    int held_out_prompts_n = 0;
    size_t held_out_corpus_files_n = 0;

    if (self_gen_prompts_n > 0) {
        const auto& bank = self_gen_prompts();
        std::vector<std::string> run_prompts;
        run_prompts.reserve(static_cast<size_t>(self_gen_prompts_n));
        for (int p = 0; p < self_gen_prompts_n; ++p) {
            run_prompts.push_back(bank[static_cast<size_t>(p) % bank.size()]);
        }
        // Deterministically shuffle prompt order BEFORE splitting off 10% whole prompts for val
        // so held-out val prompts span all 10 domains evenly!
        {
            std::mt19937 prng(20261228u);
            std::shuffle(run_prompts.begin(), run_prompts.end(), prng);
        }

        std::vector<int> prompt_lens;
        prompt_lens.reserve(run_prompts.size());
        for (const auto& prompt : run_prompts) {
            // Match SonicEngine::generate_batched_rollouts formatting exactly to compute prompt_len
            const std::string formatted = eng.tokenizer().format_chat(
                {sonic::ChatMessage{"user", prompt}}, "", true, false);
            const std::vector<int32_t> ptoks = eng.tokenizer().encode(formatted, false, true);
            prompt_lens.push_back(std::max(1, static_cast<int>(ptoks.size())));
        }

        sonic::kernels::SampleParams sp;
        sp.temperature = 0.7f;
        sp.top_p = 0.9f;
        sp.repeat_penalty = 1.08f;
        sp.seed = 20261228u;

        std::printf("[EAGLE-Train] Generating %d batched on-policy rollouts (B=%d, bank=%zu unique prompts, max_gen=%d)...\n",
                    self_gen_prompts_n, kSelfGenBatch, bank.size(), seq_len * 2);
        std::fflush(stdout);

        const auto t_sg0 = std::chrono::steady_clock::now();
        std::vector<std::vector<int32_t>> rollout_seqs;
        if (has_rollout_cache) {
            std::ifstream rifs(rollout_cache_path, std::ios::binary);
            uint32_t magic = 0, cnt = 0;
            rifs.read(reinterpret_cast<char*>(&magic), 4);
            rifs.read(reinterpret_cast<char*>(&cnt), 4);
            if (!rifs || magic != 0x534E5243u || cnt == 0) {
                std::fprintf(stderr, "[EAGLE-Train] Invalid rollout cache file: %s\n", rollout_cache_path.c_str());
                return 1;
            }
            rollout_seqs.resize(cnt);
            prompt_lens.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                int32_t plen = 0;
                uint32_t tlen = 0;
                rifs.read(reinterpret_cast<char*>(&plen), 4);
                rifs.read(reinterpret_cast<char*>(&tlen), 4);
                prompt_lens[i] = plen;
                rollout_seqs[i].resize(tlen);
                if (tlen > 0) {
                    rifs.read(reinterpret_cast<char*>(rollout_seqs[i].data()), static_cast<std::streamsize>(tlen * 4u));
                }
            }
            if (!rifs) {
                std::fprintf(stderr, "[EAGLE-Train] Truncated rollout cache file: %s\n", rollout_cache_path.c_str());
                return 1;
            }
            std::printf("[EAGLE-Train] Loaded %u cached on-policy rollouts from %s in 0.0s!\n",
                        cnt, rollout_cache_path.c_str());
            std::fflush(stdout);
        } else {
            st = eng.generate_batched_rollouts(run_prompts, seq_len * 2, sp, /*batch_size=*/kSelfGenBatch, rollout_seqs);
            if (!st) {
                std::fprintf(stderr, "[EAGLE-Train] generate_batched_rollouts failed: %s\n", st.message.c_str());
                return 1;
            }
            if (!rollout_cache_path.empty()) {
                std::ofstream rofs(rollout_cache_path, std::ios::binary);
                const uint32_t magic = 0x534E5243u;
                const uint32_t cnt = static_cast<uint32_t>(rollout_seqs.size());
                rofs.write(reinterpret_cast<const char*>(&magic), 4);
                rofs.write(reinterpret_cast<const char*>(&cnt), 4);
                for (uint32_t i = 0; i < cnt; ++i) {
                    const int32_t plen = prompt_lens[i];
                    const uint32_t tlen = static_cast<uint32_t>(rollout_seqs[i].size());
                    rofs.write(reinterpret_cast<const char*>(&plen), 4);
                    rofs.write(reinterpret_cast<const char*>(&tlen), 4);
                    if (tlen > 0) {
                        rofs.write(reinterpret_cast<const char*>(rollout_seqs[i].data()), static_cast<std::streamsize>(tlen * 4u));
                    }
                }
                std::printf("[EAGLE-Train] Saved %u on-policy rollouts to %s.\n", cnt, rollout_cache_path.c_str());
                std::fflush(stdout);
            }
            // Shrink KV cache from 4608 -> max(256, 2*seq_len) (~60 MiB VRAM freed!) before extraction!
            const int ext_ctx = std::max(256, seq_len * 2);
            if (eng.raw_model() && eng.kv_cache().config().max_context > ext_ctx) {
                const auto small_kv_cfg = eng.raw_model()->build_kv_config(
                    ext_ctx, sonic::KVCacheDType::Q4_0, load_opts.tier_mode);
                st = eng.kv_cache().init(small_kv_cfg);
                if (!st) {
                    std::fprintf(stderr, "[EAGLE-Train] Failed to shrink KV cache before extraction: %s\n", st.message.c_str());
                    return 1;
                }
            }
        }

        // Allocate requested fraction of --tokens to --self-gen (default 50% when --corpus is also set!)
        const float eff_sg_frac = corpus_paths.empty()
                                      ? 1.0f
                                      : ((self_gen_frac >= 0.0f) ? std::clamp(self_gen_frac, 0.0f, 1.0f) : 0.50f);
        const int self_gen_cap = std::max(1, static_cast<int>(std::lround(static_cast<double>(max_seqs) * eff_sg_frac)));
        const size_t n_roll = rollout_seqs.size();
        const size_t n_val_prompts = (n_roll >= 2) ? std::max<size_t>(1, n_roll / 10) : 0;
        const size_t n_train_prompts = n_roll - n_val_prompts;
        held_out_prompts_n = static_cast<int>(n_val_prompts);

        const int sg_val_cap = (n_val_prompts > 0) ? std::max(1, self_gen_cap / 10) : 0;
        const int sg_train_cap = std::max(1, self_gen_cap - sg_val_cap);

        int64_t total_masked_prompt_toks = 0;
        int skipped_all_prompt_chunks = 0;
        auto pack_rollout_range = [&](size_t r_begin, size_t r_end, int cap, std::vector<TrainSeq>& dst) {
            int added = 0;
            for (size_t ri = r_begin; ri < r_end && added < cap; ++ri) {
                const auto& full_toks = rollout_seqs[ri];
                const int plen = prompt_lens[ri];
                for (size_t off = 0; off + static_cast<size_t>(seq_len) <= full_toks.size() && added < cap;
                     off += static_cast<size_t>(seq_len)) {
                    // Step t predicts target at (off + t + 1); mask out entire system+user prompt header!
                    const int loss_start_t = std::max(0, plen - static_cast<int>(off) - 1);
                    if (loss_start_t >= seq_len - 4) {
                        ++skipped_all_prompt_chunks;
                        continue;
                    }
                    TrainSeq ts;
                    ts.tokens.assign(full_toks.begin() + static_cast<std::ptrdiff_t>(off),
                                     full_toks.begin() + static_cast<std::ptrdiff_t>(off + seq_len));
                    ts.loss_start_t = loss_start_t;
                    total_masked_prompt_toks += loss_start_t;
                    dst.push_back(std::move(ts));
                    ++added;
                }
            }
        };

        pack_rollout_range(0, n_train_prompts, sg_train_cap, train_seqs);
        pack_rollout_range(n_train_prompts, n_roll, sg_val_cap, val_seqs);

        const double sg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sg0).count();
        std::printf("[EAGLE-Train] Added %zu train + %zu val self-gen chunks in %.1fs (disjoint prompts: %zu/%zu, masked %lld prompt toks, skipped %d).\n",
                    train_seqs.size(), val_seqs.size(), sg_sec,
                    n_train_prompts, n_val_prompts,
                    static_cast<long long>(total_masked_prompt_toks), skipped_all_prompt_chunks);
        std::fflush(stdout);
    }

    const int cur_total = static_cast<int>(train_seqs.size() + val_seqs.size());
    if (!corpus_paths.empty() && cur_total < max_seqs) {
        std::vector<CorpusBucket> all_buckets;
        if (corpus_paths.size() > 1) {
            for (const auto& cp : corpus_paths) {
                CorpusBucket b;
                b.label = cp;
                collect_corpus_files(cp, b.files);
                if (!b.files.empty()) {
                    std::sort(b.files.begin(), b.files.end());
                    std::mt19937 rng(20261228u + static_cast<uint32_t>(all_buckets.size() * 7919u));
                    std::shuffle(b.files.begin(), b.files.end(), rng);
                    all_buckets.push_back(std::move(b));
                }
            }
        } else {
            // Single --corpus directory: sub-bucket by file extension family for balanced round-robin!
            std::vector<fs::path> all_files;
            collect_corpus_files(corpus_paths[0], all_files);
            std::sort(all_files.begin(), all_files.end());
            static const char* kFamNames[5] = {"docs", "cpp_cuda", "rust", "python", "other"};
            CorpusBucket fams[5];
            for (int f = 0; f < 5; ++f) fams[f].label = kFamNames[f];
            for (const auto& fp : all_files) {
                fams[ext_family_id(fp)].files.push_back(fp);
            }
            for (int f = 0; f < 5; ++f) {
                if (!fams[f].files.empty()) {
                    std::mt19937 rng(20261228u + static_cast<uint32_t>(f * 7919u));
                    std::shuffle(fams[f].files.begin(), fams[f].files.end(), rng);
                    all_buckets.push_back(std::move(fams[f]));
                }
            }
        }

        // Source-disjoint file split: hold out 10% of WHOLE files from each bucket into val_buckets!
        std::vector<CorpusBucket> train_buckets;
        std::vector<CorpusBucket> val_buckets;
        size_t total_corpus_files = 0;
        for (auto& b : all_buckets) {
            total_corpus_files += b.files.size();
            const size_t n_vf = (b.files.size() >= 2) ? std::max<size_t>(1, b.files.size() / 10) : 0;
            const size_t n_tf = b.files.size() - n_vf;
            held_out_corpus_files_n += n_vf;

            CorpusBucket tb;
            tb.label = b.label;
            tb.files.assign(b.files.begin(), b.files.begin() + static_cast<std::ptrdiff_t>(n_tf));
            if (!tb.files.empty()) train_buckets.push_back(std::move(tb));

            if (n_vf > 0) {
                CorpusBucket vb;
                vb.label = b.label;
                vb.files.assign(b.files.begin() + static_cast<std::ptrdiff_t>(n_tf), b.files.end());
                val_buckets.push_back(std::move(vb));
            }
        }

        std::printf("[EAGLE-Train] Found %zu corpus files across %zu buckets (holding out %zu whole files for val).\n",
                    total_corpus_files, all_buckets.size(), held_out_corpus_files_n);

        const int rem_budget = max_seqs - cur_total;
        const int corp_val_cap = val_buckets.empty() ? 0 : std::max(1, rem_budget / 10);
        const int corp_train_cap = std::max(1, rem_budget - corp_val_cap);

        const size_t tr_before = train_seqs.size();
        const size_t va_before = val_seqs.size();
        draw_round_robin_corpus(train_buckets, eng.tokenizer(), seq_len, corp_train_cap, train_seqs);
        if (corp_val_cap > 0) {
            draw_round_robin_corpus(val_buckets, eng.tokenizer(), seq_len, corp_val_cap, val_seqs);
        }
        std::printf("[EAGLE-Train] Packed %zu train + %zu val round-robin corpus chunks:",
                    train_seqs.size() - tr_before, val_seqs.size() - va_before);
        for (const auto& b : train_buckets) {
            std::printf(" [%s=%d]", b.label.c_str(), b.chunks_drawn);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    if (train_seqs.empty()) {
        std::fprintf(stderr, "Error: collected 0 training sequences of length %d. Check --corpus or --seq-len.\n", seq_len);
        return 1;
    }

    // Shuffle train and val INDEPENDENTLY so source-disjointness is 100% preserved,
    // then place held-out val sequences at the tail and pass exact n_val_seqs!
    {
        std::mt19937 tr_rng(20261228u);
        std::shuffle(train_seqs.begin(), train_seqs.end(), tr_rng);
        std::mt19937 va_rng(20261229u);
        std::shuffle(val_seqs.begin(), val_seqs.end(), va_rng);
    }
    const int n_val_disjoint = static_cast<int>(val_seqs.size());
    std::vector<TrainSeq> seqs;
    seqs.reserve(train_seqs.size() + val_seqs.size());
    for (auto& s : train_seqs) seqs.push_back(std::move(s));
    for (auto& s : val_seqs)   seqs.push_back(std::move(s));
    train_seqs.clear();
    val_seqs.clear();

    std::printf("[EAGLE-Train] Source-disjoint split: train=%d seqs, val=%d seqs (held out %d prompts + %zu corpus files).\n",
                static_cast<int>(seqs.size()) - n_val_disjoint, n_val_disjoint,
                held_out_prompts_n, held_out_corpus_files_n);
    std::fflush(stdout);

    // 3. Build vocab -> top-draft_hot_k index map from target HotLmView
    const sonic::HotLmView hv = eng.raw_model() ? eng.raw_model()->hot_lm_view() : sonic::HotLmView{};
    const int draft_hot_k = (hv.d_weight && hv.h_ids && hv.n_hot > 0)
                                ? std::min(hv.n_hot, draft_hot_k_opt)
                                : 0;
    const float logit_scale = (hv.logit_scale > 0.0f) ? hv.logit_scale : mcfg.logit_scale;

    std::unordered_map<int32_t, int32_t> vocab_to_hot;
    vocab_to_hot.reserve(static_cast<size_t>(draft_hot_k) * 2u + 16u);
    for (int i = 0; i < draft_hot_k; ++i) {
        vocab_to_hot[hv.h_ids[i]] = i;
    }

    // 4. Extract target multi-layer hidden states (h_low=L2, h_mid=L25, h_high=L51), e_f16, top1
    //    and quantize IMMEDIATELY per-row to INT8 + float scale (26.6 KiB/tok = HALF RAM -> 589K+ tokens in 15 GiB!)
    const int n_seqs = static_cast<int>(seqs.size());
    const size_t total_toks = static_cast<size_t>(n_seqs) * static_cast<size_t>(seq_len);
    const size_t total_elems = total_toks * static_cast<size_t>(d_model);
    std::vector<int8_t>  all_h_low_i8;
    std::vector<float>   all_h_low_sc;
    std::vector<int8_t>  all_h_mid_i8;
    std::vector<float>   all_h_mid_sc;
    std::vector<int8_t>  all_h_high_i8;
    std::vector<float>   all_h_high_sc;
    std::vector<int8_t>  all_e_i8;
    std::vector<float>   all_e_sc;
    std::vector<int32_t> all_top1_hot(total_toks, -1);
    std::vector<int32_t> all_loss_start_t(static_cast<size_t>(n_seqs), 0);
    all_h_low_i8.reserve(total_elems);
    all_h_low_sc.reserve(total_toks);
    all_h_mid_i8.reserve(total_elems);
    all_h_mid_sc.reserve(total_toks);
    all_h_high_i8.reserve(total_elems);
    all_h_high_sc.reserve(total_toks);
    all_e_i8.reserve(total_elems);
    all_e_sc.reserve(total_toks);

    const double est_ram_gib = (static_cast<double>(total_elems) * 4.0 + static_cast<double>(total_toks) * 16.0) /
                               (1024.0 * 1024.0 * 1024.0);
    std::printf("[EAGLE-Train] Extracting target multi-layer (L2+L25+L51) hidden states into Half-RAM INT8 (%.2f GiB) for %d seqs (%zu tokens, d_model=%d)...\n",
                est_ram_gib, n_seqs, total_toks, d_model);
    std::fflush(stdout);

    int64_t hot_covered = 0;
    int64_t valid_top1_cnt = 0;
    const auto t_ext0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seqs; ++s) {
        std::vector<uint16_t> h_low_one, h_mid_one, h_high_one, e_one;
        std::vector<int32_t> top1_one;
        st = eng.extract_hidden_states(seqs[static_cast<size_t>(s)].tokens,
                                       h_low_one, h_mid_one, h_high_one, e_one, top1_one);
        if (!st) {
            std::fprintf(stderr, "extract_hidden_states failed at seq %d: %s\n", s, st.message.c_str());
            return 1;
        }
        const size_t expected_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(d_model);
        if (h_low_one.size() != expected_elems || h_mid_one.size() != expected_elems ||
            h_high_one.size() != expected_elems || e_one.size() != expected_elems ||
            static_cast<int>(top1_one.size()) != seq_len) {
            std::fprintf(stderr, "extract_hidden_states size mismatch at seq %d.\n", s);
            return 1;
        }
        append_quantized_rows_i8(h_low_one,  seq_len, d_model, all_h_low_i8,  all_h_low_sc);
        append_quantized_rows_i8(h_mid_one,  seq_len, d_model, all_h_mid_i8,  all_h_mid_sc);
        append_quantized_rows_i8(h_high_one, seq_len, d_model, all_h_high_i8, all_h_high_sc);
        append_quantized_rows_i8(e_one,      seq_len, d_model, all_e_i8,      all_e_sc);
        all_loss_start_t[static_cast<size_t>(s)] = seqs[static_cast<size_t>(s)].loss_start_t;

        for (int t = 0; t < seq_len; ++t) {
            const int32_t tid = top1_one[static_cast<size_t>(t)];
            if (tid >= 0) {
                ++valid_top1_cnt;
                auto it = vocab_to_hot.find(tid);
                if (it != vocab_to_hot.end()) {
                    all_top1_hot[static_cast<size_t>(s) * seq_len + t] = it->second;
                    ++hot_covered;
                }
            }
        }
        if (((s + 1) % 32) == 0 || (s + 1) == n_seqs) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ext0).count();
            if (valid_top1_cnt > 0) {
                std::printf("[EAGLE-Train] Extracted %d/%d seqs (%.1fs, hot-%d top1 coverage=%.1f%%)\n",
                            s + 1, n_seqs, sec, draft_hot_k,
                            100.0 * static_cast<double>(hot_covered) / static_cast<double>(valid_top1_cnt));
            } else {
                std::printf("[EAGLE-Train] Extracted %d/%d seqs (%.1fs, soft-KL hot-%d mode)\n",
                            s + 1, n_seqs, sec, draft_hot_k);
            }
            std::fflush(stdout);
        }
    }

    // 5. Dequantize top-draft_hot_k Hot-LM rows to host FP16 before unloading the 30B model!
    std::vector<uint16_t> h_hot_lm_f16;
    if (draft_hot_k > 0 && ce_weight > 0.0f) {
        std::printf("[EAGLE-Train] Dequantizing top-%d Hot-LM rows (format=%u, logit_scale=%.5f)...\n",
                    draft_hot_k, hv.format, logit_scale);
        std::fflush(stdout);
        sonic::CudaStream deq_stream;
        deq_stream.create();
        dequantize_hot_prefix_to_host_f16(hv, draft_hot_k, d_model, deq_stream.get(), h_hot_lm_f16);
    }

    // 6. Unload 30B model to free ~6.2 GiB VRAM for pure-CUDA EAGLE-3 v3 training!
    std::printf("[EAGLE-Train] Unloading 30B target model to reclaim GPU VRAM...\n");
    std::fflush(stdout);
    eng.unload();

    // 7. Re-upload frozen top-56K Hot-LM rows (~728 MiB) + apply logit_scale and train EAGLE-3 v3
    sonic::CudaBuffer d_hot_lm_f16;
    int eff_hot_k = 0;
    if (!h_hot_lm_f16.empty()) {
        d_hot_lm_f16.allocate(h_hot_lm_f16.size() * sizeof(uint16_t));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_lm_f16.data(), h_hot_lm_f16.data(),
                                    h_hot_lm_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        sonic::CudaStream sc_stream;
        sc_stream.create();
        scale_gpu_f16_inplace(d_hot_lm_f16.data(), h_hot_lm_f16.size(), logit_scale, sc_stream.get());
        eff_hot_k = draft_hot_k;
        h_hot_lm_f16.clear();
        h_hot_lm_f16.shrink_to_fit();
    }

    sonic::MuseEagleTrainOptions train_opts;
    train_opts.cfg.d_model = d_model;
    train_opts.cfg.d_e = d_e;
    train_opts.cfg.n_heads = n_heads;
    train_opts.cfg.n_kv_heads = n_kv_heads;
    train_opts.cfg.head_dim = 64;
    train_opts.cfg.n_ff = n_ff;
    train_opts.cfg.draft_hot_k = (eff_hot_k > 0) ? eff_hot_k : draft_hot_k_opt;
    train_opts.cfg.max_context = 4096;
    train_opts.cfg.rope_freq_base = 500000.0f;
    train_opts.cfg.rms_eps = 1e-5f;
    train_opts.cfg.n_layers = n_layers;
    train_opts.cfg.use_multi_layer = use_multi_layer;
    train_opts.epochs = epochs;
    train_opts.batch_seqs = batch_seqs;
    train_opts.seq_len = seq_len;
    train_opts.lr = lr;
    train_opts.weight_decay = weight_decay;
    train_opts.l1_loss_weight = l1_weight;
    train_opts.cos_loss_weight = cos_weight;
    train_opts.ce_loss_weight = (eff_hot_k > 0) ? ce_weight : 0.0f;
    train_opts.kl_temperature = kl_temp;
    train_opts.step2_weight = step2_weight;
    train_opts.step3_weight = step3_weight;
    train_opts.input_noise_std = noise_std;
    train_opts.dropout_prob = dropout_prob;
    train_opts.rollout_steps = rollout_steps;
    train_opts.n_val_seqs = (n_val_disjoint > 0 && n_val_disjoint < n_seqs) ? n_val_disjoint : -1;
    train_opts.verbose = true;

    st = sonic::train_muse_eagle_gpu_i8(
        all_h_low_i8.data(),  all_h_low_sc.data(),
        all_h_mid_i8.data(),  all_h_mid_sc.data(),
        all_h_high_i8.data(), all_h_high_sc.data(),
        all_e_i8.data(),      all_e_sc.data(),
        valid_top1_cnt > 0 ? all_top1_hot.data() : nullptr,
        all_loss_start_t.data(),
        n_seqs,
        seq_len,
        eff_hot_k > 0 ? d_hot_lm_f16.data() : nullptr,
        eff_hot_k,
        train_opts,
        out_path);
    if (!st) {
        std::fprintf(stderr, "train_muse_eagle_gpu_i8 failed: %s\n", st.message.c_str());
        return 1;
    }

    std::error_code ec;
    const auto out_bytes = fs::file_size(out_path, ec);
    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    std::printf("[EAGLE-Train] Saved %s (%.2f MiB, SNCE v%u) in %.1fs.\n",
                out_path.c_str(), static_cast<double>(out_bytes) / (1024.0 * 1024.0),
                sonic::SONIC_EAGLE_VERSION, total_sec);
    return 0;
}
