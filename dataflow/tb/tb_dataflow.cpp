// Testbench for df_top (dataflow ResNet-8). Works as a native build (dataflow/scripts/build_native.sh)
// and, without the threaded options, as Vitis HLS C simulation.
//
//   tb_dataflow [data_dir] [--n-golden N] [--n-acc N] [--threaded] [--fifo NAME=DEPTH ...] [--fifo-search]
//
//   (default)      sequential run: every layer of the golden images vs data/vectors/golden_<layer>.bin
//   --n-acc N      also N CIFAR-10 test images -> accuracy
//   --threaded     native only: one thread per process, FIFOs bounded to their declared depths.
//                  Checks the same numbers AND that the design does not deadlock with those depths.
//   --fifo N=D     native only: override the depth of stream N (e.g. --fifo s1_skip=1000)
//   --fifo-search  native only: binary-search the minimum deadlock-free depth of each skip FIFO
// Returns 0 on PASS.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/df_top.h"
#ifdef DF_NATIVE
#include <hls_stream.h>  // dataflow/native shim: df_native::reset / depth overrides / deadlock report
#endif

static const double TOL = 1e-3;  // float vs float; real errors are ~1e-5 (same tolerance as v0's testbench)

struct TapInfo { const char *name; int c, h, w; };
static const TapInfo TAPS[TAP_COUNT] = {
    {"conv0", 16, 32, 32}, {"s1_conv1", 16, 32, 32}, {"s1_conv2", 16, 32, 32}, {"s1_out", 16, 32, 32},
    {"s2_conv1", 32, 16, 16}, {"s2_conv2", 32, 16, 16}, {"s2_short", 32, 16, 16}, {"s2_out", 32, 16, 16},
    {"s3_conv1", 64, 8, 8}, {"s3_conv2", 64, 8, 8}, {"s3_short", 64, 8, 8}, {"s3_out", 64, 8, 8},
    {"pool", 64, 1, 1}, {"logits", 10, 1, 1},
};

static std::vector<float> g_golden[TAP_COUNT];
static double g_maxerr[TAP_COUNT];
static long g_count[TAP_COUNT];

template <typename T>
static bool read_file(const std::string &path, std::vector<T> &buf) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("ERROR: cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf.resize(bytes / sizeof(T));
    size_t got = fread(buf.data(), sizeof(T), buf.size(), f);
    fclose(f);
    return got == buf.size();
}

// Called by every stage for every value it produces (golden layout is [N][C][H][W]).
static void tap_hook(int tap, int img, int c, int h, int w, float v) {
    const TapInfo &t = TAPS[tap];
    const size_t idx = (((size_t)img * t.c + c) * t.h + h) * t.w + w;
    const double e = std::fabs((double)v - (double)g_golden[tap][idx]);
    if (e > g_maxerr[tap]) g_maxerr[tap] = e;
    g_count[tap]++;
}

static int argmax(const data_t *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

#ifdef DF_NATIVE
// One threaded run of n images with the current depth overrides; true if it completed without deadlock.
static bool threaded_run(const std::vector<data_t> &input, int n, bool verbose) {
    std::vector<data_t> out((size_t)n * DF_NUM_CLASSES);
    df_native::reset(true);
    df_top(input.data(), out.data(), n);
    const bool dl = df_native::st().deadlock;
    if (dl && verbose) printf("DEADLOCK. Blocked streams:\n%s", df_native::st().report.c_str());
    df_native::reset(false);
    return !dl;
}
#endif

int main(int argc, char **argv) {
    std::string dir = "data";
    int n_acc = 0, n_golden_max = 1 << 30;
    bool threaded = false, fifo_search = false;
    std::vector<std::pair<std::string, int>> overrides;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n-acc") && i + 1 < argc) n_acc = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n-golden") && i + 1 < argc) n_golden_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threaded")) threaded = true;
        else if (!strcmp(argv[i], "--fifo-search")) fifo_search = true;
        else if (!strcmp(argv[i], "--fifo") && i + 1 < argc) {
            std::string a = argv[++i];
            size_t eq = a.find('=');
            if (eq == std::string::npos) { printf("bad --fifo %s (want NAME=DEPTH)\n", a.c_str()); return 1; }
            overrides.push_back({a.substr(0, eq), atoi(a.c_str() + eq + 1)});
        } else dir = argv[i];
    }
#ifndef DF_NATIVE
    if (threaded || fifo_search || !overrides.empty()) {
        printf("--threaded / --fifo / --fifo-search need the native build (dataflow/scripts/build_native.sh)\n");
        return 1;
    }
#else
    for (auto &o : overrides) { df_native::st().depth_override[o.first] = o.second; printf("override %s=%d\n", o.first.c_str(), o.second); }
#endif
    // Vitis runs csim from deep inside the build folder: walk up looking for data/vectors/manifest.json.
    for (int up = 0; up < 10; up++) {
        FILE *f = fopen((dir + "/vectors/manifest.json").c_str(), "rb");
        if (f) { fclose(f); break; }
        std::string prefix;
        for (int k = 0; k <= up; k++) prefix += "../";
        dir = prefix + "data";
    }
    printf("data dir: %s\n", dir.c_str());
    const std::string vdir = dir + "/vectors/";

    std::vector<float> input_f;
    if (!read_file(vdir + "golden_input.bin", input_f)) return 1;
    for (int t = 0; t < TAP_COUNT; t++)
        if (!read_file(vdir + "golden_" + TAPS[t].name + ".bin", g_golden[t])) return 1;
    int n_golden = (int)(input_f.size() / DF_IN_SIZE);
    if (n_golden > n_golden_max) n_golden = n_golden_max;
    std::vector<data_t> input(input_f.begin(), input_f.begin() + (size_t)n_golden * DF_IN_SIZE);

#ifdef DF_NATIVE
    if (fifo_search) {
        // Each skip FIFO separately, the others at their declared depths. 2 images, so the
        // image-to-image boundary is covered too.
        const char *names[] = {"s1_skip", "s2_skip", "s3_skip"};
        int n = n_golden < 2 ? n_golden : 2;
        printf("FIFO search (%d images, threaded, others at declared depths):\n", n);
        for (const char *nm : names) {
            auto saved = df_native::st().depth_override;
            int lo = 1, hi = 1 << 16;  // find min depth in [lo, hi] that doesn't deadlock
            df_native::st().depth_override[nm] = hi;
            if (!threaded_run(input, n, true)) { printf("  %s: deadlocks even at %d\n", nm, hi); return 1; }
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                df_native::st().depth_override[nm] = mid;
                if (threaded_run(input, n, false)) hi = mid; else lo = mid + 1;
            }
            printf("  %-8s minimum deadlock-free depth = %d\n", nm, lo);
            df_native::st().depth_override = saved;
        }
        return 0;
    }
#endif

    // ---- Check 1: per-layer comparison on golden images (one df_top call, images back to back) ----
    printf("golden images: %d  (%s)\n", n_golden, threaded ? "threaded, bounded FIFOs" : "sequential");
    std::vector<data_t> out((size_t)n_golden * DF_NUM_CLASSES);
    df_tap_hook = tap_hook;
    bool ok = true;
#ifdef DF_NATIVE
    df_native::reset(threaded);
#endif
    df_top(input.data(), out.data(), n_golden);
#ifdef DF_NATIVE
    if (df_native::st().deadlock) {
        printf("DEADLOCK with the declared FIFO depths. Blocked streams:\n%s", df_native::st().report.c_str());
        ok = false;
    }
    df_native::reset(false);
#endif
    df_tap_hook = 0;

    printf("%-10s %12s %10s\n", "layer", "max|err|", "values");
    for (int t = 0; t < TAP_COUNT; t++) {
        const long expect = (long)n_golden * TAPS[t].c * TAPS[t].h * TAPS[t].w;
        const bool pass = g_maxerr[t] < TOL && g_count[t] == expect;
        ok &= pass;
        printf("%-10s %12.3e %10ld%s\n", TAPS[t].name, g_maxerr[t], g_count[t],
               pass ? "" : (g_count[t] != expect ? "  <-- FAIL (count)" : "  <-- FAIL"));
    }

    // ---- Check 2: accuracy on the CIFAR-10 test set (sequential, batches of 500) ----
    if (n_acc > 0 && ok) {
        std::vector<unsigned char> imgs;
        std::vector<int> labels;
        if (!read_file(vdir + "test_images_u8.bin", imgs) || !read_file(vdir + "test_labels.bin", labels)) return 1;
        if (n_acc > (int)labels.size()) n_acc = (int)labels.size();
        int correct = 0;
        const int B = 500;
        std::vector<data_t> bin((size_t)B * DF_IN_SIZE), bout((size_t)B * DF_NUM_CLASSES);
        for (int k0 = 0; k0 < n_acc; k0 += B) {
            const int nb = (n_acc - k0 < B) ? n_acc - k0 : B;
            for (size_t i = 0; i < (size_t)nb * DF_IN_SIZE; i++)
                bin[i] = (data_t)(imgs[(size_t)k0 * DF_IN_SIZE + i] / 255.0f);
            df_top(bin.data(), bout.data(), nb);
            for (int k = 0; k < nb; k++)
                correct += (argmax(&bout[(size_t)k * DF_NUM_CLASSES], DF_NUM_CLASSES) == labels[k0 + k]);
            if ((k0 + nb) % 2000 == 0) printf("  %d/%d  acc so far %.4f\n", k0 + nb, n_acc, (double)correct / (k0 + nb));
        }
        printf("accuracy on %d test images: %.4f\n", n_acc, (double)correct / n_acc);
    }

    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
