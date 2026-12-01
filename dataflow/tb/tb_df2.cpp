// Testbench for df2_top (fixed-point dataflow ResNet-8). Native build (VARIANT=df_v2 build_native.sh) and
// Vitis HLS C simulation / co-simulation.
//
//   tb_df2 [data_dir] [--n-golden N] [--n-acc N] [--taps FILE] [--logits10k FILE] [--threaded] [--fifo NAME=D]
//
//   always:        the 10 golden images; integer logits must EXACTLY equal qsim's (df2_ref.h)
//   --taps F       also every layer of those images vs qsim's integers (F = dataflow/build/q/<cfg>_taps10.bin)
//   --n-acc N      accuracy on N test images; with --logits10k F also an exact logit check on all of them
//   --threaded     native only: one thread per process, bounded FIFOs, deadlock detection
// Returns 0 on PASS.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/df2_top.h"
#include "../src/df2_qparams.h"
#include "df2_ref.h"
#ifdef DF_NATIVE
#include <hls_stream.h>
#endif

struct TapInfo { const char *name; int c, h, w; };
static const TapInfo TAPS[TAP_COUNT] = {
    {"conv0", 16, 32, 32}, {"s1_conv1", 16, 32, 32}, {"s1_conv2", 16, 32, 32}, {"s1_out", 16, 32, 32},
    {"s2_conv1", 32, 16, 16}, {"s2_conv2", 32, 16, 16}, {"s2_short", 32, 16, 16}, {"s2_out", 32, 16, 16},
    {"s3_conv1", 64, 8, 8}, {"s3_conv2", 64, 8, 8}, {"s3_short", 64, 8, 8}, {"s3_out", 64, 8, 8},
    {"pool", 64, 1, 1}, {"logits", 10, 1, 1},
};
// layout of <cfg>_taps10.bin: the 12 activation taps (10 images each, [N][C][H][W]) then the logits.
// (The pool tap = sum of 64 values, not in the file: checked through the logits.)
static std::vector<int> g_ref[TAP_COUNT];
static bool g_have_ref = false;
static long g_mismatch[TAP_COUNT], g_count[TAP_COUNT];
static int g_n_ref = 0;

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

static void tap_hook(int tap, int img, int c, int h, int w, long long v) {
    g_count[tap]++;
    if (!g_have_ref || tap == TAP_POOL || img >= g_n_ref) return;
    const TapInfo &t = TAPS[tap];
    const size_t idx = (((size_t)img * t.c + c) * t.h + h) * t.w + w;
    if ((long long)g_ref[tap][idx] != v) g_mismatch[tap]++;
}

static int argmax(const int *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    std::string dir = "data", taps_file, l10k_file;
    int n_acc = 0, n_golden = 10;
    bool threaded = false;
    std::vector<std::pair<std::string, int>> overrides;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n-acc") && i + 1 < argc) n_acc = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n-golden") && i + 1 < argc) n_golden = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--taps") && i + 1 < argc) taps_file = argv[++i];
        else if (!strcmp(argv[i], "--logits10k") && i + 1 < argc) l10k_file = argv[++i];
        else if (!strcmp(argv[i], "--threaded")) threaded = true;
        else if (!strcmp(argv[i], "--fifo") && i + 1 < argc) {
            std::string a = argv[++i];
            size_t eq = a.find('=');
            if (eq == std::string::npos) { printf("bad --fifo %s\n", a.c_str()); return 1; }
            overrides.push_back({a.substr(0, eq), atoi(a.c_str() + eq + 1)});
        } else dir = argv[i];
    }
    if (n_golden > 10) n_golden = 10;
#ifndef DF_NATIVE
    if (threaded || !overrides.empty()) { printf("--threaded / --fifo need the native build\n"); return 1; }
#else
    for (auto &o : overrides) df_native::st().depth_override[o.first] = o.second;
#endif
    for (int up = 0; up < 10; up++) {  // Vitis runs csim deep inside the build folder
        FILE *f = fopen((dir + "/vectors/manifest.json").c_str(), "rb");
        if (f) { fclose(f); break; }
        std::string prefix;
        for (int k = 0; k <= up; k++) prefix += "../";
        dir = prefix + "data";
    }
    printf("data dir: %s   quant config: %s\n", dir.c_str(), DF2_QCONFIG);
    if (strcmp(DF2_QCONFIG, DF2_REF_CONFIG) != 0) {
        printf("ERROR: df2_qparams.h (%s) and df2_ref.h (%s) are from different configs\n", DF2_QCONFIG, DF2_REF_CONFIG);
        return 1;
    }
    std::vector<unsigned char> imgs;
    std::vector<int> labels;
    if (!read_file(dir + "/vectors/test_images_u8.bin", imgs) || !read_file(dir + "/vectors/test_labels.bin", labels))
        return 1;

    if (!taps_file.empty()) {
        std::vector<int> all;
        if (!read_file(taps_file, all)) return 1;
        size_t off = 0;
        g_n_ref = 10;
        for (int t = 0; t < TAP_COUNT; t++) {
            if (t == TAP_POOL) continue;
            const size_t n = (size_t)g_n_ref * TAPS[t].c * TAPS[t].h * TAPS[t].w;
            g_ref[t].assign(all.begin() + off, all.begin() + off + n);
            off += n;
        }
        if (off != all.size()) { printf("ERROR: %s has the wrong size\n", taps_file.c_str()); return 1; }
        g_have_ref = true;
    }

    // ---- Check 1: golden images, one df2_top call, images back to back ----
    std::vector<df_pix_t> in((size_t)n_golden * DF_IN_SIZE);
    for (size_t i = 0; i < in.size(); i++) in[i] = imgs[i];
    std::vector<int> out((size_t)n_golden * DF_NUM_CLASSES);
    printf("golden images: %d  (%s)\n", n_golden, threaded ? "threaded, bounded FIFOs" : "sequential");
    df2_tap_hook = tap_hook;
    bool ok = true;
#ifdef DF_NATIVE
    df_native::reset(threaded);
#endif
    df2_top(in.data(), out.data(), n_golden);
#ifdef DF_NATIVE
    if (df_native::st().deadlock) {
        printf("DEADLOCK. Blocked streams:\n%s", df_native::st().report.c_str());
        ok = false;
    }
    df_native::reset(false);
#endif
    df2_tap_hook = 0;

    printf("%-10s %10s %12s\n", "layer", "values", "mismatches");
    for (int t = 0; t < TAP_COUNT; t++) {
        const long expect = (long)n_golden * TAPS[t].c * TAPS[t].h * TAPS[t].w;
        const bool pass = g_count[t] == expect && g_mismatch[t] == 0;
        ok &= pass;
        printf("%-10s %10ld %12s%s\n", TAPS[t].name, g_count[t],
               (!g_have_ref || t == TAP_POOL) ? "-" : std::to_string(g_mismatch[t]).c_str(), pass ? "" : "  <-- FAIL");
    }
    int bad = 0;
    for (int k = 0; k < n_golden; k++)
        for (int o = 0; o < DF_NUM_CLASSES; o++) bad += out[k * DF_NUM_CLASSES + o] != DF2_REF_LOGITS[k][o];
    printf("logits vs qsim (df2_ref.h): %d of %d differ%s\n", bad, n_golden * DF_NUM_CLASSES, bad ? "  <-- FAIL" : " (bit-exact)");
    ok &= bad == 0;

    // ---- Check 2: accuracy (and exact logits) on the test set ----
    if (n_acc > 0 && ok) {
        if (n_acc > (int)labels.size()) n_acc = (int)labels.size();
        std::vector<int> ref;
        if (!l10k_file.empty() && !read_file(l10k_file, ref)) return 1;
        int correct = 0;
        long diff = 0;
        const int B = 500;
        std::vector<df_pix_t> bin((size_t)B * DF_IN_SIZE);
        std::vector<int> bout((size_t)B * DF_NUM_CLASSES);
        for (int k0 = 0; k0 < n_acc; k0 += B) {
            const int nb = (n_acc - k0 < B) ? n_acc - k0 : B;
            for (size_t i = 0; i < (size_t)nb * DF_IN_SIZE; i++) bin[i] = imgs[(size_t)k0 * DF_IN_SIZE + i];
            df2_top(bin.data(), bout.data(), nb);
            for (int k = 0; k < nb; k++) {
                correct += argmax(&bout[(size_t)k * DF_NUM_CLASSES], DF_NUM_CLASSES) == labels[k0 + k];
                if (!ref.empty())
                    for (int o = 0; o < DF_NUM_CLASSES; o++)
                        diff += bout[(size_t)k * DF_NUM_CLASSES + o] != ref[(size_t)(k0 + k) * DF_NUM_CLASSES + o];
            }
        }
        printf("accuracy on %d test images: %.4f\n", n_acc, (double)correct / n_acc);
        if (!ref.empty()) {
            printf("logits vs qsim on %d images: %ld differ%s\n", n_acc, diff, diff ? "  <-- FAIL" : " (bit-exact)");
            ok &= diff == 0;
        }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
