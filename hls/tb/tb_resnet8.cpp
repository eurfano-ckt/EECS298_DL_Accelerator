// Testbench for resnet8_top — works in Vitis HLS C simulation and as a native build (MSVC / g++).
//
//   tb_resnet8 [data_dir] [--n-golden N] [--n-acc N]
//
//   data_dir     path to the repo's data/ folder (default: "data", i.e. run from the repo root)
//   --n-golden N only check the first N golden images (default: all 10; use 1 for co-simulation)
//   --n-acc N    also run N CIFAR-10 test images and report accuracy (default 0; 10000 = full set)
//
// Check 1: every intermediate layer of the golden images vs data/vectors/golden_<layer>.bin
// Check 2: (optional) CIFAR-10 accuracy vs labels
// Returns 0 on PASS (needed by Vitis csim/cosim to report success).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/resnet8.h"

static const double TOL = 1e-3;  // float vs float: real errors are ~1e-5

struct Layer { const char *name; int size; };
static const Layer LAYERS[] = {
    {"conv0", 16 * 32 * 32}, {"s1_conv1", 16 * 32 * 32}, {"s1_conv2", 16 * 32 * 32}, {"s1_out", 16 * 32 * 32},
    {"s2_conv1", 32 * 16 * 16}, {"s2_conv2", 32 * 16 * 16}, {"s2_short", 32 * 16 * 16}, {"s2_out", 32 * 16 * 16},
    {"s3_conv1", 64 * 8 * 8}, {"s3_conv2", 64 * 8 * 8}, {"s3_short", 64 * 8 * 8}, {"s3_out", 64 * 8 * 8},
    {"pool", 64}, {"logits", NUM_CLASSES},
};
static const int NUM_LAYERS = sizeof(LAYERS) / sizeof(LAYERS[0]);

static std::vector<std::vector<float>> g_golden(NUM_LAYERS);
static double g_maxerr[NUM_LAYERS];
static int g_img = 0;
static bool g_check_layers = false;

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

static void debug_hook(const char *name, const data_t *buf, int n) {
    if (!g_check_layers) return;
    for (int l = 0; l < NUM_LAYERS; l++) {
        if (strcmp(name, LAYERS[l].name) != 0) continue;
        const float *ref = g_golden[l].data() + (size_t)g_img * LAYERS[l].size;
        for (int i = 0; i < n; i++) {
            double e = std::fabs((double)buf[i] - (double)ref[i]);
            if (e > g_maxerr[l]) g_maxerr[l] = e;
        }
        return;
    }
    printf("WARNING: debug hook got unknown layer '%s'\n", name);
}

static int argmax(const data_t *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    std::string dir = "data";
    int n_acc = 0;
    int n_golden_max = 1 << 30;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n-acc") && i + 1 < argc) n_acc = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n-golden") && i + 1 < argc) n_golden_max = atoi(argv[++i]);
        else dir = argv[i];
    }
    // Vitis runs csim/cosim from deep inside the build folder; if data_dir doesn't hold the
    // vectors, walk up parent folders looking for data/vectors/manifest.json.
    for (int up = 0; up < 10; up++) {
        FILE *f = fopen((dir + "/vectors/manifest.json").c_str(), "rb");
        if (f) { fclose(f); break; }
        std::string prefix;
        for (int k = 0; k <= up; k++) prefix += "../";
        dir = prefix + "data";
    }
    printf("data dir: %s\n", dir.c_str());
    const std::string vdir = dir + "/vectors/";

    // ---- Check 1: per-layer comparison on golden images ----
    std::vector<float> input;
    if (!read_file(vdir + "golden_input.bin", input)) return 1;
    for (int l = 0; l < NUM_LAYERS; l++)
        if (!read_file(vdir + "golden_" + LAYERS[l].name + ".bin", g_golden[l])) return 1;
    int n_golden = (int)(input.size() / IN_SIZE);
    if (n_golden > n_golden_max) n_golden = n_golden_max;  // use --n-golden 1 for co-simulation (slow)
    printf("golden images: %d\n", n_golden);

    resnet8_debug_hook = debug_hook;
    g_check_layers = true;
    data_t in[IN_SIZE], out[NUM_CLASSES];
    for (g_img = 0; g_img < n_golden; g_img++) {
        for (int i = 0; i < IN_SIZE; i++) in[i] = (data_t)input[(size_t)g_img * IN_SIZE + i];
        resnet8_top(in, out);
    }
    g_check_layers = false;

    bool ok = true;
    printf("%-10s %12s\n", "layer", "max|err|");
    for (int l = 0; l < NUM_LAYERS; l++) {
        bool pass = g_maxerr[l] < TOL;
        ok &= pass;
        printf("%-10s %12.3e%s\n", LAYERS[l].name, g_maxerr[l], pass ? "" : "  <-- FAIL");
    }

    // ---- Check 2: accuracy on the CIFAR-10 test set ----
    if (n_acc > 0) {
        std::vector<unsigned char> imgs;
        std::vector<int> labels;
        if (!read_file(vdir + "test_images_u8.bin", imgs) || !read_file(vdir + "test_labels.bin", labels)) return 1;
        if (n_acc > (int)labels.size()) n_acc = (int)labels.size();
        int correct = 0;
        for (int k = 0; k < n_acc; k++) {
            for (int i = 0; i < IN_SIZE; i++) in[i] = (data_t)(imgs[(size_t)k * IN_SIZE + i] / 255.0f);
            resnet8_top(in, out);
            correct += (argmax(out, NUM_CLASSES) == labels[k]);
            if ((k + 1) % 1000 == 0) printf("  %d/%d  acc so far %.4f\n", k + 1, n_acc, (double)correct / (k + 1));
        }
        printf("accuracy on %d test images: %.4f\n", n_acc, (double)correct / n_acc);
    }

    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
