# Vitis HLS build for variant v0_baseline (float, no optimization pragmas, auto-pipelining OFF).
# Classic Tcl flow (vitis_hls, Vitis <= 2024.x). UNTESTED: Vitis was not installed when this was written.
#
# Run from the repo root:
#   vitis_hls -f hls/scripts/v0_baseline.tcl                 # csim + csynth
#   $env:STEPS="csim csynth cosim"; vitis_hls -f hls/scripts/v0_baseline.tcl
#
# Output: hls/build/v0_baseline/  (gitignored). Copy the summary numbers into results/results.md.

set variant  v0_baseline
set part     xck26-sfvc784-2LV-c
set period   10    ;# ns -> 100 MHz. Keep identical across all variants.

set repo  [file normalize [pwd]]
set data  "$repo/data"
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim csynth"}]

open_project -reset "hls/build/$variant"
set_top resnet8_top
add_files    "hls/src/resnet8.cpp" -cflags "-std=c++14"
add_files -tb "hls/tb/tb_resnet8.cpp" -cflags "-std=c++14 -Wno-unknown-pragmas"

open_solution -reset "solution" -flow_target vivado
set_part $part
create_clock -period $period -name default

# Baseline: stop Vitis from auto-pipelining loops so v0 is truly unoptimized.
config_compile -pipeline_loops 0

if {[lsearch $steps csim] >= 0} {
    csim_design -argv "$data --n-golden 10"
}
if {[lsearch $steps csynth] >= 0} {
    csynth_design
}
if {[lsearch $steps cosim] >= 0} {
    # RTL simulation of the whole network is slow: one image only.
    cosim_design -argv "$data --n-golden 1" -trace_level none
}
if {[lsearch $steps export] >= 0} {
    export_design -format ip_catalog
}
exit
