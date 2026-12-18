# ================================================================================
# NeurISA - Vitis HLS flow for the 3x3 convolution kernel
# ================================================================================
# Run from the repository root:
#   Vitis 2025.1 and later:    vitis-run --mode hls --tcl hls/run_hls.tcl
#   Vitis HLS 2024.2 or older: vitis_hls -f hls/run_hls.tcl
# Steps: C simulation (hls/cnn_conv3x3_tb.cpp), C synthesis for the ZC706 part,
# then export as a Vivado IP-catalog IP. Set hls_exec to 2 to add C/RTL
# co-simulation before the export. Output: cnn_conv3x3_hls/; the C synthesis
# reports are also copied to hls/reports/.
# ================================================================================

# The unified Vitis flow creates an HLS component; classic Vitis HLS, which has no
# open_component, uses a project and a solution instead.
set classic [catch {open_component -reset cnn_conv3x3_hls -flow_target vivado}]
if {$classic} {
  open_project -reset cnn_conv3x3_hls
}
add_files hls/cnn_conv3x3.cpp
add_files -tb hls/cnn_conv3x3_tb.cpp -cflags "-Ihls -Isw/app/mnist_demo"
set_top cnn_conv3x3
if {$classic} {
  open_solution -reset sol1 -flow_target vivado
}
set_part {xc7z045ffg900-2}
create_clock -period 10 -name default

set hls_exec 1

csim_design
csynth_design

# copy the synthesis reports to hls/reports/, where they can be committed
proc find_reports {dir} {
  set found [glob -nocomplain -directory $dir -types f *csynth*.rpt]
  foreach sub [glob -nocomplain -directory $dir -types d *] {
    set found [concat $found [find_reports $sub]]
  }
  return $found
}
file mkdir hls/reports
foreach rpt [find_reports cnn_conv3x3_hls] {
  file copy -force $rpt hls/reports/
}
if {$hls_exec == 2} {
  cosim_design
}
export_design -format ip_catalog
exit
