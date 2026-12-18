# ================================================================================
# NeurISA - run the Verilog testbenches in the Vivado simulator (xsim)
# ================================================================================
# usage (from the repository root, after vivado/neurisa_zc706.tcl created the project):
#   vivado -mode batch -source vivado/sim.tcl
# Each testbench prints "ALL TESTS PASSED" when every check passes. The xsim logs
# are copied to vivado/reports/xsim_<testbench>.log.
# In the GUI: set the sim_1 top to cfu_tb or cnn_cfs_tb and run a behavioral
# simulation; set the run time to "all" (the testbenches end with $finish).
# ================================================================================

set project_dir "./vivado/build/neurisa_zc706"
set report_dir  "./vivado/reports"
set sim_log     "${project_dir}/neurisa_zc706.sim/sim_1/behav/xsim/simulate.log"

open_project ${project_dir}/neurisa_zc706.xpr
file mkdir ${report_dir}
set_property -name {xsim.simulate.runtime} -value {-all} -objects [get_filesets sim_1]

set summary {}
foreach tb {cfu_tb cnn_cfs_tb} {
  set_property top $tb [get_filesets sim_1]
  set_property top_lib xil_defaultlib [get_filesets sim_1]
  launch_simulation -simset sim_1 -mode behavioral
  close_sim -force
  set fh [open $sim_log r]
  set text [read $fh]
  close $fh
  file copy -force $sim_log ${report_dir}/xsim_${tb}.log
  if {[regexp {ALL TESTS PASSED} $text]} {
    lappend summary "$tb: ALL TESTS PASSED"
  } else {
    lappend summary "$tb: FAILED, see ${report_dir}/xsim_${tb}.log"
  }
}
puts [join $summary "\n"]
