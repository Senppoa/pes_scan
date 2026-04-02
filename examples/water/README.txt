Water PES example

Files:
- water.xyz: example water geometry with atom order O(0), H1(1), H2(2)
- outputs/: generated figures and NPZ/CSV outputs

How to use:
1. Open pes_config.py
2. Switch the last line to:
   CONFIG = WATER_EXAMPLE_CONFIG
3. Open run_pes.py and choose one function in main(), for example:
   - run_scan_1d()
   - run_scan_2d()
   - run_plot_2d_comparison()
   - run_export_csv()

Notes:
- The water example uses ASE EMT as a lightweight demo calculator.
- EMT is suitable for workflow demonstration, not high-accuracy PES research.
