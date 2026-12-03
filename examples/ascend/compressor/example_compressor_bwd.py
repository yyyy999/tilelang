"""Compatibility command for the Compressor backward runner."""

if __package__:
    from .run_compressor_bwd import compressor_bwd as compressor_bwd
    from .run_compressor_bwd import main
    from .run_compressor_bwd import run_regression_perf as run_regression_perf
else:
    from run_compressor_bwd import compressor_bwd as compressor_bwd
    from run_compressor_bwd import main
    from run_compressor_bwd import run_regression_perf as run_regression_perf


if __name__ == "__main__":
    main()
