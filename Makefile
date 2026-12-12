.PHONY: test bench examples clean

test:
	python3 tests/run_tests.py

examples:
	python3 examples/generate_examples.py
	mkdir -p verification/examples
	python3 -m spatial_audit audit examples/rook_2x2.json --output verification/examples/rook_2x2.report.json
	python3 -m spatial_audit audit examples/sharded_grid_3x4.json --output verification/examples/sharded_grid_3x4.report.json

bench:
	python3 benchmarks/bench_throughput.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info
