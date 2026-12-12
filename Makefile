.PHONY: test acceptance benchmark native clean

test:
	./run_tests.sh

acceptance:
	./run_acceptance.sh

benchmark:
	python3 benchmark.py --strict

native:
	python3 -c "import arcface_shard; print(arcface_shard.NATIVE_AVAILABLE)"

clean:
	rm -f arcface_shard/native/libarcface_core.so
	rm -rf arcface_shard/__pycache__ tests/__pycache__

