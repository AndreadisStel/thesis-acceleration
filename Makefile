# Run from this repository. The thesis training code is a separate checkout.
THESIS_DIR ?= $(HOME)/projects/eeg-mi-thesis-code
ATTN ?= packed
SEEDS ?= 0 1 2
EPOCHS ?= 20
CONFIG := configs/loso/fst_lap_band_sfirst.yaml
TRAIN := --config $(CONFIG) --loso-fold 1 --batch-size 64 --tracking none
TOOLS := $(CURDIR)/tools
RUNS := $(CURDIR)/runs
PY := cd $(THESIS_DIR) && TORCHINDUCTOR_COMPILE_THREADS=4 uv run python

.PHONY: help test bench profile accuracy

help:
	@echo "make test      kernel correctness (CUDA and Triton)"
	@echo "make bench     attention and attention-layer microbenchmarks"
	@echo "make profile   Nsight Systems capture of epoch 2, ATTN=$(ATTN)"
	@echo "make accuracy  $(EPOCHS) epochs for seeds $(SEEDS), ATTN=$(ATTN)"

test:
	$(PY) $(TOOLS)/cuda_short_attn.py
	$(PY) $(TOOLS)/triton_short_attn.py

bench:
	$(PY) $(TOOLS)/attn_bench.py --layout model
	$(PY) $(TOOLS)/layer_bench.py

profile:
	mkdir -p $(RUNS)
	cd $(THESIS_DIR) && TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile \
	  -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
	  --capture-range=cudaProfilerApi --capture-range-end=stop \
	  -o $(RUNS)/compile_$(ATTN)_b64_ep2 --force-overwrite true \
	  uv run python $(TOOLS)/profile_thesis.py --capture-epoch 2 --compile default --attn $(ATTN) -- \
	  $(TRAIN) --epochs 2
	cd $(RUNS) && nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv \
	  -o compile_$(ATTN)_b64_ep2 compile_$(ATTN)_b64_ep2.nsys-rep

accuracy:
	mkdir -p $(RUNS)
	for s in $(SEEDS); do \
	  $(PY) $(TOOLS)/profile_thesis.py --compile default --attn $(ATTN) -- \
	    $(TRAIN) --epochs $(EPOCHS) --seed $$s 2>&1 | tee $(RUNS)/acc$(EPOCHS)_$(ATTN)_s$$s.log; \
	done
