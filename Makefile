PY ?= python
export PYTHONPATH := src

.PHONY: test smoke clean

test:
	$(PY) -m pytest -q

# End-to-end run on SYNTHETIC data (pipeline check only, results are meaningless).
smoke:
	$(PY) -m xbd_damage.synth --out data/synth --disasters 4 --tiles 10
	$(PY) -m xbd_damage.index --root data/synth --out data/index.csv
	$(PY) -m xbd_damage.crops --index data/index.csv --out data/crops --size 64
	$(PY) -m xbd_damage.eda --index data/index.csv --shards data/crops --out data/smoke_reports
	$(PY) -m xbd_damage.baseline --shards data/crops --test-disasters synth-disaster-d --out data/smoke_runs/baseline
	$(PY) -m xbd_damage.train --shards data/crops --model siamese --no-pretrained --epochs 1 --max-steps 5 \
		--workers 0 --test-disasters synth-disaster-d --out data/smoke_runs/siamese
	$(PY) -m xbd_damage.evaluate --run data/smoke_runs/siamese --shards data/crops --out data/smoke_reports/siamese

clean:
	rm -rf data/synth data/smoke_runs data/smoke_reports
