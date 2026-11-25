PY ?= python
export PYTHONPATH := src

.PHONY: test smoke smoke-mask clean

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

# Same idea for the footprint-mask path (128 px crops + mask channel); run after `make smoke`.
smoke-mask:
	$(PY) -m xbd_damage.crops --index data/index.csv --out data/smoke_crops128 --size 128 --mask
	$(PY) -m xbd_damage.train --shards data/smoke_crops128 --model siamese --mask --no-pretrained --epochs 1 --max-steps 5 \
		--workers 0 --test-disasters synth-disaster-d --out data/smoke_runs/siamese_mask
	$(PY) -m xbd_damage.train --shards data/smoke_crops128 --model early --mask --no-pretrained --epochs 1 --max-steps 5 \
		--workers 0 --test-disasters synth-disaster-d --out data/smoke_runs/early_mask
	$(PY) -m xbd_damage.footprint_analysis --shards data/smoke_crops128 --name smoke --n-boot 200 \
		--group base=data/smoke_runs/siamese mask=data/smoke_runs/siamese_mask \
		--out data/smoke_reports/footprint_smoke --fig-dir data/smoke_reports

clean:
	rm -rf data/synth data/smoke_runs data/smoke_reports data/smoke_crops128
