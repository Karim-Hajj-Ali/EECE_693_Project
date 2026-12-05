# Training PC setup (Windows + NVIDIA GPU)

1. Make a folder, e.g. `C:\EECE693`, and put in it the files from `scripts/pc/` (SETUP.bat,
   setup_pc.ps1, START_FIRST_RUN.bat, START_TRAINING.bat, start_queue.ps1).
2. Copy the data from the laptop into `C:\EECE693\xbd_work\`: the folders `crops` (64 px, 1.5 GB) and
   `crops96` (96 px with footprint masks, 3.1 GB). The raw xBD images are not needed.
3. Double-click **SETUP.bat**. It installs Git and Python 3.12 if missing, clones the repo on the
   `matthew-val` branch, makes `.venv` with the CUDA build of PyTorch, runs the unit tests and short
   smoke runs on synthetic data, and checks the data. Everything goes to `C:\EECE693\setup.log`.
   It stops at the first failure.
4. Double-click **START_FIRST_RUN.bat**: one real run (siamese, michael, matthew validation, seed 0).
   Its train_log.csv shows seconds per epoch, GPU use and the share of time waiting for data.
5. Double-click **START_TRAINING.bat** for the whole agreed queue (TECHNICAL_NOTES Section 29). Keep
   the window open; the queue keeps Windows awake. If it stops, start it again: finished runs are
   skipped and an interrupted run continues from its last epoch. After every run, results.json,
   train_log.csv and reports/results/val_protocol.md are pushed to the matthew-val branch.
