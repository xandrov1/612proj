@echo off
python train_tft.py --seed 1 --name tft_seed1
python train_tft.py --seed 1 --no-events --name tft_no_events_seed1
python train_tft.py --seed 2 --name tft_seed2
python train_tft.py --seed 2 --no-events --name tft_no_events_seed2
python train_tft.py --seed 3 --name tft_seed3
python train_tft.py --seed 3 --no-events --name tft_no_events_seed3
python train_tft.py --seed 4 --name tft_seed4
python train_tft.py --seed 4 --no-events --name tft_no_events_seed4
python train_tft.py --seed 5 --name tft_seed5
python train_tft.py --seed 5 --no-events --name tft_no_events_seed5
python evaluate.py
echo All done.
pause