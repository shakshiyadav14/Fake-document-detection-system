# DocVerify
pip install -r requirements.txt
python app.py        # open http://localhost:5000

Set `image_size` and `threshold` in config.json (must match your training).
Auto-pick the threshold from your data:
  python calibrate.py genuine_folder [fake_folder]
