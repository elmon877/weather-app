# Web Klasifikasi Cuaca

Upload foto, model menebak: Cloudy (berawan), Rain (hujan), Shine (cerah), Sunrise (matahari terbit).

## Struktur folder
```
weather-app/
  dataset/            <- taruh dataset Kaggle di sini
    Cloudy/ Rain/ Shine/ Sunrise/
  templates/index.html
  train.py            <- training model
  app.py              <- web server
  requirements.txt
```

## Langkah menjalankan

1. Install Python 3.9+ lalu buka terminal di folder ini.
2. (Disarankan) buat virtual environment:
   - Windows: `python -m venv venv` lalu `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` lalu `source venv/bin/activate`
3. Install library: `pip install -r requirements.txt`
4. Download dataset "Multi-class Weather Dataset" dari Kaggle, extract, lalu taruh isinya
   ke folder `dataset/` (folder Cloudy, Rain, Shine, Sunrise). Folder dobel juga tidak masalah,
   script otomatis mencari.
5. Training: `python train.py`
   - Butuh internet sekali untuk mengunduh bobot MobileNetV2.
   - Di CPU sekitar 1-3 menit per epoch. Hasil disimpan ke `model.pth`.
6. Jalankan web: `python app.py`
7. Buka http://127.0.0.1:5000 di browser.

Selanjutnya, kalau `model.pth` sudah ada, cukup jalankan `python app.py`.

## Opsi training
`python train.py --data "path/dataset" --epochs 15 --batch 32 --lr 0.0003`

## Training di Kaggle Notebook
Upload `train.py`, lalu di sel notebook:
`!python train.py --data "../input/<nama-dataset>" --epochs 10`
Download `model.pth` dari output, taruh di folder ini.

menjalankan nya

cd weather-app
.\venv\Scripts\Activate.ps1
python app.py
