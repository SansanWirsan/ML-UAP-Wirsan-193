FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface \
    SKIP_SANITY_CHECK=1

WORKDIR /app

# Dependensi Python: PyTorch versi CPU agar ukuran image kecil & build cepat
COPY flask_isu/requirements.txt ./flask_isu/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install flask pandas numpy plotly scikit-learn transformers gunicorn gdown

# Salin seluruh kode aplikasi
COPY download_data.py ./download_data.py
COPY flask_isu ./flask_isu

EXPOSE 8080

# Unduh dataset & model dari Google Drive (jika belum ada), lalu jalankan Gunicorn
# --workers 1 wajib agar model IndoBERT tidak diduplikasi di RAM
CMD ["sh", "-c", "python /app/download_data.py && cd /app/flask_isu && exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 2 --timeout 300 app:app"]
