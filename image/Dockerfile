FROM python:3.12-slim

# Pin the CPU torch build so grader runs are reproducible. Checkpoint stages
# need transformers + sentencepiece to load T5 artifacts on CPU.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.16.0+cpu \
 && pip install --no-cache-dir \
      pytest==9.2.0 numpy==2.4.6 transformers==4.57.6 safetensors==0.8.0 sentencepiece==0.2.3

RUN useradd -u 1000 -m grader
COPY run.py checkpoint.py /grader/
ENV HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
USER 1000
ENTRYPOINT ["python", "/grader/run.py"]
