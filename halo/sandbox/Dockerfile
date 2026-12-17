FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.2.3 scipy==1.15.3 statsmodels==0.14.4 matplotlib==3.10.3 scikit-learn==1.6.1 pyarrow==19.0.1 h5py==3.14.0
ENV HOME=/tmp MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "-"]
