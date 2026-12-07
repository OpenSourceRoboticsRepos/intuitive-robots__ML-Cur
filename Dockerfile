# ML-Cur (ICRA 2023, "Curriculum-Based Imitation of Versatile Skills") -- CPU-only, headless demo.
#
# Build:
#   docker build --progress=plain -t osrr/intuitive-robots__ml-cur:demo .
# Run (executes both demo notebooks, the toy-task evaluation over several seeds,
#      writes figures/notebooks/CSV to /out and prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --cpus=3 --name osrr_mlcur -v $PWD/out:/out osrr/intuitive-robots__ml-cur:demo
# Options (env): SEEDS="0 1 2 3 4 5 6 7 8 9"   EVAL_ONLY=1 (skip notebooks)
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3

# Versions of early 2023 (the package uses `int | float` annotations -> Python >= 3.10).
RUN pip install --no-cache-dir \
      numpy==1.24.4 scipy==1.10.1 scikit-learn==1.2.2 autograd==1.5 nlopt==2.7.1 \
      matplotlib==3.7.1 nbconvert==7.2.10 nbformat==5.8.0 ipykernel==6.22.0 jupyter_client==8.1.0

WORKDIR /ml-cur
COPY setup.py README.md LICENSE ./
COPY ml_cur ./ml_cur
RUN pip install --no-cache-dir . && python -c "import ml_cur; print('ml_cur ok')"
COPY demo ./demo
COPY docker ./docker

CMD ["bash", "/ml-cur/docker/run_demo.sh"]
