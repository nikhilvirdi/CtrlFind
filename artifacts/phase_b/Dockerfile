FROM ctrlfind:phase-b-local
RUN python -m pip install --no-cache-dir mteb==2.21.0
COPY src/execute.py src/mteb_wrappers.py src/evaluation_output.py /app/src/
COPY evaluate.py evaluate_versions.py /app/
COPY tests/ /app/tests/
COPY artifacts/query_example_preprocessing.py artifacts/phase_b.py /app/artifacts/
