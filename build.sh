rm -rf .venv
uv venv .venv --seed --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
pip install flash-attn==2.5.9.post1
cd lm-evaluation-harness
pip install -e .
